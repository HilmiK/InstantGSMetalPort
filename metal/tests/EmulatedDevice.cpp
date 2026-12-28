#include "EmulatedDevice.h"
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace {

struct Threadgroup
{
	explicit Threadgroup(uint size) : size(size), barrier(size), slots(size)
	{
		for (uint first = 0; first < size; first += kSimdWidth)
			simdBarriers.push_back(std::make_unique<std::barrier<>>(std::min(kSimdWidth, size - first)));
	}
	uint size;
	std::barrier<> barrier;
	std::vector<std::unique_ptr<std::barrier<>>> simdBarriers;
	struct alignas(16) Slot { unsigned char bytes[16]; };
	std::vector<Slot> slots;
};

thread_local Threadgroup* t_group = nullptr;
thread_local uint t_index = 0;

template <typename T, typename Fold>
T simdFold(T value, uint laneEnd, T start, Fold fold)
{
	const uint first = t_index / kSimdWidth * kSimdWidth;
	auto& barrier = *t_group->simdBarriers[t_index / kSimdWidth];
	std::memcpy(t_group->slots[t_index].bytes, &value, sizeof(T));
	barrier.arrive_and_wait();
	T result = start;
	for (uint i = first; i < std::min(first + laneEnd, t_group->size); ++i)
	{
		T other;
		std::memcpy(&other, t_group->slots[i].bytes, sizeof(T));
		result = fold(result, other);
	}
	barrier.arrive_and_wait();
	return result;
}

// The parts of the Metal standard library that the kernels use.
using simd::normalize;
using simd::length;
using uint4 = simd::uint4;
using bool4 = simd::int4;
float4 exp2(float4 v) { return simd::exp2(v); }
float3 abs(float3 v) { return simd_abs(v); }
float4 abs(float4 v) { return simd_abs(v); }
bool any(bool4 v) { return simd_any(v); }
float4 select(float4 no, float4 yes, bool4 choice) { return simd_select(no, yes, choice); }
using std::abs;
using std::exp2;
using std::cos;
using std::log;
using std::log2;
using std::sin;
using std::atomic_uint;
using std::atomic_fetch_add_explicit;
using std::memory_order_relaxed;
enum class mem_flags { mem_threadgroup = 1, mem_device = 2 };
constexpr mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(int(a) | int(b)); }
void threadgroup_barrier(mem_flags) { t_group->barrier.arrive_and_wait(); }
template <typename T> T simd_sum(T v) { return simdFold(v, kSimdWidth, T{}, [](T a, T b) { return T(a + b); }); }
template <typename T> T simd_max(T v) { return simdFold(v, kSimdWidth, v, [](T a, T b) { return a < b ? b : a; }); }
bool simd_any(bool v) { return simdFold(v, kSimdWidth, false, [](bool a, bool b) { return a || b; }); }
template <typename T> T simd_shuffle_xor(T v, ushort mask)
{
	std::memcpy(t_group->slots[t_index].bytes, &v, sizeof(T));
	auto& barrier = *t_group->simdBarriers[t_index / kSimdWidth];
	barrier.arrive_and_wait();
	std::memcpy(&v, t_group->slots[t_index ^ mask].bytes, sizeof(T));
	barrier.arrive_and_wait();
	return v;
}
uint simd_prefix_exclusive_sum(uint v)
{
	return simdFold(v, t_index % kSimdWidth, 0u, [](uint a, uint b) { return a + b; });
}
float3 sign(float3 v) { return simd_sign(v); }

#define kernel static
#define device
#define constant const
#define threadgroup
#define thread
#include "../kernels/Splatting.metal"
#include "../kernels/Optimizer.metal"
#include "../kernels/Frequency.metal"
#undef kernel
#undef device
#undef constant
#undef threadgroup
#undef thread

struct Position
{
	uint inGrid, group, inGroup, simdgroup, lane;
};

struct Arguments
{
	const void* uniforms;
	const std::vector<Buffer>& buffers;
	std::vector<std::vector<Threadgroup::Slot>>& local;
};

// A kernel takes its uniforms, its buffers, its threadgroup memory and then its position values.
template <size_t LOCALS, uint Position::*... POSITIONS, typename Uniforms, typename... Rest>
std::function<void(const Arguments&, const Position&)> bind(void (*function)(const Uniforms&, Rest...))
{
	return [function](const Arguments& a, const Position& p) {
		constexpr size_t buffers = sizeof...(Rest) - LOCALS - sizeof...(POSITIONS);
		using All = std::tuple<Rest...>;
		if (a.buffers.size() != buffers || a.local.size() != LOCALS)
			throw std::logic_error("wrong number of kernel arguments");
		[&]<size_t... B, size_t... L>(std::index_sequence<B...>, std::index_sequence<L...>) {
			function(*static_cast<const Uniforms*>(a.uniforms),
				static_cast<std::tuple_element_t<B, All>>(a.buffers[B]->contents())...,
				reinterpret_cast<std::tuple_element_t<buffers + L, All>>(a.local[L].data())..., (p.*POSITIONS)...);
		}(std::make_index_sequence<buffers>{}, std::make_index_sequence<LOCALS>{});
	};
}

std::function<void(const Arguments&, const Position&)> kernelFunction(Kernel k)
{
	constexpr auto grid = &Position::inGrid, group = &Position::group, own = &Position::inGroup,
		simdgroup = &Position::simdgroup, lane = &Position::lane;
	switch (k)
	{
	case Kernel::ClearWords: return bind<0, grid>(clear_words);
	case Kernel::ProjectSplats: return bind<0, grid>(project_splats);
	case Kernel::ScanReduce: return bind<1, group, own, simdgroup>(scan_reduce);
	case Kernel::ScanSpine: return bind<0, grid>(scan_spine);
	case Kernel::ScanApply: return bind<1, group, own, simdgroup>(scan_apply);
	case Kernel::EmitPairs: return bind<0, grid>(emit_pairs);
	case Kernel::SortShortTiles: return bind<1, group, own>(sort_short_tiles);
	case Kernel::SortLongTiles: return bind<1, group, own>(sort_long_tiles);
	case Kernel::CutSlices: return bind<1, own, simdgroup>(cut_slices);
	case Kernel::JoinSlices: return bind<1, group, own, simdgroup>(join_slices);
	case Kernel::BlendTiles: return bind<2, group, own, simdgroup>(blend_tiles);
	case Kernel::SsimTerms: return bind<0, grid>(ssim_terms);
	case Kernel::LossGradient: return bind<0, grid>(loss_gradient);
	case Kernel::BackpropTiles: return bind<2, group, own>(backprop_tiles);
	case Kernel::GatherGradients: return bind<0, grid>(gather_gradients);
	case Kernel::CountVisible: return bind<0, grid, lane>(count_visible);
	case Kernel::AdamStep: return bind<0, grid>(adam_step);
	case Kernel::MeasureFrequencies: return bind<0, grid>(measure_frequencies);
	case Kernel::Count: break;
	}
	throw std::logic_error("unknown kernel");
}

class HostBuffer : public DeviceBuffer
{
public:
	// Metal buffers hold leftovers, so start from a pattern that no kernel can mistake for valid data.
	explicit HostBuffer(size_t bytes) : words_((bytes + 15) / 16), bytes_(bytes)
	{
		std::memset(words_.data(), 0xC3, words_.size() * 16);
	}
	void* contents() override { return words_.data(); }
	size_t size() const override { return bytes_; }

private:
	std::vector<Threadgroup::Slot> words_;
	size_t bytes_;
};

void runKernel(Kernel kernel, const void* uniforms, const std::vector<Buffer>& buffers, uint groups)
{
	const KernelInfo& info = kernelInfo(kernel);
	const auto function = kernelFunction(kernel);
	std::vector<std::vector<Threadgroup::Slot>> local;
	for (uint bytes : info.threadgroupBytes)
		local.emplace_back((bytes + 15) / 16);
	const Arguments arguments{uniforms, buffers, local};
	Threadgroup shared(info.threadsPerGroup);
	std::vector<std::thread> threads;
	for (uint index = 0; index < info.threadsPerGroup; ++index)
		threads.emplace_back([&, index] {
			t_group = &shared;
			t_index = index;
			for (uint group = 0; group < groups; ++group)
			{
				function(arguments, {group * info.threadsPerGroup + index, group, index, index / kSimdWidth, index % kSimdWidth});
				shared.barrier.arrive_and_wait();
			}
		});
	for (auto& t : threads)
		t.join();
}

}

Buffer EmulatedDevice::makeBuffer(size_t bytes) { return std::make_shared<HostBuffer>(bytes); }

void EmulatedDevice::dispatch(Kernel kernel, const void* uniforms, size_t bytes, const std::vector<Buffer>& buffers,
	uint groups)
{
	std::vector<Threadgroup::Slot> copy((bytes + 15) / 16);
	std::memcpy(copy.data(), uniforms, bytes);
	pending_.push_back([=] { runKernel(kernel, copy.data(), buffers, groups); });
}

void EmulatedDevice::dispatch(Kernel kernel, const void* uniforms, size_t bytes, const std::vector<Buffer>& buffers,
	const Buffer& groups)
{
	std::vector<Threadgroup::Slot> copy((bytes + 15) / 16);
	std::memcpy(copy.data(), uniforms, bytes);
	pending_.push_back([=] {
		const uint* size = static_cast<const uint*>(groups->contents());
		if (size[1] != 1 || size[2] != 1)
			throw std::logic_error("groups must lie in a row");
		runKernel(kernel, copy.data(), buffers, size[0]);
	});
}

void EmulatedDevice::finish()
{
	for (const auto& run : std::exchange(pending_, {}))
		run();
}
