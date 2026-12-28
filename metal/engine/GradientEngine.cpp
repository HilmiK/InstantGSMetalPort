#include "GradientEngine.h"
#include <climits>
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {

constexpr double kPairGrowth = 1.25;
constexpr size_t kPixelExitBytes = 8, kSsimTermBytes = 36, kHalf4Bytes = 8;

}

const KernelInfo& kernelInfo(Kernel kernel)
{
	constexpr uint kWord = sizeof(uint);
	static const KernelInfo table[] = {
		{"clear_words", kItemGroup, {}},
		{"project_splats", kItemGroup, {}},
		{"scan_reduce", kScanThreads, {kScanThreads / kSimdWidth * kWord}},
		{"scan_spine", 1, {}},
		{"scan_apply", kScanThreads, {kScanThreads / kSimdWidth * kWord}},
		{"emit_pairs", kItemGroup, {}},
		{"sort_short_tiles", kTilePixels, {uint(kShortSortEntries * sizeof(TileEntry))}},
		{"sort_long_tiles", kTilePixels, {uint(kLocalSortEntries * sizeof(TileEntry))}},
		{"cut_slices", kScanThreads, {kScanThreads / kSimdWidth * kWord}},
		{"blend_tiles", kTilePixels, {uint(kSplatChunk * sizeof(ProjectedSplat)), kTileSimdGroups * kWord}},
		{"join_slices", kTilePixels, {kTileSimdGroups * kWord}},
		{"ssim_terms", kItemGroup, {}},
		{"loss_gradient", kItemGroup, {}},
		{"backprop_tiles", kSimdWidth, {uint(kSplatChunk * sizeof(ProjectedSplat)), uint(kSplatChunk * sizeof(float2))}},
		{"gather_gradients", kItemGroup, {}},
		{"count_visible", kItemGroup, {}},
		{"adam_step", kItemGroup, {}},
		{"measure_frequencies", kItemGroup, {}},
	};
	static_assert(sizeof(table) / sizeof(table[0]) == size_t(Kernel::Count));
	return table[size_t(kernel)];
}

GradientEngine::GradientEngine(ComputeDevice& device, size_t initialPairCapacity, uint sliceLength)
	: device_(device), sliceLength_(sliceLength)
{
	reservePairs(initialPairCapacity);
}

void GradientEngine::reserveGaussians(uint count)
{
	reserve(splats_, count * sizeof(ProjectedSplat));
	reserve(pairCounts_, count * sizeof(uint));
	reserve(pairOffsets_, (size_t(count) + 1) * sizeof(uint));
	reserve(pairBlockSums_, groupsFor(count, kScanBlock) * sizeof(uint));
}

void GradientEngine::reserve(Buffer& buffer, size_t bytes)
{
	if (!buffer || buffer->size() < bytes)
		buffer = device_.makeBuffer(bytes);
}

void GradientEngine::reservePairs(size_t pairs)
{
	entries_ = pairSplat_ = pairGradients_ = nullptr;  // release before the larger allocation
	pairCapacity_ = pairs;
	reserve(entries_, pairs * sizeof(TileEntry));
	reserve(pairSplat_, pairs * sizeof(uint));
	reserve(pairGradients_, pairs * sizeof(PairGradient));
}

void GradientEngine::reserveImage(const FrameUniforms& f)
{
	const size_t pixels = size_t(f.width) * f.height, tiles = size_t(f.tilesX) * f.tilesY;
	width_ = f.width;
	reserve(color_, pixels * kHalf4Bytes);
	reserve(exit_, pixels * kPixelExitBytes);
	reserve(ssimTerms_, pixels * kSsimTermBytes);
	reserve(pixelGradient_, pixels * kHalf4Bytes);
	reserve(tileCounts_, tiles * sizeof(uint));
	reserve(tileCursors_, tiles * sizeof(uint));
	// A list that is cut is longer than one slice, so its slices hold more than half of their length on average.
	const size_t slices = 2 * pairCapacity_ / sliceLength_ + 1;
	reserve(depths_, (tiles + slices) * sizeof(uint));
	reserve(sliceStarts_, (tiles + 1) * sizeof(uint));
	reserve(slices_, slices * sizeof(Slice));
	reserve(slicePixels_, slices * kTilePixels * sizeof(SlicePixel));
	reserve(blendGroups_, 3 * sizeof(uint));
	reserve(tileStarts_[f.viewSlot], (tiles + 1) * sizeof(uint));
	reserve(tileBlockSums_, groupsFor(uint(tiles), kScanBlock) * sizeof(uint));
}

void GradientEngine::clear(const Buffer& buffer, uint words)
{
	const ScanUniforms u{words};
	device_.dispatch(Kernel::ClearWords, &u, sizeof(u), {buffer}, groupsFor(words, kItemGroup));
}

void GradientEngine::encodeScan(const Buffer& values, const Buffer& offsets, const Buffer& blockSums, uint count)
{
	const ScanUniforms u{count};
	const uint blocks = groupsFor(count, kScanBlock);
	device_.dispatch(Kernel::ScanReduce, &u, sizeof(u), {values, blockSums}, blocks);
	device_.dispatch(Kernel::ScanSpine, &u, sizeof(u), {blockSums, offsets}, 1);
	device_.dispatch(Kernel::ScanApply, &u, sizeof(u), {values, blockSums, offsets}, blocks);
}

void GradientEngine::encodeForward(const GaussianModel& m, const FrameUniforms& f)
{
	const uint tiles = f.tilesX * f.tilesY, gaussianGroups = groupsFor(m.count, kItemGroup);
	const auto dispatch = [&](Kernel kernel, const std::vector<Buffer>& buffers, uint groups) {
		device_.dispatch(kernel, &f, sizeof(f), buffers, groups);
	};
	clear(tileCounts_, tiles);
	clear(tileCursors_, tiles);
	dispatch(Kernel::ProjectSplats, {m.position, m.opacity, m.logScale, m.rotation, m.dc, m.shRest, splats_, pairCounts_,
		tileCounts_}, gaussianGroups);
	encodeScan(pairCounts_, pairOffsets_, pairBlockSums_, m.count);
	encodeScan(tileCounts_, tileStarts_[f.viewSlot], tileBlockSums_, tiles);
	dispatch(Kernel::EmitPairs, {splats_, pairCounts_, pairOffsets_, tileStarts_[f.viewSlot], tileCursors_, entries_, pairSplat_,
		pairGradients_}, gaussianGroups);
	for (Kernel sort : {Kernel::SortShortTiles, Kernel::SortLongTiles})
		dispatch(sort, {tileStarts_[f.viewSlot], tileCursors_, entries_}, tiles);
	dispatch(Kernel::CutSlices, {tileStarts_[f.viewSlot], tileCursors_, sliceStarts_, slices_, blendGroups_}, 1);
	device_.dispatch(Kernel::BlendTiles, &f, sizeof(f), {tileStarts_[f.viewSlot], tileCursors_, entries_, pairSplat_, splats_,
		color_, exit_, depths_, slices_, slicePixels_}, blendGroups_);
	dispatch(Kernel::JoinSlices, {tileStarts_[f.viewSlot], sliceStarts_, slicePixels_, color_, depths_}, tiles);
}

void GradientEngine::encodeBackward(const GaussianModel& m, const FrameUniforms& f, const Buffer& target)
{
	const uint pixelGroups = groupsFor(f.width * f.height, kItemGroup);
	const auto dispatch = [&](Kernel kernel, const std::vector<Buffer>& buffers, uint groups) {
		device_.dispatch(kernel, &f, sizeof(f), buffers, groups);
	};
	dispatch(Kernel::SsimTerms, {color_, target, ssimTerms_}, pixelGroups);
	dispatch(Kernel::LossGradient, {color_, target, ssimTerms_, pixelGradient_}, pixelGroups);
	device_.dispatch(Kernel::BackpropTiles, &f, sizeof(f), {tileStarts_[f.viewSlot], tileCursors_, entries_, pairSplat_, splats_,
		exit_, depths_, pixelGradient_, pairGradients_, slices_, slicePixels_}, blendGroups_);
	dispatch(Kernel::GatherGradients, {m.position, m.opacity, m.logScale, m.rotation, m.shRest, splats_, pairCounts_,
		pairOffsets_, pairGradients_, gradients_.records, gradients_.visibility}, groupsFor(m.count, kItemGroup));
}

void GradientEngine::encode(const GaussianModel& m, FrameUniforms f, const Buffer* target)
{
	f.gaussianCount = m.count;
	f.pairCapacity = uint(pairCapacity_);
	// In a small image a few crowded tiles hold up the whole GPU. In a larger one the others keep it busy meanwhile, and
	// slices would only add work: they also blend what the slices before them hide.
	f.sliceLength = f.tilesX * f.tilesY <= kFewTiles ? sliceLength_ : UINT_MAX;
	reserveGaussians(m.count);
	reserveImage(f);
	encodeForward(m, f);
	if (target)
		encodeBackward(m, f, *target);
	tileTotals_[f.viewSlot] = f.tilesX * f.tilesY;
}

bool GradientEngine::settle()
{
	device_.finish();
	uint most = 0;
	for (uint slot = 0; slot < kMaxBatchViews; ++slot)
		if (const uint tiles = std::exchange(tileTotals_[slot], 0u))
		{
			pairCount_ = static_cast<const uint*>(tileStarts_[slot]->contents())[tiles];
			sliceCount_ = static_cast<const uint*>(sliceStarts_->contents())[tiles];
			most = std::max(most, pairCount_);
		}
	if (most <= pairCapacity_)
		return true;
	reservePairs(size_t(most * kPairGrowth));
	return false;
}

void GradientEngine::render(const GaussianModel& m, const FrameUniforms& frame)
{
	FrameUniforms f = frame;
	f.viewSlot = 0;
	do
		encode(m, f, nullptr);
	while (!settle());
}

void GradientEngine::renderAndDifferentiate(const GaussianModel& m, const FrameUniforms& frame, const Buffer& target,
	uint viewSlot)
{
	do
		encodeView(m, frame, target, viewSlot);
	while (!settle());
}

void GradientEngine::encodeView(const GaussianModel& m, const FrameUniforms& frame, const Buffer& target, uint viewSlot)
{
	if (target->size() < size_t(frame.width) * frame.height * sizeof(uint) || viewSlot >= kMaxBatchViews)
		throw std::invalid_argument("the target must have the size of the frame, and the slot must exist");
	reserve(gradients_.records, size_t(kMaxBatchViews) * m.count * sizeof(SplatGradient));
	reserve(gradients_.visibility, size_t(kMaxBatchViews) * m.count * sizeof(uint));
	FrameUniforms f = frame;
	f.viewSlot = viewSlot;
	encode(m, f, &target);
}

float3 GradientEngine::pixel(uint x, uint y) const
{
	const half* p = static_cast<const half*>(color_->contents()) + 4 * (size_t(y) * width_ + x);
	return float3{float(p[0]), float(p[1]), float(p[2])};
}
