// The port through which the pipeline reaches a GPU, or an emulation of one.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include "../shared/SplatTypes.h"

enum class Kernel
{
	ClearWords, ProjectSplats, ScanReduce, ScanSpine, ScanApply, EmitPairs, SortShortTiles, SortLongTiles, CutSlices, BlendTiles, JoinSlices,
	SsimTerms, LossGradient, BackpropTiles, GatherGradients, CountVisible, AdamStep, MeasureFrequencies, Count
};

struct KernelInfo
{
	const char* name;
	uint threadsPerGroup;
	std::vector<uint> threadgroupBytes;
};

const KernelInfo& kernelInfo(Kernel kernel);

constexpr uint kItemGroup = 64;  // threads per group of a kernel that handles one item per thread
constexpr uint groupsFor(uint items, uint perGroup) { return (items + perGroup - 1) / perGroup; }

class DeviceBuffer
{
public:
	virtual ~DeviceBuffer() = default;
	virtual void* contents() = 0;
	virtual size_t size() const = 0;
};
using Buffer = std::shared_ptr<DeviceBuffer>;

class ComputeDevice
{
public:
	virtual ~ComputeDevice() = default;
	virtual Buffer makeBuffer(size_t bytes) = 0;
	// Uniforms go to buffer 0 and are copied. The buffers follow from index 1.
	virtual void dispatch(Kernel kernel, const void* uniforms, size_t uniformBytes,
		const std::vector<Buffer>& buffers, uint groups) = 0;
	// The same with the number of groups in the first word of a buffer, which an earlier kernel may write. The two words
	// after it must be one.
	virtual void dispatch(Kernel kernel, const void* uniforms, size_t uniformBytes,
		const std::vector<Buffer>& buffers, const Buffer& groups) = 0;
	// Runs everything dispatched so far. The contents of buffers are valid afterwards.
	virtual void finish() = 0;
	// GPU time of each kernel since the last call, in seconds, when the device measures it.
	virtual std::vector<double> takeKernelSeconds() { return {}; }
};
