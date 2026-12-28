#include "MetalDevice.h"
#import <Metal/Metal.h>
#include <stdexcept>
#include <string>

extern const char* const kSplattingSource;  // written by Check.command from kernels/ and shared/

namespace {

[[noreturn]] void fail(const std::string& what, NSError* error = nil)
{
	throw std::runtime_error(error ? what + ": " + error.localizedDescription.UTF8String : what);
}

class MetalBuffer : public DeviceBuffer
{
public:
	explicit MetalBuffer(id<MTLBuffer> buffer) : buffer(buffer) {}
	void* contents() override { return buffer.contents; }
	size_t size() const override { return buffer.length; }
	const id<MTLBuffer> buffer;
};

class MetalDevice : public ComputeDevice
{
public:
	explicit MetalDevice(KernelTiming timing) : timing_(timing), seconds_(size_t(Kernel::Count))
	{
		device_ = MTLCreateSystemDefaultDevice();
		if (!device_)
			fail("no Metal GPU is available to this process (a sandbox can hide it)");
		queue_ = [device_ newCommandQueue];
		MTLCompileOptions* options = [MTLCompileOptions new];
		options.mathMode = MTLMathModeRelaxed;  // the projection tests for infinities
		NSError* error = nil;
		id<MTLLibrary> library = [device_ newLibraryWithSource:@(kSplattingSource) options:options error:&error];
		if (!library)
			fail("the kernels do not compile", error);
		for (size_t k = 0; k < size_t(Kernel::Count); ++k)
		{
			const KernelInfo& info = kernelInfo(Kernel(k));
			id<MTLFunction> function = [library newFunctionWithName:@(info.name)];
			id<MTLComputePipelineState> pipeline =
				function ? [device_ newComputePipelineStateWithFunction:function error:&error] : nil;
			if (!pipeline)
				fail(std::string("no pipeline for ") + info.name, error);
			if (pipeline.maxTotalThreadsPerThreadgroup < info.threadsPerGroup)
				fail(std::string(info.name) + " needs more threads per threadgroup than this GPU allows");
			if (!info.threadgroupBytes.empty() && pipeline.threadExecutionWidth != kSimdWidth)
				fail(std::string(info.name) + " needs SIMD groups of 32 threads");
			pipelines_.push_back(pipeline);
		}
	}

	Buffer makeBuffer(size_t bytes) override
	{
		// The CPU and GPU share memory, so results are read without a copy.
		id<MTLBuffer> buffer = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		if (!buffer)
			fail("cannot allocate " + std::to_string(bytes >> 20) + " MiB of GPU memory");
		return std::make_shared<MetalBuffer>(buffer);
	}

	void dispatch(Kernel kernel, const void* uniforms, size_t uniformBytes, const std::vector<Buffer>& buffers,
		uint groups) override
	{
		encode(kernel, uniforms, uniformBytes, buffers);
		[encoder_ dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:groupSize(kernel)];
		time(kernel);
	}

	void dispatch(Kernel kernel, const void* uniforms, size_t uniformBytes, const std::vector<Buffer>& buffers,
		const Buffer& groups) override
	{
		encode(kernel, uniforms, uniformBytes, buffers);
		[encoder_ dispatchThreadgroupsWithIndirectBuffer:static_cast<MetalBuffer&>(*groups).buffer indirectBufferOffset:0
			threadsPerThreadgroup:groupSize(kernel)];
		time(kernel);
	}

	void finish() override { complete(); }

	std::vector<double> takeKernelSeconds() override
	{
		return std::exchange(seconds_, std::vector<double>(size_t(Kernel::Count)));
	}

private:
	static MTLSize groupSize(Kernel kernel) { return MTLSizeMake(kernelInfo(kernel).threadsPerGroup, 1, 1); }

	void encode(Kernel kernel, const void* uniforms, size_t uniformBytes, const std::vector<Buffer>& buffers)
	{
		if (!encoder_)
			@autoreleasepool  // the caller may not have one
			{
				commands_ = [queue_ commandBuffer];
				encoder_ = [commands_ computeCommandEncoder];
			}
		const KernelInfo& info = kernelInfo(kernel);
		[encoder_ setComputePipelineState:pipelines_[size_t(kernel)]];
		[encoder_ setBytes:uniforms length:uniformBytes atIndex:0];
		for (size_t i = 0; i < buffers.size(); ++i)
			[encoder_ setBuffer:static_cast<MetalBuffer&>(*buffers[i]).buffer offset:0 atIndex:i + 1];
		for (size_t i = 0; i < info.threadgroupBytes.size(); ++i)
			[encoder_ setThreadgroupMemoryLength:(info.threadgroupBytes[i] + 15) / 16 * 16 atIndex:i];
	}

	void time(Kernel kernel)
	{
		if (timing_ == KernelTiming::PerKernel)
			seconds_[size_t(kernel)] += complete();
	}

	double complete()
	{
		if (!encoder_)
			return 0.0;
		[encoder_ endEncoding];
		[commands_ commit];
		[commands_ waitUntilCompleted];
		id<MTLCommandBuffer> done = commands_;
		encoder_ = nil;
		commands_ = nil;
		if (done.error)
			fail("the GPU stopped with an error", done.error);
		return done.GPUEndTime - done.GPUStartTime;
	}

	KernelTiming timing_;
	std::vector<double> seconds_;
	id<MTLDevice> device_;
	id<MTLCommandQueue> queue_;
	std::vector<id<MTLComputePipelineState>> pipelines_;
	id<MTLCommandBuffer> commands_;
	id<MTLComputeCommandEncoder> encoder_;
};

}

std::unique_ptr<ComputeDevice> makeMetalDevice(KernelTiming timing) { return std::make_unique<MetalDevice>(timing); }
