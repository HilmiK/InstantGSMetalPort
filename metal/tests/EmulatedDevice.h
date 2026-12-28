#pragma once
#include <functional>
#include "../engine/ComputeDevice.h"

// Runs the Metal kernels, compiled as C++, with one CPU thread per GPU thread of a threadgroup.
// Like a GPU it starts late: nothing has run before finish(), so a missing wait shows up in the tests.
class EmulatedDevice : public ComputeDevice
{
public:
	Buffer makeBuffer(size_t bytes) override;
	void dispatch(Kernel kernel, const void* uniforms, size_t uniformBytes, const std::vector<Buffer>& buffers,
		uint groups) override;
	void dispatch(Kernel kernel, const void* uniforms, size_t uniformBytes, const std::vector<Buffer>& buffers,
		const Buffer& groups) override;
	void finish() override;

private:
	std::vector<std::function<void()>> pending_;
};
