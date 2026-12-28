#pragma once
#include "ComputeDevice.h"

// Timed runs each kernel in its own command buffer, which is slower but tells the kernels apart.
enum class KernelTiming { Off, PerKernel };

// Throws std::runtime_error when this process has no GPU or the kernels do not compile.
std::unique_ptr<ComputeDevice> makeMetalDevice(KernelTiming timing = KernelTiming::Off);
