// Lets the library run on the emulated GPU, to test its callers where no GPU can be reached.
#include "../engine/MetalDevice.h"
#include "EmulatedDevice.h"

std::unique_ptr<ComputeDevice> makeMetalDevice(KernelTiming) { return std::make_unique<EmulatedDevice>(); }
