#include "EmulatedDevice.h"
#include "optimizer_tests.h"
#include "density_tests.h"

int main()
{
	EmulatedDevice device;
	runOptimizerTests(device);
	runDensityTests(device);
	return testResult("training on the emulated GPU");
}
