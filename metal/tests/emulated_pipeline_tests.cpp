#include "EmulatedDevice.h"
#include "pipeline_tests.h"

int main()
{
	EmulatedDevice device;
	runPipelineTests(device);
	return testResult("pipeline on the emulated GPU");
}
