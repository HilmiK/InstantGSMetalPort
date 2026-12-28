#include "EmulatedDevice.h"
#include "trainer_tests.h"

int main()
{
	EmulatedDevice device;
	runTrainerTests(device);
	return testResult("whole training on the emulated GPU");
}
