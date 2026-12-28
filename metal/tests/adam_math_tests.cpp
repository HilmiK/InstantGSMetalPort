#include "../shared/AdamMath.h"
#include "check.h"

int main()
{
	// Values that a half can hold stay the same whatever the noise.
	for (float exact : {0.0f, 1.0f, -0.5f, 1024.0f, 6.103515625e-5f, -5.9604644775390625e-8f, 65504.0f})
		for (float noise : {0.0f, 0.3f, 0.999f})
			CHECK_NEAR("exact half", float(roundToHalf(exact, noise)), exact, 0.0);

	// Others round up as often as they are close to the upper neighbour, so the mean is kept.
	for (float value : {1.0002f, -0.33337f, 123.456f, 3.3e-6f, 7.1e-8f})
	{
		double sum = 0;
		constexpr int kSamples = 4096;
		for (int i = 0; i < kSamples; ++i)
			sum += float(roundToHalf(value, (float(i) + 0.5f) / kSamples));
		CHECK_NEAR("mean of rounding", sum / kSamples / value, 1.0, 2e-3);
	}
	CHECK_NEAR("overflow is limited", float(roundToHalf(1e9f, 0.5f)), 65504.0, 0.0);
	CHECK_NEAR("negative overflow is limited", float(roundToHalf(-1e9f, 0.5f)), -65504.0, 0.0);

	double mean = 0, meanProduct = 0;
	constexpr uint kDraws = 20000;
	for (uint i = 0; i < kDraws; ++i)
	{
		const float a = hashNoise(7, i, 0), b = hashNoise(8, i, 0);
		CHECK("noise is in [0, 1)", a >= 0.0f && a < 1.0f);
		mean += a / kDraws;
		meanProduct += a * b / kDraws;
	}
	CHECK_NEAR("noise mean", mean, 0.5, 0.01);
	CHECK_NEAR("noise of two steps is unrelated", meanProduct, 0.25, 0.01);
	return testResult("optimizer maths");
}
