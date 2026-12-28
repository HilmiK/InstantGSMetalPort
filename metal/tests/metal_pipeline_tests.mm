// The pipeline tests on the real GPU, then timings on synthetic scenes.
#include "../engine/MetalDevice.h"
#include "optimizer_tests.h"
#include "density_tests.h"
#include "trainer_tests.h"
#import <Foundation/Foundation.h>
#include <chrono>

namespace {

double milliseconds(ComputeDevice& device, const GaussianSet& set, const FrameUniforms& f, uint& pairs)
{
	const Buffer target = uploadImage(device, std::vector<uint>(size_t(f.width) * f.height, 0x00806040u));
	GaussianModel model = uploadGaussians(device, set);
	GradientEngine engine(device);
	AdamOptimizer optimizer(device, model.count);
	AdamStep step{};
	step.viewCount = 1;
	step.shDegree = 3;
	step.beta1 = 0.6f;
	step.beta2 = 0.9985f;
	step.epsilon = 1e-8f;
	step.collectStatistics = true;
	engine.renderAndDifferentiate(model, f, target);  // sizes the buffers
	device.takeKernelSeconds();
	constexpr int kRuns = 5;
	const auto start = std::chrono::steady_clock::now();
	for (int run = 0; run < kRuns; ++run)
	{
		engine.renderAndDifferentiate(model, f, target);
		optimizer.step(model, engine.gradients(), step);  // rates of zero keep the scene as it is
	}
	pairs = engine.pairCount();
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / kRuns;
}

void benchmark()
{
	const auto whole = makeMetalDevice(), timed = makeMetalDevice(KernelTiming::PerKernel);
	struct Case { uint gaussians, width, height; float logScale; };
	for (const Case c : {Case{200'000, 400, 266, -4.6f}, Case{500'000, 800, 532, -4.9f}, Case{1'000'000, 1600, 1064, -5.2f}})
		@autoreleasepool
		{
			const GaussianSet set = randomGaussians(c.gaussians, c.logScale, 7);
			FrameUniforms f = testFrame(c.width, c.height, c.gaussians);
			f.compactBoxMult = 0.25f;
			f.lambdaL1 = 0.35f;
			f.lambdaL2 = 6.0f;
			f.lambdaDssim = 0.65f;
			uint pairs = 0;
			const double total = milliseconds(*whole, set, f, pairs);
			std::printf("\n%u Gaussians, %ux%u, %u splat/tile pairs: %.1f ms per training view and step\n", c.gaussians, c.width,
				c.height, pairs, total);
			milliseconds(*timed, set, f, pairs);
			const std::vector<double> seconds = timed->takeKernelSeconds();
			for (size_t k = 0; k < seconds.size(); ++k)
				std::printf("  %-18s %7.2f ms\n", kernelInfo(Kernel(k)).name, seconds[k] * 1000.0 / 5);
		}
}

}

int main()
{
	try
	{
		const auto device = makeMetalDevice();
		runPipelineTests(*device);
		runOptimizerTests(*device);
		runDensityTests(*device);
		runTrainerTests(*device);
		if (testResult("pipeline on the real GPU") != 0)
			return 1;
		benchmark();
		return 0;
	}
	catch (const std::exception& error)
	{
		std::printf("FAIL pipeline on the real GPU: %s\n", error.what());
		return 1;
	}
}
