// Training as a whole, on a scene small enough for the emulated GPU.
#pragma once
#include "../engine/InitialGaussians.h"
#include "../engine/Trainer.h"
#include "check.h"
#include "pipeline_tests.h"

inline void startsFromPoints()
{
	std::mt19937 generator(3);
	std::vector<float> points, colors;
	constexpr uint kCount = 300;
	for (uint i = 0; i < 3 * kCount; ++i)
	{
		points.push_back(float(generator() % 1000) / 100.0f);
		colors.push_back(float(generator() % 256) / 255.0f);
	}
	const std::vector<float> squares = meanSquaredNeighbourDistance(points.data(), kCount);
	for (uint i = 0; i < kCount; ++i)
	{
		std::vector<float> all;
		for (uint j = 0; j < kCount; ++j)
			if (j != i)
			{
				float d = 0;
				for (int k = 0; k < 3; ++k)
					d += (points[3 * i + k] - points[3 * j + k]) * (points[3 * i + k] - points[3 * j + k]);
				all.push_back(d);
			}
		std::sort(all.begin(), all.end());
		CHECK_NEAR("nearest neighbours", squares[i], (all[0] + all[1] + all[2]) / 3, 1e-4);
	}
	const GaussianSet set = initialGaussians(points.data(), colors.data(), kCount, 0.2f, true);
	CHECK("points and six faces of 16 x 16", set.count() == kCount + 6 * 256);
	CHECK_NEAR("opacity", 1 / (1 + std::exp(-set.opacity[5])), 0.2, 1e-6);
	CHECK_NEAR("box opacity", 1 / (1 + std::exp(-set.opacity[kCount + 5])), 0.05, 1e-6);
	CHECK_NEAR("colour", 0.5 + kShC0 * set.dc[17], colors[17], 1e-6);
	CHECK_NEAR("scale", set.logScale[7], 0.5 * std::log(squares[2]), 1e-5);
	const auto [low, high] = std::minmax_element(set.position.begin() + 3 * kCount, set.position.end());
	CHECK("the box holds the points", *low <= 0.1f && *high >= 9.9f);
}

inline TrainingSettings trainingSettings()
{
	TrainingSettings s{};
	s.beta1 = 0.6f;
	s.beta2 = 0.9985f;
	s.epsilon = 1e-8f;
	s.averageDecay = 0.9f;
	s.lambdaL1 = 0.8f;
	s.lambdaL2 = 6.0f;
	s.lambdaDssim = 0.2f;
	s.compactBoxMult = 1.0f;
	s.frontTransmittance = 0.9f;
	s.frequency.minGradient = 2e-5f;
	s.density.denseExtent = 0.02f;
	return s;
}

inline TrainingView viewFrom(float x, uint width, uint height)
{
	const FrameUniforms f = testFrame(width, height, 0);
	TrainingView view{};
	std::copy_n(f.view, 16, view.view);
	view.view[12] = -x;
	view.cameraPosition[0] = x;
	view.cameraPosition[2] = -4.0f;
	view.tanHalfFovX = f.tanHalfFovX;
	view.tanHalfFovY = f.tanHalfFovY;
	view.width = width;
	view.height = height;
	return view;
}

inline void learnsAScene(ComputeDevice& device)
{
	constexpr uint kWidth = 64, kHeight = 48, kViews = 4;
	const GaussianSet truth = randomGaussians(120, -1.9f, 41, 0.8f);
	Trainer painter(device, truth, trainingSettings());
	std::vector<float> points, colors;
	for (uint i = 0; i < truth.count(); i += 2)  // half of the points, so that density has work to do
		for (uint k = 0; k < 3; ++k)
		{
			points.push_back(truth.position[3 * i + k]);
			colors.push_back(0.5f);
		}
	Trainer trainer(device, initialGaussians(points.data(), colors.data(), uint(points.size() / 3), 0.2f, false),
		trainingSettings());
	std::vector<float> wanted(3 * kWidth * kHeight), got(wanted.size());
	const auto errorOf = [&](Trainer& t, float x) {
		painter.render(viewFrom(x, kWidth, kHeight), 3, wanted.data());
		t.render(viewFrom(x, kWidth, kHeight), 0, got.data());
		double sum = 0;
		for (size_t i = 0; i < got.size(); ++i)
			sum += (got[i] - wanted[i]) * (got[i] - wanted[i]);
		return sum / double(got.size());
	};
	std::vector<uint> images;
	for (uint v = 0; v < kViews; ++v)
	{
		const TrainingView view = viewFrom(0.5f * v - 0.75f, kWidth, kHeight);
		painter.render(view, 3, wanted.data());
		std::vector<uint> pixels(kWidth * kHeight);
		for (size_t i = 0; i < wanted.size(); ++i)
			pixels[i / 3] |= uint(std::lround(255 * wanted[i])) << (8 * (i % 3));
		images.push_back(trainer.addImage(view, pixels.data()));
	}
	trainer.prepareDetailMaps(images);

	const double before = errorOf(trainer, 0.1f);  // a camera that is not trained on
	const uint start = trainer.model().count;
	constexpr uint kIterations = 90;
	uint afterSplits = 0;
	for (uint i = 1; i <= kIterations; ++i)
	{
		IterationPlan plan{.iteration = i, .viewCount = 2, .images = {images[i % 4], images[(i + 2) % 4]}};
		plan.rates = {.position = 2e-3f, .dc = 0.02f, .shRest = 1e-3f, .opacity = 0.05f, .scale = 0.03f, .rotation = 4e-3f};
		plan.collectStatistics = i <= 60;
		plan.measureFrequencies = i <= 40 && i % 5 == 0;
		plan.entropyWeight = i > 40 && i < 50 ? 0.03f : 0.0f;
		plan.scaleRegularizer = 1e-7f;
		plan.event = i == 20 ? DensityEvent::LongAxis : i == 40 ? DensityEvent::Structure
			: i == 60 ? DensityEvent::LongAxisGatedByOpacity : DensityEvent::None;
		plan.lastStructureEvent = i == 40;
		plan.decayOpacity = i == 45;
		plan.pruneFaint = i == 60;
		plan.startAveraging = i == 70;
		trainer.run(plan);
		if (i == 20)
			afterSplits = trainer.model().count;
	}
	trainer.finish();
	const double after = errorOf(trainer, 0.1f);
	CHECK("splitting adds Gaussians", afterSplits > start);
	CHECK("the error falls to a tenth", after < 0.1 * before);
	if (after >= 0.1 * before)
		std::printf("     mean squared error %g -> %g with %u Gaussians\n", before, after, trainer.model().count);
	const GaussianSet result = downloadGaussians(trainer.model());
	for (const auto* field : {&result.position, &result.opacity, &result.logScale, &result.rotation, &result.dc})
		for (float value : *field)
			CHECK("every value is a number", std::isfinite(value));
}

// Density events must see the Gaussians where the optimizer has put them in the same iteration.
inline void changesDensityAfterTheStep(ComputeDevice& device)
{
	const GaussianSet start = randomGaussians(40, -1.9f, 41, 0.8f);
	const auto opacitiesAfter = [&](bool decay, float rate) {
		Trainer trainer(device, start, trainingSettings());
		const uint image = trainer.addImage(viewFrom(0.0f, 32, 24), std::vector<uint>(32 * 24, 0x00806040u).data());
		IterationPlan plan{.iteration = 1, .viewCount = 1, .images = {image}, .rates = {.opacity = rate}};
		plan.decayOpacity = decay;
		trainer.run(plan);
		trainer.finish();
		return downloadGaussians(trainer.model()).opacity;
	};
	const auto share = [](float raw) { return 1.0 / (1.0 + std::exp(-double(raw))); };
	const std::vector<float> still = opacitiesAfter(false, 0.0f), moved = opacitiesAfter(false, 0.7f),
		decayed = opacitiesAfter(true, 0.7f);
	uint changed = 0;
	for (size_t i = 0; i < moved.size(); ++i)
	{
		changed += std::abs(moved[i] - still[i]) > 0.5f;
		CHECK_NEAR("the step, then the decay", share(decayed[i]), 0.9 * share(moved[i]), 1e-5);
	}
	CHECK("finishing waits for the last step", changed > 20);
}

inline void runTrainerTests(ComputeDevice& device)
{
	startsFromPoints();
	changesDensityAfterTheStep(device);
	learnsAScene(device);
}
