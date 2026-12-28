// Detail maps, frequency measurement, splitting, cloning and pruning.
#pragma once
#include "../engine/DensityControl.h"
#include "../engine/DetailMap.h"
#include "check.h"
#include "pipeline_tests.h"

inline std::vector<uint> stripes(uint width, uint height, double period)
{
	std::vector<uint> image(width * height);
	for (uint y = 0; y < height; ++y)
		for (uint x = 0; x < width; ++x)
			image[y * width + x] = uint(std::lround(127.5 + 100 * std::sin(2 * M_PI * x / period))) * 0x00010101u;
	return image;
}

inline double centreDetail(double period)
{
	const std::vector<half> map = detailMap(stripes(120, 90, period).data(), 120, 90);
	double sum = 0;
	for (uint y = 35; y < 55; ++y)
		for (uint x = 40; x < 80; ++x)
			sum += float(map[y * 120 + x]) / 800;
	return sum;
}

inline void detailMapsFollowTheTexture()
{
	const double fine = centreDetail(5), middle = centreDetail(11), coarse = centreDetail(30);
	CHECK("finer stripes have more detail", fine > middle && middle > coarse);
	// The levels stand for 1, 1.5, 2.25 and 3.375 pixels.
	CHECK("within the levels", fine < 1.001 && coarse > 1 / 3.375 - 0.001);
	const std::vector<half> flat = detailMap(std::vector<uint>(64 * 48, 0x00808080u).data(), 64, 48);
	for (half value : flat)
		CHECK_NEAR("a flat image has no detail", float(value), 0.0, 1e-3);
}

struct DensityScene
{
	static constexpr uint kCount = 40;
	explicit DensityScene(ComputeDevice& device, uint count = kCount)
		: device(device), set(randomGaussians(count, -2.0f, 31)),
		  scene{uploadGaussians(device, set), AdamOptimizer(device, count), FrequencyMeter(device, count)}
	{
		for (uint i = 0; i < count; ++i)
		{
			opacity(i) = 0.5f;
			statistics(i) = DensityStatistics{0.0f, 0.0f, 10, 1};
		}
		set = downloadGaussians(scene.model);
		settings.longAxisThreshold = 0.00075f;
	}
	float& opacity(uint i) { return static_cast<float*>(scene.model.opacity->contents())[i]; }
	float& logScale(uint i, uint k) { return static_cast<float*>(scene.model.logScale->contents())[3 * i + k]; }
	DensityStatistics& statistics(uint i) { return scene.optimizer.statistics()[i]; }
	FrequencyStatistics& frequency(uint i) { return scene.meter.statistics()[i]; }
	// The Gaussians of the model whose base colour equals that of an original one.
	std::vector<uint> relatives(const GaussianSet& now, uint original) const
	{
		std::vector<uint> found;
		for (uint i = 0; i < now.count(); ++i)
			if (now.dc[3 * i] == set.dc[3 * original] && now.dc[3 * i + 1] == set.dc[3 * original + 1])
				found.push_back(i);
		return found;
	}
	ComputeDevice& device;
	GaussianSet set;
	DensitySettings settings;
	TrainedScene scene;
};

inline float3 pointOf(const GaussianSet& set, uint i)
{
	return {set.position[3 * i], set.position[3 * i + 1], set.position[3 * i + 2]};
}

inline float3 axisOf(const GaussianSet& set, uint i, uint axis)
{
	const float4 q = simd::normalize(float4{set.rotation[4 * i], set.rotation[4 * i + 1], set.rotation[4 * i + 2], set.rotation[4 * i + 3]});
	const RotationColumns r = rotationColumns(q);
	return axis == 0 ? r.c0 : axis == 1 ? r.c1 : r.c2;
}

inline double sigmoidOf(double x) { return 1 / (1 + std::exp(-x)); }

inline void splitsAlongTheLongAxis(ComputeDevice& device)
{
	DensityScene s(device);
	const uint strong = 7, weak = 8, faint = 9;
	s.logScale(strong, 1) = -1.0f;
	s.set = downloadGaussians(s.scene.model);
	s.statistics(strong).absoluteGradient = 10 * 0.00095f;  // 0.00076 after the lowest weight of 0.8
	s.statistics(strong).gradient = 10 * 0.00095f;
	s.statistics(weak).absoluteGradient = 10 * 0.0009f;
	s.statistics(weak).gradient = 10 * 0.0009f;
	s.opacity(faint) = -6.0f;  // below the limit of 0.005
	s.frequency(strong).views = s.frequency(weak).views = 3;
	splitLongAxis(device, s.scene, s.settings, false);

	const GaussianSet now = downloadGaussians(s.scene.model);
	CHECK("one more, one less", now.count() == DensityScene::kCount);
	CHECK("the faint one is gone", s.relatives(now, faint).empty());
	CHECK("the weak one is whole", s.relatives(now, weak).size() == 1);
	const std::vector<uint> pair = s.relatives(now, strong);
	CHECK("the strong one is two", pair.size() == 2);
	if (pair.size() != 2)
		return;
	const float3 centre = 0.5f * (pointOf(now, pair[0]) + pointOf(now, pair[1]));
	const float3 apart = 0.5f * (pointOf(now, pair[0]) - pointOf(now, pair[1]));
	CHECK_NEAR("centred on the parent", simd::length(centre - pointOf(s.set, strong)), 0.0, 1e-5);
	CHECK_NEAR("one deviation apart", simd::length(apart), std::exp(-1.0), 1e-5);
	CHECK_NEAR("along the long axis", std::abs(simd::dot(simd::normalize(apart), axisOf(s.set, strong, 1))), 1.0, 1e-5);
	for (uint i : pair)
	{
		CHECK_NEAR("long axis shrinks", now.logScale[3 * i + 1] + 1.0, std::log(0.55), 1e-5);
		CHECK_NEAR("other axis shrinks", now.logScale[3 * i] - s.set.logScale[3 * strong], 0.5 * std::log(1 - 0.45 * 0.45), 1e-5);
		CHECK_NEAR("opacity falls", sigmoidOf(now.opacity[i]), 0.8 * sigmoidOf(0.5), 1e-5);
		CHECK("same view dependent colour", now.shRest[45 * i + 11] == s.set.shRest[45 * strong + 11]);
		CHECK("fresh statistics", s.statistics(i).everVisible == 0 && s.frequency(i).views == 0);
	}
	const uint whole = s.relatives(now, weak)[0];
	CHECK("gradients are counted anew", s.statistics(whole).views == 0 && s.statistics(whole).everVisible == 1);
	CHECK("frequencies are kept", s.frequency(whole).views == 3);
}

// Fills the optimizer's averages without moving anything.
inline void feelGradients(DensityScene& s, auto opacityGradient)
{
	const uint count = s.scene.model.count;
	const ViewGradients gradients{s.device.makeBuffer(count * sizeof(SplatGradient)),
		s.device.makeBuffer(count * sizeof(uint))};
	SplatGradient* g = static_cast<SplatGradient*>(gradients.records->contents());
	for (uint i = 0; i < count; ++i)
	{
		g[i] = SplatGradient{};
		static_cast<uint*>(gradients.visibility->contents())[i] = kInView;
		g[i].opacity = opacityGradient(i);
	}
	AdamStep step{};
	step.viewCount = 1;
	step.beta1 = 0.6f;
	step.beta2 = 0.9985f;
	step.epsilon = 1e-8f;
	s.scene.optimizer.step(s.scene.model, gradients, step);
}

inline void favoursConflictingGradients(ComputeDevice& device)
{
	DensityScene s(device);
	feelGradients(s, [](uint) { return 1e-5f; });
	s.statistics(3).absoluteGradient = 10 * 0.0002f;  // weight 0.8 + 25 when no direction dominates
	splitLongAxis(device, s.scene, s.settings, false);
	CHECK("a conflict splits earlier", s.scene.model.count == DensityScene::kCount + 1);
	const std::vector<uint> pair = s.relatives(downloadGaussians(s.scene.model), 3);
	for (uint i = 0; i < s.scene.model.count; ++i)
	{
		const bool isNew = std::find(pair.begin(), pair.end(), i) != pair.end();
		CHECK("only new ones start afresh", (s.scene.optimizer.opacityMeanSquare(i, 0.9985f, 1) == 0.0f) == isNew);
	}
}

inline void keepsTheOptimizerState(ComputeDevice& device)
{
	OptimizerScene source(device), reference(device);
	TrainedScene scene{source.model, source.optimizer, FrequencyMeter(device, source.kCount)};
	for (int t = 0; t < 5; ++t)
	{
		scene.optimizer.step(scene.model, source.gradients, source.step);
		reference.optimizer.step(reference.model, reference.gradients, reference.step);
	}
	const GaussianSet before = downloadGaussians(scene.model);
	DensitySettings settings;
	settings.pruneMinOpacity = 0.0f;
	pruneFaint(device, scene, settings);
	const GaussianSet sorted = downloadGaussians(scene.model);
	CHECK("nothing is pruned", sorted.count() == source.kCount);
	// The gradients follow their Gaussians, so both optimizers must continue in the same way.
	std::vector<uint> origin(source.kCount);
	for (uint i = 0; i < source.kCount; ++i)
		for (uint j = 0; j < source.kCount; ++j)
			if (sorted.dc[3 * i] == before.dc[3 * j] && sorted.dc[3 * i + 1] == before.dc[3 * j + 1])
				origin[i] = j;
	bool moved = false;
	for (uint v = 0; v < source.kViews; ++v)
		for (uint i = 0; i < source.kCount; ++i)
		{
			source.at(v, i) = reference.at(v, origin[i]);
			source.seen(v, i) = reference.seen(v, origin[i]);
			moved |= origin[i] != i;
		}
	CHECK("the order changes", moved);
	scene.optimizer.step(scene.model, source.gradients, source.step);
	reference.optimizer.step(reference.model, reference.gradients, reference.step);
	const GaussianSet a = downloadGaussians(scene.model), b = downloadGaussians(reference.model);
	for (uint i = 0; i < source.kCount; ++i)
	{
		CHECK_NEAR("opacity continues", a.opacity[i], b.opacity[origin[i]], 1e-6);
		CHECK_NEAR("scale continues", a.logScale[3 * i + 1], b.logScale[3 * origin[i] + 1], 1e-6);
		CHECK_NEAR("colour continues", a.shRest[45 * i + 4], b.shRest[45 * origin[i] + 4], 1.3e-4);
	}
}

inline void densifiesStructure(ComputeDevice& device)
{
	DensityScene s(device);
	s.settings.denseExtent = 0.2f;
	s.settings.optimizerPruneFraction = 0.0f;
	const uint clone = 1, split = 2, lowDetail = 3, unseen = 4, transparent = 5, strong = 6, partial = 11, ordinary = 12;
	for (uint i = 0; i < DensityScene::kCount; ++i)
		s.frequency(i) = FrequencyStatistics{.views = 10, .split = {1, 1, 1}};
	s.statistics(clone).gradient = 10 * 0.0003f;
	for (uint k = 0; k < 3; ++k)
	{
		s.logScale(clone, k) = -3.0f;
		s.logScale(split, k) = s.logScale(partial, k) = -1.0f - 0.1f * k;
	}
	for (uint i : {split, partial})
	{
		s.statistics(i).absoluteGradient = 10 * 0.0003f;
		s.frequency(i) = {.views = 10, .high = 9, .split = {3, 1, 2}};
	}
	const auto probes = [&](uint i, uint cell, uint high, float loss) {
		s.scene.meter.probes()[i].cells[cell] = {10, uint16_t(high)};
		s.scene.meter.probes()[i].loss[cell] = loss;
	};
	for (uint cell = 0; cell < kProbeCells; ++cell)
	{
		probes(split, cell, 10, 1.0f);
		// Only the first third along x has both high frequencies and loss.
		probes(partial, cell, cell / 9 == 1 ? 0 : 10, cell / 9 == 2 ? 0.1f : 1.0f);
	}
	s.frequency(lowDetail).low = 9;
	s.statistics(unseen).everVisible = 0;
	s.opacity(transparent) = -3.5f;
	s.opacity(strong) = 4.0f;
	s.set = downloadGaussians(s.scene.model);
	densifyStructure(device, s.scene, s.settings, 200);

	const GaussianSet now = downloadGaussians(s.scene.model);
	CHECK("a small one is cloned", s.relatives(now, clone).size() == 2);
	for (uint i : s.relatives(now, clone))
		CHECK_NEAR("a clone is a copy", simd::length(pointOf(now, i) - pointOf(s.set, clone)), 0.0, 0.0);
	CHECK("little detail is pruned", s.relatives(now, lowDetail).empty());
	CHECK("unseen is pruned", s.relatives(now, unseen).empty());
	CHECK("transparent is pruned", s.relatives(now, transparent).empty());
	CHECK("ordinary stays", s.relatives(now, ordinary).size() == 1);
	CHECK_NEAR("opacity gets a ceiling", sigmoidOf(now.opacity[s.relatives(now, strong)[0]]), 0.8, 1e-5);
	CHECK_NEAR("lower opacity stays", now.opacity[s.relatives(now, ordinary)[0]], 0.5, 1e-5);

	const std::vector<uint> grid = s.relatives(now, split);
	CHECK("a grid of 3 x 1 x 2 replaces it", grid.size() == 6);
	float3 mean{0, 0, 0};
	double lowest = 1e9, highest = -1e9;
	for (uint i : grid)
	{
		mean += pointOf(now, i) / 6.0f;
		const double along = simd::dot(pointOf(now, i) - pointOf(s.set, split), axisOf(s.set, split, 0));
		lowest = std::min(lowest, along);
		highest = std::max(highest, along);
		CHECK_NEAR("x shrinks by 3", now.logScale[3 * i], -1.0 - std::log(3.0), 1e-5);
		CHECK_NEAR("y stays", now.logScale[3 * i + 1], -1.1, 1e-5);
		CHECK_NEAR("z shrinks by 2", now.logScale[3 * i + 2], -1.2 - std::log(2.0), 1e-5);
	}
	CHECK_NEAR("centred on the parent", simd::length(mean - pointOf(s.set, split)), 0.0, 1e-5);
	// Cells as wide as a uniform distribution of the same variance, so sqrt(12) deviations in all.
	CHECK_NEAR("spread", highest - lowest, 2 * std::sqrt(12.0) * std::exp(-1.0) / 3, 1e-5);

	const std::vector<uint> part = s.relatives(now, partial);
	CHECK("only the cells that need it", part.size() == 2);
	for (uint i : part)
		CHECK("on the first side", simd::dot(pointOf(now, i) - pointOf(s.set, partial), axisOf(s.set, partial, 0)) < 0);
	CHECK("statistics start again", s.statistics(0).views == 0 && s.frequency(0).views == 0
		&& s.scene.meter.probes()[0].cells[5].seen == 0);
}

inline void prunesWhatTheLossIgnores(ComputeDevice& device)
{
	constexpr uint kCount = 200;
	DensityScene s(device, kCount);
	// The square of the gradient says how much the loss cares about an opacity.
	feelGradients(s, [](uint i) { return 1e-6f * float(1 + (i * 37) % kCount); });
	for (uint i = 0; i < kCount; ++i)
	{
		s.frequency(i) = {.views = 10, .split = {1, 1, 1}};
		s.statistics(i) = DensityStatistics{0.0f, 0.0f, 10, 1};
	}
	s.settings.optimizerPruneFraction = 0.25f;
	densifyStructure(device, s.scene, s.settings, 200);
	const GaussianSet now = downloadGaussians(s.scene.model);
	CHECK("a quarter goes", now.count() == kCount - 50);
	for (uint i = 0; i < kCount; ++i)
		CHECK("the least important ones", s.relatives(now, i).empty() == ((i * 37) % kCount < 50));
}

inline void decaysOpacity(ComputeDevice& device)
{
	DensityScene s(device);
	decayOpacity(s.scene, s.settings, 250);
	CHECK_NEAR("a tenth less", sigmoidOf(s.opacity(3)), 0.9 * sigmoidOf(0.5), 1e-5);
}

inline void measuresFrequencies(ComputeDevice& device)
{
	// One round Gaussian in front of the camera, over a map that asks for `detail` cycles per pixel.
	GaussianSet set = randomGaussians(3, -1.2f, 5);
	for (uint i = 0; i < 3; ++i)
		for (uint k = 0; k < 3; ++k)
		{
			set.position[3 * i + k] = i == 0 ? 0.0f : i == 1 ? 0.3f * k : -9.0f;
			set.logScale[3 * i + k] = -1.2f - (k == 1 ? 0.7f : 0.0f);
			set.rotation[4 * i + 1 + k] = 0.0f;
		}
	set.opacity = {3.0f, -1.0f, 3.0f};  // the second is too faint to count
	FrameUniforms f = testFrame(80, 60, 3);
	f.lambdaL1 = 1.0f;
	const GaussianModel model = uploadGaussians(device, set);
	GradientEngine engine(device);
	std::vector<uint> target(80 * 60);
	for (uint p = 0; p < target.size(); ++p)
		target[p] = p % 80 < 40 ? 0x00ffffffu : 0u;  // so that the position has a gradient
	engine.renderAndDifferentiate(model, f, uploadImage(device, target), 1);
	const float detail = 0.35f;
	const Buffer map = device.makeBuffer(80 * 60 * sizeof(half));
	std::fill_n(static_cast<half*>(map->contents()), 80 * 60, half(detail));

	FrequencyMeter meter(device, 3);
	FrequencySettings settings;
	const auto measure = [&] { meter.measure(model, engine, map, f, 1, 5, settings); };
	measure();
	const FrequencyStatistics& s = meter.statistics()[0];
	const double focal = 80 / (2 * 0.6), wide = std::exp(-1.2) * focal / 4 * detail, narrow = wide * std::exp(-0.7);
	CHECK("counted once", s.views == 1);
	CHECK("x splits", s.split[0] == uint(std::ceil(std::sqrt(wide))) && s.split[0] == 2);
	CHECK("y does not", s.split[1] == uint(std::ceil(std::sqrt(std::max(narrow, 1.0)))));
	CHECK("z points at the camera", s.split[2] == 1);
	CHECK("more detail than it can show", s.high == 1 && s.low == 0);
	CHECK("faint ones do not count", meter.statistics()[1].views == 0);
	CHECK("nor those behind the camera", meter.statistics()[2].views == 0);
	for (uint cell = 0; cell < kProbeCells; ++cell)
	{
		CHECK("every probe is in the image", meter.probes()[0].cells[cell].seen == 1);
		CHECK("and sees high frequencies", meter.probes()[0].cells[cell].high == 1);
		CHECK("and loss", meter.probes()[0].loss[cell] > 0.0f);
	}
	std::fill_n(static_cast<half*>(map->contents()), 80 * 60, half(0.01f));
	measure();
	CHECK("a smooth place", s.views == 2 && s.high == 1 && s.low == 1 && s.split[0] == 2);
	CHECK("probes agree", meter.probes()[0].cells[4].seen == 2 && meter.probes()[0].cells[4].high == 1);

	meter.restart(3);
	for (uint p = 0; p < 80 * 60; ++p)
		static_cast<half*>(map->contents())[p] = p % 80 < 38 ? half(detail) : half(0.01f);
	measure();
	for (uint cell = 0; cell < kProbeCells; ++cell)
		CHECK("probes count x first", meter.probes()[0].cells[cell].high == uint(cell < 9));

	meter.restart(3);
	f.frontTransmittance = 1.5f;
	engine.renderAndDifferentiate(model, f, uploadImage(device, target), 1);
	measure();
	CHECK("hidden ones do not count", meter.statistics()[0].views == 0);
}

inline void runDensityTests(ComputeDevice& device)
{
	detailMapsFollowTheTexture();
	measuresFrequencies(device);
	splitsAlongTheLongAxis(device);
	favoursConflictingGradients(device);
	keepsTheOptimizerState(device);
	densifiesStructure(device);
	prunesWhatTheLossIgnores(device);
	decaysOpacity(device);
}
