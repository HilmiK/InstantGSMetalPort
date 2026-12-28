// The optimizer's behaviour on any compute device, compared with Adam in double precision.
#pragma once
#include "../engine/AdamOptimizer.h"
#include "check.h"
#include "pipeline_tests.h"

struct OptimizerScene
{
	static constexpr uint kCount = 70, kViews = 3;
	static constexpr uint kUnseen = 5, kSeenWithoutGradient = 9;
	explicit OptimizerScene(ComputeDevice& device)
		: set(randomGaussians(kCount, -2.0f, 21)), model(uploadGaussians(device, set)), optimizer(device, kCount),
		  gradients{device.makeBuffer(kViews * kCount * sizeof(SplatGradient)),
			  device.makeBuffer(kViews * kCount * sizeof(uint))}
	{
		std::mt19937 generator(4);
		const auto uniform = [&] { return (float(generator() >> 8) / 16777216.0f - 0.5f) * 2e-4f; };
		for (uint v = 0; v < kViews; ++v)
			for (uint i = 0; i < kCount; ++i)
			{
				SplatGradient& g = at(v, i);
				g = SplatGradient{};
				seen(v, i) = 0;
				if (i == kUnseen || (i % 7 == 3 && v == 1))
				{
					g.opacity = g.position[1] = g.logScale[2] = g.color[0] = 1e-3f;  // left by an earlier view
					continue;
				}
				seen(v, i) = kInView;
				if (i == kSeenWithoutGradient)
					continue;
				for (int k = 0; k < 3; ++k)
				{
					g.position[k] = uniform();
					g.logScale[k] = uniform();
					g.color[k] = uniform();
				}
				for (float& r : g.rotation)
					r = uniform();
				g.opacity = uniform();
				for (int k = 0; k < 2; ++k)
				{
					g.centre[k] = uniform();
					g.centreAbs[k] = 2.0f * std::abs(uniform());
				}
			}
		step.viewCount = kViews;
		step.shDegree = 2;
		for (uint v = 0; v < kViews; ++v)
		{
			step.views[v].cameraPosition[0] = float(v) - 1.0f;
			step.views[v].cameraPosition[2] = -4.0f;
			step.views[v].halfSize[0] = 40.0f;
			step.views[v].halfSize[1] = 30.0f + float(v);
		}
		step.beta1 = 0.6f;
		step.beta2 = 0.9985f;
		step.epsilon = 1e-8f;
		step.rates = {.position = 1e-3f, .dc = 2.5e-3f, .shRest = 6.5e-4f, .opacity = 0.05f, .scale = 0.04f,
			.rotation = 4e-3f};
	}
	SplatGradient& at(uint view, uint i)
	{
		return static_cast<SplatGradient*>(gradients.records->contents())[view * kCount + i];
	}
	// What the optimizer may use of a view: nothing when the Gaussian is out of it.
	SplatGradient counted(uint view, uint i) { return seen(view, i) ? at(view, i) : SplatGradient{}; }
	uint& seen(uint view, uint i) { return static_cast<uint*>(gradients.visibility->contents())[view * kCount + i]; }
	GaussianSet set;
	GaussianModel model;
	AdamOptimizer optimizer;
	ViewGradients gradients;
	AdamStep step{};
};

// One parameter under Adam with a shared or a private second moment.
struct ReferenceAdam
{
	double m = 0, v = 0;
	double update(double g, double meanSquare, const AdamStep& s, int t, double rate)
	{
		m = s.beta1 * m + (1 - s.beta1) * g;
		v = s.beta2 * v + (1 - s.beta2) * meanSquare;
		return rate / (1 - std::pow(double(s.beta1), t)) * m * inverseRoot(s, t);
	}
	double inverseRoot(const AdamStep& s, int t) const
	{
		return 1.0 / (std::sqrt(v / (1 - std::pow(double(s.beta2), t))) + s.epsilon);
	}
};

inline void updatesLikeAdam(ComputeDevice& device)
{
	OptimizerScene scene(device);
	constexpr int kSteps = 12;
	for (int t = 0; t < kSteps; ++t)
		scene.optimizer.step(scene.model, scene.gradients, scene.step);
	const GaussianSet after = downloadGaussians(scene.model);
	const auto compare = [&](const char* name, double before, double g, double meanSquare, double rate, double actual) {
		ReferenceAdam adam;
		double x = before;
		for (int t = 1; t <= kSteps; ++t)
			x -= adam.update(g, meanSquare, scene.step, t, rate);
		CHECK_NEAR(name, actual, x, 0.02 * std::abs(x - before) + 2e-3 * rate);
	};
	double standardErrors = 0;
	int rounded = 0;
	for (uint i = 0; i < scene.kCount; ++i)
	{
		const auto sum = [&](auto part) {
			double total = 0;
			for (uint v = 0; v < scene.kViews; ++v)
			{
				const SplatGradient gradient = scene.counted(v, i);
				total += part(gradient, v);
			}
			return total;
		};
		const auto single = [&](const char* name, const std::vector<float>& before, const std::vector<float>& now,
			size_t index, double rate, auto part) {
			const double g = sum(part);
			compare(name, before[index], g, g * g, rate, now[index]);
		};
		const AdamRates& rate = scene.step.rates;
		for (int k = 0; k < 3; ++k)
		{
			single("scale", scene.set.logScale, after.logScale, 3 * i + k, rate.scale, [k](auto& g, uint) { return g.logScale[k]; });
			single("position", scene.set.position, after.position, 3 * i + k, rate.position, [k](auto& g, uint) { return g.position[k]; });
		}
		for (int k = 0; k < 4; ++k)
			single("rotation", scene.set.rotation, after.rotation, 4 * i + k, rate.rotation, [k](auto& g, uint) { return g.rotation[k]; });
		single("opacity", scene.set.opacity, after.opacity, i, rate.opacity, [](auto& g, uint) { return g.opacity; });

		// Colour gradients depend on the viewing direction, which turns as the position moves at an even pace.
		const auto positionAt = [&](int t) {
			float3 p;
			for (int k = 0; k < 3; ++k)
			{
				const float before = scene.set.position[3 * i + k];
				p[k] = before + (after.position[3 * i + k] - before) * float(t - 1) / kSteps;
			}
			return p;
		};
		for (int coefficient = -1; coefficient < kShRestCoefficients; ++coefficient)
		{
			const size_t index = kShRestValues * i + 3 * coefficient;
			double x[3], before[3];
			ReferenceAdam adam[3];
			for (int c = 0; c < 3; ++c)
				x[c] = before[c] = coefficient < 0 ? scene.set.dc[3 * i + c] : float(scene.set.shRest[index + c]);
			const bool active = coefficient < shCoefficientCount(scene.step.shDegree);
			for (int t = 1; t <= kSteps && active; ++t)
			{
				double g[3], square = 0;
				for (int c = 0; c < 3; ++c)
				{
					g[c] = sum([&](auto& s, uint v) {
						const float* eye = scene.step.views[v].cameraPosition;
						const float3 direction = simd::normalize(positionAt(t) - float3{eye[0], eye[1], eye[2]});
						return double(s.color[c]) * (coefficient < 0 ? kShC0 : shBasis(coefficient, direction));
					});
					square += g[c] * g[c] / 3;
				}
				for (int c = 0; c < 3; ++c)
					x[c] -= adam[c].update(g[c], square, scene.step, t, coefficient < 0 ? rate.dc : rate.shRest);
			}
			for (int c = 0; c < 3; ++c)
			{
				const double now = coefficient < 0 ? after.dc[3 * i + c] : float(after.shRest[index + c]);
				// Each step rounds a stored coefficient at random, by at most half a unit of standard deviation.
				const double unit = std::exp2(std::floor(std::log2(std::abs(x[c]) + 1e-9)) - 10);
				const double deviation = 0.5 * unit * std::sqrt(double(kSteps));
				const double rounding = !active ? 0.0 : coefficient < 0 ? 1e-5 : 5 * deviation;
				if (active && coefficient >= 0)
				{
					standardErrors += (now - x[c]) / deviation;
					++rounded;
				}
				CHECK_NEAR(coefficient < 0 ? "base colour" : active ? "SH colour" : "inactive SH stays", now, x[c],
					0.01 * std::abs(x[c] - before[c]) + rounding);
			}
		}
	}
	CHECK_NEAR("rounding has no bias", standardErrors / rounded, 0.0, 4 / std::sqrt(double(rounded)));
}

inline void leavesUnseenGaussiansAlone(ComputeDevice& device)
{
	OptimizerScene scene(device);
	scene.step.scaleRegularizer = 1.0f;
	scene.step.entropyWeight = 0.03f;
	scene.optimizer.step(scene.model, scene.gradients, scene.step);
	const GaussianSet after = downloadGaussians(scene.model);
	for (uint i : {scene.kUnseen, scene.kSeenWithoutGradient})
		for (int k = 0; k < 3; ++k)
		{
			CHECK_NEAR("position stays", after.position[3 * i + k], scene.set.position[3 * i + k], 0.0);
			CHECK_NEAR("scale stays", after.logScale[3 * i + k], scene.set.logScale[3 * i + k], 0.0);
		}
	CHECK_NEAR("unseen opacity stays", after.opacity[scene.kUnseen], scene.set.opacity[scene.kUnseen], 0.0);
	CHECK("entropy still moves a visible opacity",
		after.opacity[scene.kSeenWithoutGradient] != scene.set.opacity[scene.kSeenWithoutGradient]);
}

inline void appliesTheRegularizers(ComputeDevice& device)
{
	OptimizerScene plain(device), regularized(device);
	regularized.step.scaleRegularizer = 1e-4f;
	regularized.step.entropyWeight = 0.03f;
	plain.optimizer.step(plain.model, plain.gradients, plain.step);
	regularized.optimizer.step(regularized.model, regularized.gradients, regularized.step);
	const GaussianSet a = downloadGaussians(plain.model), b = downloadGaussians(regularized.model);
	double visible[AdamStep::kMaxViews] = {};
	for (uint v = 0; v < plain.kViews; ++v)
		for (uint i = 0; i < plain.kCount; ++i)
			visible[v] += plain.seen(v, i);
	for (uint i = 0; i < plain.kCount; ++i)
	{
		if (i == plain.kUnseen || i == plain.kSeenWithoutGradient)
			continue;
		double inverseCounts = 0, opacityGradient = 0;
		for (uint v = 0; v < plain.kViews; ++v)
		{
			inverseCounts += plain.seen(v, i) ? 1.0 / visible[v] : 0.0;
			opacityGradient += plain.counted(v, i).opacity;
		}
		const auto penalty = [&](double gradient, double lossGradient, double rate) {
			const double root = std::sqrt((1 - plain.step.beta2) * lossGradient * lossGradient);
			const double correction = std::sqrt(1 - double(plain.step.beta2));
			return rate * std::clamp(gradient / (root / correction + plain.step.epsilon), -10.0, 10.0);
		};
		const double raw = plain.set.opacity[i], p = 1 / (1 + std::exp(-raw));
		const double entropy = penalty(0.03 * inverseCounts * p * (1 - p) * -raw, opacityGradient, plain.step.rates.opacity);
		CHECK_NEAR("entropy step", b.opacity[i] - a.opacity[i], -entropy, 0.01 * std::abs(entropy) + 1e-5);
		for (int k = 0; k < 3; ++k)
		{
			double g = 0;
			for (uint v = 0; v < plain.kViews; ++v)
				g += plain.counted(v, i).logScale[k];
			const double shrink = penalty(1e-4 * std::exp(plain.set.logScale[3 * i + k]), g, plain.step.rates.scale);
			CHECK_NEAR("scale step", b.logScale[3 * i + k] - a.logScale[3 * i + k], -shrink, 0.01 * shrink + 1e-5);
		}
	}
}

inline void collectsDensityStatistics(ComputeDevice& device)
{
	OptimizerScene scene(device);
	scene.optimizer.step(scene.model, scene.gradients, scene.step);
	CHECK("nothing is collected unless asked", scene.optimizer.statistics()[0].views == 0);
	scene.step.collectStatistics = true;
	scene.optimizer.step(scene.model, scene.gradients, scene.step);
	scene.optimizer.step(scene.model, scene.gradients, scene.step);
	for (uint i = 0; i < scene.kCount; ++i)
	{
		double gradient = 0, absolute = 0;
		uint views = 0;
		for (uint v = 0; v < scene.kViews; ++v)
		{
			const SplatGradient g = scene.counted(v, i);
			gradient += std::hypot(g.centre[0] * 40.0, g.centre[1] * (30.0 + v));
			absolute += std::hypot(g.centreAbs[0] * 40.0, g.centreAbs[1] * (30.0 + v));
			views += scene.seen(v, i);
		}
		const DensityStatistics& s = scene.optimizer.statistics()[i];
		CHECK("views", s.views == 2 * views);
		CHECK("seen", s.everVisible == uint(i != scene.kUnseen));
		CHECK_NEAR("gradient sum", s.gradient, 2 * gradient, 1e-5 * gradient);
		CHECK_NEAR("absolute gradient sum", s.absoluteGradient, 2 * absolute, 1e-5 * absolute);
	}
}

inline void averagesTheLastSteps(ComputeDevice& device)
{
	OptimizerScene scene(device);
	scene.optimizer.step(scene.model, scene.gradients, scene.step);
	GaussianSet now = downloadGaussians(scene.model);
	std::vector<double> opacity(now.opacity.begin(), now.opacity.end()), scale(now.logScale.begin(), now.logScale.end());
	scene.optimizer.startAveraging(0.9f);
	for (int t = 0; t < 6; ++t)
	{
		scene.optimizer.step(scene.model, scene.gradients, scene.step);
		now = downloadGaussians(scene.model);
		for (size_t i = 0; i < opacity.size(); ++i)
			opacity[i] = 0.9 * opacity[i] + 0.1 * now.opacity[i];
		for (size_t i = 0; i < scale.size(); ++i)
			scale[i] = 0.9 * scale[i] + 0.1 * now.logScale[i];
	}
	scene.optimizer.finishAveraging(scene.model);
	const GaussianSet averaged = downloadGaussians(scene.model);
	for (size_t i = 0; i < opacity.size(); ++i)
		CHECK_NEAR("mean opacity", averaged.opacity[i], opacity[i], 1e-5);
	for (size_t i = 0; i < scale.size(); ++i)
		CHECK_NEAR("mean scale", averaged.logScale[i], scale[i], 1e-5);
	CHECK_NEAR("other fields keep the last step", averaged.position[0], now.position[0], 0.0);
}

inline void keepsLearningFromTinyChanges(ComputeDevice& device)
{
	// Near its steady state the root changes by less than half a unit a step. Plain rounding would freeze it.
	OptimizerScene scene(device);
	scene.step.beta2 = 0.99f;
	constexpr int kSettle = 500;
	constexpr double kSmaller = 0.97;
	for (int t = 0; t < kSettle; ++t)
		scene.optimizer.step(scene.model, scene.gradients, scene.step);
	for (uint v = 0; v < scene.kViews; ++v)
		for (uint i = 0; i < scene.kCount; ++i)
			for (float& s : scene.at(v, i).logScale)
				s *= float(kSmaller);
	const GaussianSet before = downloadGaussians(scene.model);
	constexpr int kMore = 200;
	for (int t = 0; t < kMore; ++t)
		scene.optimizer.step(scene.model, scene.gradients, scene.step);
	const GaussianSet after = downloadGaussians(scene.model);
	double ratio = 0;
	int counted = 0;
	for (uint i = 0; i < scene.kCount; ++i)
		if (i != scene.kUnseen && i != scene.kSeenWithoutGradient)
			for (int k = 0; k < 3; ++k, ++counted)
			{
				double v = 0, m = 0, moved = 0;
				for (int t = 1; t <= kSettle + kMore; ++t)
				{
					const double g = t <= kSettle ? 1.0 : kSmaller;
					m = 0.6 * m + 0.4 * g;
					v = scene.step.beta2 * v + (1 - scene.step.beta2) * g * g;
					if (t > kSettle)
						moved += scene.step.rates.scale * m / (1 - std::pow(0.6, t))
							/ std::sqrt(v / (1 - std::pow(double(scene.step.beta2), t)));
				}
				ratio += std::abs(after.logScale[3 * i + k] - before.logScale[3 * i + k]) / moved;
			}
	CHECK_NEAR("mean movement against exact Adam", ratio / counted, 1.0, 2e-3);
}

inline void runOptimizerTests(ComputeDevice& device)
{
	updatesLikeAdam(device);
	leavesUnseenGaussiansAlone(device);
	appliesTheRegularizers(device);
	collectsDensityStatistics(device);
	averagesTheLastSteps(device);
	keepsLearningFromTinyChanges(device);
}
