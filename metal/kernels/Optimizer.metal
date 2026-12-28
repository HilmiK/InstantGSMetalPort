// One Adam step over the summed gradients of a batch of views.
#include "../shared/AdamMath.h"

GS_CONSTANT float kMomentScale = 16384.0f;
GS_CONSTANT float kPenaltyLimit = 10.0f;
GS_CONSTANT float kEntropyCutoff = 1e-6f;

struct AdamResult
{
	float parameter, inverseRoot;
};

// Streams keep the rounding noise of the values of one Gaussian apart.
GS_CONSTANT uint kPositionStream = 0, kScaleStream = 3, kRotationStream = 6, kOpacityStream = 10, kColorStream = 16,
	kShValueStream = 32;

inline float inverseRoot(constant AdamUniforms& u, float root)
{
	return 1.0f / (root * u.inverseRootCorrection + u.epsilon * kMomentScale);
}

inline AdamResult adamUpdate(constant AdamUniforms& u, float parameter, float gradient, float step,
	device half& mean, device half& root, float noise)
{
	const float g = gradient * kMomentScale;
	const float m = u.beta1 * float(mean) + (1.0f - u.beta1) * g;
	const float old = float(root);
	const float r = sqrt(u.beta2 * old * old + (1.0f - u.beta2) * g * g);
	mean = half(clamp(m, -kMaxHalf, kMaxHalf));
	root = roundToHalf(r, noise);
	const float inverse = inverseRoot(u, r);
	return AdamResult{parameter - step * m * inverse, inverse};
}

inline float penaltyStep(float rate, float gradient, float inverseRoot)
{
	return rate * clamp(gradient * kMomentScale * inverseRoot, -kPenaltyLimit, kPenaltyLimit);
}

// Returns how far each channel moves.
inline float3 colorUpdate(constant AdamUniforms& u, float3 gradient, float step, device half4& moments, float noise)
{
	const float3 g = gradient * kMomentScale;
	const half4 old = moments;
	const float3 m = u.beta1 * float3{float(old.x), float(old.y), float(old.z)} + (1.0f - u.beta1) * g;
	const float r = sqrt(u.beta2 * float(old.w) * float(old.w) + (1.0f - u.beta2) * (1.0f / 3.0f) * dot(g, g));
	const float3 kept = clamp(m, float3(-kMaxHalf), float3(kMaxHalf));
	moments = half4{half(kept.x), half(kept.y), half(kept.z), roundToHalf(r, noise)};
	return step * m * inverseRoot(u, r);
}

kernel void count_visible(constant AdamUniforms& u [[buffer(0)]], device const uint* visibility [[buffer(1)]],
	device atomic_uint* visibleCounts [[buffer(2)]], uint i [[thread_position_in_grid]],
	uint lane [[thread_index_in_simdgroup]])
{
	for (uint v = 0; v < u.viewCount; ++v)
	{
		const uint visible = simd_sum(i < u.gaussianCount ? visibility[v * u.gaussianCount + i] & kInView : 0u);
		if (lane == 0 && visible != 0)
			atomic_fetch_add_explicit(&visibleCounts[v], visible, memory_order_relaxed);
	}
}

kernel void adam_step(constant AdamUniforms& u [[buffer(0)]], device const SplatGradient* gradients [[buffer(1)]],
	device const uint* visibility [[buffer(2)]],
	device const uint* visibleCounts [[buffer(3)]], device float* position [[buffer(4)]],
	device float* opacity [[buffer(5)]], device float* logScale [[buffer(6)]], device float* rotation [[buffer(7)]],
	device float* dc [[buffer(8)]], device half* shRest [[buffer(9)]], device AdamMoments* allMoments [[buffer(10)]],
	device DensityStatistics* statistics [[buffer(11)]], device AverageLag* lags [[buffer(12)]],
	uint i [[thread_position_in_grid]])
{
	if (i >= u.gaussianCount)
		return;
	const float3 centre{position[3 * i], position[3 * i + 1], position[3 * i + 2]};
	SplatGradient sum = SplatGradient{};
	uint views = 0;  // that see the Gaussian
	float3 color[kMaxBatchViews], direction[kMaxBatchViews];
	float inverseCounts = 0.0f, magnitude = 0.0f, length2D = 0.0f, absoluteLength = 0.0f;
	for (uint v = 0; v < u.viewCount; ++v)
	{
		color[v] = direction[v] = float3(0.0f);
		if ((visibility[v * u.gaussianCount + i] & kInView) == 0)
			continue;
		const SplatGradient g = gradients[v * u.gaussianCount + i];
		++views;
		inverseCounts += 1.0f / float(max(visibleCounts[v], 1u));
		for (int k = 0; k < 3; ++k)
		{
			sum.position[k] += g.position[k];
			sum.logScale[k] += g.logScale[k];
			sum.color[k] += g.color[k];
			magnitude = max(magnitude, max(abs(g.color[k]), max(abs(g.position[k]), abs(g.logScale[k]))));
		}
		for (int k = 0; k < 4; ++k)
			sum.rotation[k] += g.rotation[k];
		sum.opacity += g.opacity;
		magnitude = max(magnitude, abs(g.opacity));
		color[v] = float3{g.color[0], g.color[1], g.color[2]};
		const float3 eye{u.cameraPosition[v][0], u.cameraPosition[v][1], u.cameraPosition[v][2]};
		direction[v] = normalize(centre - eye);
		length2D += length(float2{g.centre[0] * u.halfSize[v][0], g.centre[1] * u.halfSize[v][1]});
		absoluteLength += length(float2{g.centreAbs[0] * u.halfSize[v][0], g.centreAbs[1] * u.halfSize[v][1]});
	}

	AverageLag lag = AverageLag{};
	if (u.averageDecay != 0.0f)
	{
		lag = lags[i];
		lag.opacity *= u.averageDecay;
		for (int k = 0; k < 3; ++k)
			lag.logScale[k] *= u.averageDecay;
	}
	if (views != 0)
	{
		if (u.collectStatistics != 0)
		{
			statistics[i].gradient += length2D;
			statistics[i].absoluteGradient += absoluteLength;
			statistics[i].views += views;
			statistics[i].everVisible = 1;
		}
		device AdamMoments& moments = allMoments[i];
		const float raw = opacity[i];
		const float p = 1.0f / (1.0f + exp(-raw));
		float entropy = 0.0f;
		if (p > kEntropyCutoff && p < 1.0f - kEntropyCutoff)
			entropy = u.entropyWeight * inverseCounts * p * (1.0f - p) * -raw;
		const bool changes = magnitude != 0.0f;
		if (changes || entropy != 0.0f)
		{
			const AdamResult next = adamUpdate(u, raw, sum.opacity, u.opacityStep, moments.opacity[0],
				moments.opacity[1], hashNoise(u.step, i, kOpacityStream));
			const float value = next.parameter - penaltyStep(u.opacityRate, entropy, next.inverseRoot);
			opacity[i] = value;
			lag.opacity -= u.averageDecay * (value - raw);
		}
		if (changes)
		{
			for (uint k = 0; k < 3; ++k)
			{
				const float old = logScale[3 * i + k];
				const AdamResult next = adamUpdate(u, old, sum.logScale[k], u.scaleStep, moments.logScale[k],
					moments.logScale[3 + k], hashNoise(u.step, i, kScaleStream + k));
				const float value = next.parameter
					- penaltyStep(u.scaleRate, u.scaleRegularizer * exp(old), next.inverseRoot);
				logScale[3 * i + k] = value;
				lag.logScale[k] -= u.averageDecay * (value - old);
				position[3 * i + k] = adamUpdate(u, position[3 * i + k], sum.position[k], u.positionStep,
					moments.position[k], moments.position[3 + k],
					hashNoise(u.step, i, kPositionStream + k)).parameter;
			}
			for (uint k = 0; k < 4; ++k)
				rotation[4 * i + k] = adamUpdate(u, rotation[4 * i + k], sum.rotation[k], u.rotationStep,
					moments.rotation[k], moments.rotation[4 + k],
					hashNoise(u.step, i, kRotationStream + k)).parameter;

			const float3 base = colorUpdate(u, kShC0 * float3{sum.color[0], sum.color[1], sum.color[2]}, u.dcStep,
				moments.color[0], hashNoise(u.step, i, kColorStream));
			for (uint c = 0; c < 3; ++c)
				dc[3 * i + c] -= base[c];
			for (int k = 0; k < shCoefficientCount(u.shDegree); ++k)
			{
				float3 g(0.0f);
				for (uint v = 0; v < u.viewCount; ++v)
					g += shBasis(k, direction[v]) * color[v];
				const float3 change = colorUpdate(u, g, u.shRestStep, moments.color[1 + k],
					hashNoise(u.step, i, kColorStream + 1 + uint(k)));
				device half* values = shRest + uint(kShRestValues) * i + uint(3 * k);
				for (uint c = 0; c < 3; ++c)
					values[c] = roundToHalf(float(values[c]) - change[c],
						hashNoise(u.step, i, kShValueStream + uint(3 * k) + c));
			}
		}
	}
	if (u.averageDecay != 0.0f)
		lags[i] = lag;
}
