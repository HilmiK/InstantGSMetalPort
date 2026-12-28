// A slow, direct renderer and loss that the engine is compared with.
#pragma once
#include <algorithm>
#include <vector>
#include "../engine/GradientEngine.h"
#include "../shared/SplatMath.h"

struct ReferenceImage
{
	uint width, height;
	std::vector<double> rgb;
	double at(int x, int y, int c) const { return rgb[(size_t(y) * width + x) * 3 + c]; }
};

inline ReferenceImage referenceRender(const GaussianSet& set, const FrameUniforms& f)
{
	struct Drawn { ProjectedSplat full; Projection p; double color[3]; };
	std::vector<Drawn> drawn;
	for (uint i = 0; i < set.count(); ++i)
	{
		const RawGaussian g{{set.position[3 * i], set.position[3 * i + 1], set.position[3 * i + 2]}, set.opacity[i],
			{set.logScale[3 * i], set.logScale[3 * i + 1], set.logScale[3 * i + 2]},
			{set.rotation[4 * i], set.rotation[4 * i + 1], set.rotation[4 * i + 2], set.rotation[4 * i + 3]}};
		Drawn d{{}, projectGaussian(g, f), {}};
		if (!d.p.visible)
			continue;
		const float3 eye{f.cameraPosition[0], f.cameraPosition[1], f.cameraPosition[2]};
		const float3 direction = simd::normalize(g.position - eye);
		for (int c = 0; c < 3; ++c)
		{
			double value = 0.5 + kShC0 * set.dc[3 * i + c];
			for (int k = 0; k < shCoefficientCount(f.shDegree); ++k)
				value += shBasis(k, direction) * double(set.shRest[kShRestValues * i + 3 * k + c]);
			d.color[c] = std::max(value, 0.0);
		}
		drawn.push_back(d);
	}
	std::stable_sort(drawn.begin(), drawn.end(), [](auto& a, auto& b) { return a.p.depth < b.p.depth; });

	ReferenceImage image{f.width, f.height, std::vector<double>(size_t(f.width) * f.height * 3)};
	for (uint y = 0; y < f.height; ++y)
		for (uint x = 0; x < f.width; ++x)
		{
			double light = 1.0, sum[3] = {};
			for (const Drawn& d : drawn)
			{
				const double dx = d.p.centre.x - x, dy = d.p.centre.y - y;
				const double power = std::log2(std::min(d.p.opacity, kMaxAlpha))
					+ kConicLog2Scale * (d.p.conic.x * dx * dx + 2 * d.p.conic.y * dx * dy + d.p.conic.z * dy * dy);
				if (light <= f.stopTransmittance)
					break;
				if (power < f.minAlphaLog2)
					continue;
				const double weight = light * std::exp2(power);
				for (int c = 0; c < 3; ++c)
					sum[c] += weight * d.color[c];
				light -= weight;
			}
			for (int c = 0; c < 3; ++c)
				image.rgb[(size_t(y) * f.width + x) * 3 + c] = sum[c] + light * f.background[c];
		}
	return image;
}

inline double targetValue(const std::vector<uint>& target, size_t pixel, int c)
{
	return ((target[pixel] >> (8 * c)) & 255u) / 255.0;
}

inline double referenceLoss(const ReferenceImage& image, const std::vector<uint>& target, const FrameUniforms& f)
{
	const double tap[3] = {0.307801329123, 0.384397341753, 0.307801329123};
	const double c1 = 0.01 * 0.01, c2 = 0.03 * 0.03;
	double l1 = 0, l2 = 0, similarity = 0;
	for (int y = 0; y < int(f.height); ++y)
		for (int x = 0; x < int(f.width); ++x)
			for (int c = 0; c < 3; ++c)
			{
				const double difference = image.at(x, y, c) - targetValue(target, size_t(y) * f.width + x, c);
				l1 += std::abs(difference);
				l2 += difference * difference;
				double m1 = 0, m2 = 0, s11 = 0, s22 = 0, s12 = 0;
				for (int v = -1; v <= 1; ++v)
					for (int u = -1; u <= 1; ++u)
					{
						const int px = x + u, py = y + v;
						if (px < 0 || py < 0 || px >= int(f.width) || py >= int(f.height))
							continue;
						const double w = tap[u + 1] * tap[v + 1], a = image.at(px, py, c);
						const double b = targetValue(target, size_t(py) * f.width + px, c);
						m1 += w * a; m2 += w * b; s11 += w * a * a; s22 += w * b * b; s12 += w * a * b;
					}
				similarity += (2 * m1 * m2 + c1) * (2 * (s12 - m1 * m2) + c2)
					/ ((m1 * m1 + m2 * m2 + c1) * (s11 - m1 * m1 + s22 - m2 * m2 + c2));
			}
	const double values = 3.0 * f.width * f.height;
	return (f.lambdaL1 * l1 + f.lambdaL2 * l2 + f.lambdaDssim * (values - similarity)) / values;
}
