// Checks the hand-written derivatives and the tile coverage against brute force. Needs no GPU.
#include "check.h"
#include "scenes.h"
#include "../shared/SplatMath.h"
#include "../shared/TileSort.h"
#include <algorithm>
#include <functional>
#include <set>
#include <vector>

namespace {

FrameUniforms frame() { return testFrame(64, 48, 1); }

RawGaussian gaussian()
{
	return {{0.15f, -0.1f, 0.2f}, 0.4f, {-1.6f, -2.1f, -1.9f}, {0.9f, 0.2f, -0.3f, 0.25f}};
}

// A smooth scalar of every projected quantity the blend uses.
constexpr float kCentreWeight[2] = {0.7f, -0.4f}, kConicWeight[3] = {30.0f, 20.0f, -25.0f};
double projectedScalar(const RawGaussian& g)
{
	const Projection p = projectGaussian(g, frame());
	return kCentreWeight[0] * p.centre.x + kCentreWeight[1] * p.centre.y + kConicWeight[0] * p.conic.x
		+ kConicWeight[1] * p.conic.y + kConicWeight[2] * p.conic.z;
}

double slope(const std::function<double(float)>& f, float step)
{
	return (f(step) - f(-step)) / (2.0 * step);
}

void projectionGradientMatchesFiniteDifferences()
{
	ProjectedGradient seed;
	seed.centre = float2{kCentreWeight[0], kCentreWeight[1]};
	seed.conic = float3{kConicWeight[0], kConicWeight[1], kConicWeight[2]};
	const RawGaussian g = gaussian();
	const GeometryGradient d = backpropProjection(g, frame(), seed);
	const auto check = [&](const char* name, float analytic, const std::function<void(RawGaussian&, float)>& move) {
		const double numeric = slope([&](float h) { RawGaussian moved = g; move(moved, h); return projectedScalar(moved); }, 2e-3f);
		CHECK_NEAR(name, analytic, numeric, 0.02 * std::abs(numeric) + 2e-2);
	};
	for (int k = 0; k < 3; ++k)
		check("position", d.position[k], [k](RawGaussian& m, float h) { m.position[k] += h; });
	for (int k = 0; k < 3; ++k)
		check("log scale", d.logScale[k], [k](RawGaussian& m, float h) { m.logScale[k] += h; });
	for (int k = 0; k < 4; ++k)
		check("rotation", d.rotation[k], [k](RawGaussian& m, float h) { m.rotation[k] += h; });
}

void harmonicDerivativesMatchFiniteDifferences()
{
	const float d[3] = {0.36f, -0.48f, 0.8f};
	for (int k = 0; k < kShRestCoefficients; ++k)
		for (int axis = 0; axis < 3; ++axis)
		{
			const double numeric = slope([&](float h) {
				float3 m{d[0], d[1], d[2]};
				m[axis] += h;
				return shBasis(k, m);
			}, 1e-2f);
			CHECK_NEAR("harmonic", shBasisGradient(k, float3{d[0], d[1], d[2]})[axis], numeric, 5e-3);
		}
}

// Every pixel that can receive colour must lie in a covered tile when the box is not shrunk.
void coverageHoldsEveryVisiblePixel()
{
	FrameUniforms f = frame();
	f.compactBoxMult = 1.0f;
	for (int angle = 0; angle < 12; ++angle)
		for (float cx : {-6.0f, 3.2f, 31.7f, 66.0f})
		{
			const float a = angle * 0.2618f, major = 0.004f, minor = 0.3f, c = std::cos(a), s = std::sin(a);
			ProjectedSplat splat{};
			splat.centre = float2{cx, 20.3f};
			splat.conicA = -(major * c * c + minor * s * s);
			splat.conicB = -((major - minor) * c * s);
			splat.conicC = -(major * s * s + minor * c * c);
			splat.logOpacity = -0.3f;
			std::set<std::pair<int, int>> covered;
			const TileCover cover = tileCover(splat, f);
			for (int row = cover.firstRow; row < cover.endRow; ++row)
			{
				const int2 columns = coveredColumns(cover, splat, row, f);
				for (int column = columns.x; column < columns.y; ++column)
					CHECK("a tile is listed once", covered.insert({column, row}).second);
			}
			for (int y = 0; y < 48; ++y)
				for (int x = 0; x < 64; ++x)
					if (splatPower(splat, float2{float(x), float(y)}) >= f.minAlphaLog2)
						CHECK("visible pixel is covered", covered.count({x / kTileWidth, y / kTileHeight}) == 1);
		}
}

void sortNetworkOrdersEveryLength()
{
	for (uint n : {0u, 1u, 2u, 3u, 5u, 8u, 9u, 16u, 31u, 100u, 257u, 1000u})
	{
		std::vector<TileEntry> entries(n);
		for (uint i = 0; i < n; ++i)
			entries[i] = TileEntry{(i * 7919u + 13u) % 101u, n - i};  // many equal depths
		const uint bits = sortBits(n);
		const auto pass = [&](uint blockBits, uint spanBits) {
			for (uint group = 0; group < sortGroups(bits); ++group)
				sortGroup(entries.data(), n, group, blockBits, spanBits);
		};
		pass(kSortLaneBits, kSortLaneBits);
		for (uint block = kSortLaneBits + 1; block <= bits; ++block)
			for (uint span = block; span != 0; span = nextSortSpan(span))
				pass(block, span);
		std::set<uint> pairs;
		for (uint i = 0; i < n; ++i)
		{
			pairs.insert(entries[i].pair);
			if (i > 0)
				CHECK("sorted by depth, then by pair", entries[i - 1].depthKey < entries[i].depthKey
					|| (entries[i - 1].depthKey == entries[i].depthKey && entries[i - 1].pair < entries[i].pair));
		}
		CHECK("every entry is kept", pairs.size() == n);
	}
}

}

int main()
{
	projectionGradientMatchesFiniteDifferences();
	harmonicDerivativesMatchFiniteDifferences();
	coverageHoldsEveryVisiblePixel();
	sortNetworkOrdersEveryLength();
	return testResult("splat math");
}
