#include "InitialGaussians.h"
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>
#include "Parallel.h"
#include "../shared/SplatMath.h"

namespace {

constexpr uint kNeighbours = 3, kLeafPoints = 8;

// A balanced k-d tree in one array: the middle of each range splits it along its widest axis.
class PointTree
{
public:
	PointTree(const float* points, uint count) : points_(points), order_(count), axis_(count)
	{
		std::iota(order_.begin(), order_.end(), 0u);
		build(0, count);
	}

	float meanSquaredDistance(uint point) const
	{
		std::array<float, kNeighbours> nearest;
		nearest.fill(std::numeric_limits<float>::max());
		search(0, uint(order_.size()), point, nearest);
		float sum = 0;
		uint found = 0;
		for (float d : nearest)
			if (d < std::numeric_limits<float>::max())
			{
				sum += d;
				++found;
			}
		return found ? sum / float(found) : 0.0f;
	}

private:
	float at(uint point, uint axis) const { return points_[3 * size_t(point) + axis]; }

	void build(uint begin, uint end)
	{
		if (end - begin <= kLeafPoints)
			return;
		uint widest = 0;
		float width = -1;
		for (uint axis = 0; axis < 3; ++axis)
		{
			const auto [low, high] = std::minmax_element(order_.begin() + begin, order_.begin() + end,
				[&](uint a, uint b) { return at(a, axis) < at(b, axis); });
			if (at(*high, axis) - at(*low, axis) > width)
			{
				width = at(*high, axis) - at(*low, axis);
				widest = axis;
			}
		}
		const uint middle = begin + (end - begin) / 2;
		std::nth_element(order_.begin() + begin, order_.begin() + middle, order_.begin() + end,
			[&](uint a, uint b) { return at(a, widest) < at(b, widest); });
		axis_[middle] = (unsigned char)widest;
		build(begin, middle);
		build(middle + 1, end);
	}

	void consider(uint candidate, uint point, std::array<float, kNeighbours>& nearest) const
	{
		if (candidate == point)
			return;
		float d = 0;
		for (uint axis = 0; axis < 3; ++axis)
			d += (at(candidate, axis) - at(point, axis)) * (at(candidate, axis) - at(point, axis));
		for (float& kept : nearest)
			if (d < kept)
				std::swap(d, kept);
	}

	void search(uint begin, uint end, uint point, std::array<float, kNeighbours>& nearest) const
	{
		if (end - begin <= kLeafPoints)
		{
			for (uint i = begin; i < end; ++i)
				consider(order_[i], point, nearest);
			return;
		}
		const uint middle = begin + (end - begin) / 2, axis = axis_[middle];
		const float offset = at(point, axis) - at(order_[middle], axis);
		const bool below = offset < 0;
		consider(order_[middle], point, nearest);
		search(below ? begin : middle + 1, below ? middle : end, point, nearest);
		if (offset * offset < nearest.back())
			search(below ? middle + 1 : begin, below ? end : middle, point, nearest);
	}

	const float* points_;
	std::vector<uint> order_;
	std::vector<unsigned char> axis_;
};

float logit(float p) { return std::log(p / (1.0f - p)); }

void append(GaussianSet& set, const float (&position)[3], const float (&dc)[3], float logScale, float opacity)
{
	set.position.insert(set.position.end(), position, position + 3);
	set.dc.insert(set.dc.end(), dc, dc + 3);
	set.logScale.insert(set.logScale.end(), 3, logScale);
	set.rotation.insert(set.rotation.end(), {1.0f, 0.0f, 0.0f, 0.0f});
	set.opacity.push_back(logit(opacity));
}

void appendBoxFaces(GaussianSet& set, const float* points, uint count)
{
	constexpr uint kGrid = 16;
	constexpr float kOpacity = 0.05f;
	float low[3], high[3], mean = 0;
	for (uint axis = 0; axis < 3; ++axis)
	{
		low[axis] = high[axis] = points[axis];
		for (size_t i = 1; i < count; ++i)
		{
			low[axis] = std::min(low[axis], points[3 * i + axis]);
			high[axis] = std::max(high[axis], points[3 * i + axis]);
		}
		mean += (high[axis] - low[axis]) / 3.0f;
	}
	const float scale = std::log(std::max(mean / float(kGrid), 1e-12f));
	for (uint axis = 0; axis < 3; ++axis)
		for (const float side : {low[axis], high[axis]})
			for (uint cell = 0; cell < kGrid * kGrid; ++cell)
			{
				const uint a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
				float p[3];
				p[axis] = side;
				p[a] = low[a] + (high[a] - low[a]) * float(cell / kGrid) / float(kGrid - 1);
				p[b] = low[b] + (high[b] - low[b]) * float(cell % kGrid) / float(kGrid - 1);
				append(set, p, {0.0f, 0.0f, 0.0f}, scale, kOpacity);
			}
}

}

std::vector<float> meanSquaredNeighbourDistance(const float* points, uint count)
{
	const PointTree tree(points, count);
	std::vector<float> result(count);
	parallelFor(count, [&](size_t i) { result[i] = tree.meanSquaredDistance(uint(i)); }, 1024);
	return result;
}

GaussianSet initialGaussians(const float* points, const float* colors, uint count, float opacity, bool boxFaces)
{
	if (count == 0)
		throw std::invalid_argument("training needs at least one point");
	constexpr float kSmallestSquare = 1e-7f;
	const std::vector<float> squares = meanSquaredNeighbourDistance(points, count);
	GaussianSet set;
	for (size_t i = 0; i < count; ++i)
	{
		const float* c = colors + 3 * i;
		append(set, {points[3 * i], points[3 * i + 1], points[3 * i + 2]},
			{(c[0] - 0.5f) / kShC0, (c[1] - 0.5f) / kShC0, (c[2] - 0.5f) / kShC0},
			0.5f * std::log(std::max(squares[i], kSmallestSquare)), opacity);
	}
	if (boxFaces)
		appendBoxFaces(set, points, count);
	set.shRest.assign(size_t(set.count()) * kShRestValues, half(0));
	return set;
}
