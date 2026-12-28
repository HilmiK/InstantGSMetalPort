#include "DensityControl.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include "../shared/SplatMath.h"

namespace {

float sigmoidOf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float logitOf(float p)
{
	const float limited = std::clamp(p, 1e-7f, 1.0f - 1e-7f);
	return std::log(limited / (1.0f - limited));
}

struct Fields
{
	explicit Fields(const GaussianModel& m)
		: position(static_cast<float*>(m.position->contents())), opacity(static_cast<float*>(m.opacity->contents())),
		  logScale(static_cast<float*>(m.logScale->contents())), rotation(static_cast<float*>(m.rotation->contents())) {}
	float3 positionOf(size_t i) const { return {position[3 * i], position[3 * i + 1], position[3 * i + 2]}; }
	RotationColumns axesOf(size_t i) const
	{
		return rotationColumns(simd::normalize(float4{rotation[4 * i], rotation[4 * i + 1], rotation[4 * i + 2],
			rotation[4 * i + 3]}));
	}
	float *position, *opacity, *logScale, *rotation;
};

// A new Gaussian. What is not listed here it takes from its parent.
struct Child
{
	uint parent;
	float3 position;
	std::array<float, 3> logScale;
	float opacity;
};

uint64_t spreadBits(uint64_t v)
{
	v &= 0x1FFFFF;
	v = (v | v << 32) & 0x001F00000000FFFFull;
	v = (v | v << 16) & 0x001F0000FF0000FFull;
	v = (v | v << 8) & 0x100F00F00F00F00Full;
	v = (v | v << 4) & 0x10C30C30C30C30C3ull;
	return (v | v << 2) & 0x1249249249249249ull;
}

struct Keyed
{
	uint64_t key;
	uint item;
};

void sortByKey(std::vector<Keyed>& items)
{
	constexpr int kDigitBits = 11, kKeyBits = 63;
	std::vector<Keyed> other(items.size());
	for (int shift = 0; shift < kKeyBits; shift += kDigitBits)
	{
		std::array<size_t, (1 << kDigitBits) + 1> starts{};
		const auto digit = [&](const Keyed& k) { return k.key >> shift & ((1 << kDigitBits) - 1); };
		for (const Keyed& k : items)
			++starts[digit(k) + 1];
		for (size_t d = 1; d < starts.size(); ++d)
			starts[d] += starts[d - 1];
		for (const Keyed& k : items)
			other[starts[digit(k)]++] = k;
		items.swap(other);
	}
}

// Neighbours in space become neighbours in memory (Morton order).
void sortByPosition(std::vector<uint>& items, const auto& positionOf)
{
	float3 low(std::numeric_limits<float>::max()), high = -low;
	for (uint item : items)
	{
		low = simd_min(low, positionOf(item));
		high = simd_max(high, positionOf(item));
	}
	constexpr float kCells = float((1 << 21) - 1);
	const float3 scale = kCells / simd_max(high - low, float3(1e-12f));
	std::vector<Keyed> keyed(items.size());
	parallelFor(items.size(), [&](size_t i) {
		const float3 cell = simd_clamp((positionOf(items[i]) - low) * scale, float3(0.0f), float3(kCells));
		keyed[i] = {spreadBits(uint64_t(cell.x)) | spreadBits(uint64_t(cell.y)) << 1 | spreadBits(uint64_t(cell.z)) << 2,
			items[i]};
	});
	sortByKey(keyed);
	parallelFor(items.size(), [&](size_t i) { items[i] = keyed[i].item; });
}

struct Limits
{
	float minOpacity, maxScale;
	bool allow(float opacity, const float* logScale) const
	{
		return sigmoidOf(opacity) >= minOpacity
			&& (maxScale <= 0.0f || std::exp(std::max({logScale[0], logScale[1], logScale[2]})) <= maxScale);
	}
};

// Keeps what is within the limits, adds the children and sorts everything by place.
Rearrangement rebuildModel(ComputeDevice& device, GaussianModel& m, const std::vector<Child>& children,
	const std::vector<unsigned char>& removed, const std::vector<unsigned char>& changed, const Limits& limits)
{
	const Fields f(m);
	if (m.count + children.size() > std::numeric_limits<uint>::max())
		throw std::runtime_error("the scene asks for more Gaussians than can be counted");
	std::vector<uint> kept;
	for (uint i = 0; i < m.count; ++i)
		if (!removed[i] && limits.allow(f.opacity[i], f.logScale + 3 * i))
			kept.push_back(i);
	for (uint c = 0; c < children.size(); ++c)
		if (limits.allow(children[c].opacity, children[c].logScale.data()))
			kept.push_back(m.count + c);
	if (kept.empty())
		throw std::runtime_error("pruning would remove every Gaussian");
	sortByPosition(kept, [&](uint i) { return i < m.count ? f.positionOf(i) : children[i - m.count].position; });

	Rearrangement r;
	r.source.resize(kept.size());
	r.fresh.resize(kept.size());
	parallelFor(kept.size(), [&](size_t i) {
		const bool child = kept[i] >= m.count;
		r.source[i] = child ? children[kept[i] - m.count].parent : kept[i];
		r.fresh[i] = child || changed[kept[i]];
	});
	const uint oldCount = m.count;
	const auto move = [&](Buffer& field, size_t bytes) { field = rearrange(device, field, bytes, r, FreshItems::Copied); };
	move(m.position, 3 * sizeof(float));
	move(m.opacity, sizeof(float));
	move(m.logScale, 3 * sizeof(float));
	move(m.rotation, 4 * sizeof(float));
	move(m.dc, 3 * sizeof(float));
	move(m.shRest, kShRestValues * sizeof(half));
	m.count = r.count();
	const Fields now(m);
	parallelFor(kept.size(), [&](size_t i) {
		if (kept[i] < oldCount)
			return;
		const Child& child = children[kept[i] - oldCount];
		now.opacity[i] = child.opacity;
		for (int k = 0; k < 3; ++k)
		{
			now.position[3 * i + k] = child.position[k];
			now.logScale[3 * i + k] = child.logScale[k];
		}
	});
	return r;
}

float meanOf(float sum, uint count) { return count ? sum / float(count) : 0.0f; }

// Marks up to a fraction of the Gaussians: those whose opacity matters least to the loss.
void markUnimportant(const TrainedScene& scene, const DensitySettings& s, int iteration,
	const std::vector<unsigned char>& protectedOnes, std::vector<unsigned char>& removed)
{
	const Fields f(scene.model);
	const uint count = scene.model.count;
	std::vector<std::pair<float, uint>> scores;
	for (uint i = 0; i < count; ++i)
	{
		const float opacity = sigmoidOf(f.opacity[i]), meanSquare = scene.optimizer.opacityMeanSquare(i, s.beta2, iteration);
		if (removed[i] || protectedOnes[i] || opacity < s.pruneMinOpacity || !(meanSquare > 0.0f))
			continue;
		scores.push_back({meanSquare / std::max((1.0f - opacity) * (1.0f - opacity), 1e-6f), i});
	}
	const size_t most = std::min({size_t(double(count) * s.optimizerPruneFraction), size_t(count - 1), scores.size()});
	std::nth_element(scores.begin(), scores.begin() + most, scores.end());
	for (size_t i = 0; i < most; ++i)
		removed[scores[i].second] = 1;
}

// The place of a cell of the finer grid in the 3 x 3 x 3 grid of the probes: first half, middle, second half.
uint probeAlong(uint index, uint cells)
{
	return index < cells / 2 ? 0 : index < cells / 2 + cells % 2 ? 1 : 2;
}

// The probes that saw both missing detail and a fair share of the loss.
std::array<bool, kProbeCells> usefulProbes(const ProbeStatistics& p, const DensitySettings& s)
{
	constexpr float kNoLoss = 1e-12f;
	float sum = 0.0f, seen = 0.0f;
	for (uint c = 0; c < kProbeCells; ++c)
		if (p.cells[c].seen)
		{
			sum += p.loss[c] / float(p.cells[c].seen);
			seen += 1.0f;
		}
	const float mean = sum / std::max(seen, 1.0f);
	std::array<bool, kProbeCells> useful{};
	for (uint c = 0; c < kProbeCells; ++c)
	{
		const float views = float(p.cells[c].seen);
		useful[c] = views > 0 && float(p.cells[c].high) / views > s.probeSplitRatio
			&& (mean <= kNoLoss || p.loss[c] / views / mean >= s.probeLossRatio);
	}
	return useful;
}

void appendGrid(std::vector<Child>& children, const Fields& f, uint i, const uint (&cells)[3],
	const std::array<bool, kProbeCells>& useful, const DensitySettings& s)
{
	const float kSqrt12 = std::sqrt(12.0f);
	const RotationColumns axes = f.axesOf(i);
	const float* logScale = f.logScale + 3 * i;
	Child child{.parent = i, .opacity = s.structureOpacityScale == 1.0f ? f.opacity[i]
		: logitOf(sigmoidOf(f.opacity[i]) * s.structureOpacityScale)};
	float3 step;
	for (int k = 0; k < 3; ++k)
	{
		child.logScale[k] = logScale[k] - s.structureScalePower * std::log(float(cells[k]));
		step[k] = kSqrt12 * std::exp(logScale[k]) / float(cells[k]);
	}
	for (uint x = 0; x < cells[0]; ++x)
		for (uint y = 0; y < cells[1]; ++y)
			for (uint z = 0; z < cells[2]; ++z)
			{
				if (!useful[9 * probeAlong(x, cells[0]) + 3 * probeAlong(y, cells[1]) + probeAlong(z, cells[2])])
					continue;
				const float3 local = step * (float3{float(x), float(y), float(z)}
					- 0.5f * float3{float(cells[0] - 1), float(cells[1] - 1), float(cells[2] - 1)});
				child.position = f.positionOf(i) + axes.c0 * local.x + axes.c1 * local.y + axes.c2 * local.z;
				children.push_back(child);
			}
}

}

void splitLongAxis(ComputeDevice& device, TrainedScene& scene, const DensitySettings& s, bool gateByPruneOpacity,
	int iteration)
{
	constexpr float kBase = 0.8f, kConflictWeight = 25.0f, kRatioOffset = 1e-8f;
	const Fields f(scene.model);
	const uint count = scene.model.count;
	const float longShrink = std::log(std::max(1.0f - s.childShrink, 1e-6f));
	const float otherShrink = 0.5f * std::log(std::max(1.0f - s.childShrink * s.childShrink, 1e-6f));
	std::vector<Child> children;
	std::vector<unsigned char> changed(count);
	for (uint i = 0; i < count; ++i)
	{
		const DensityStatistics& d = scene.optimizer.statistics()[i];
		const float gradient = meanOf(d.gradient, d.views), absolute = meanOf(d.absoluteGradient, d.views);
		// Pixels that pull in opposite directions cancel in one sum but not in the other.
		const float agreement = std::clamp((gradient + kRatioOffset) / (absolute + kRatioOffset), 0.0f, 1.0f);
		const float score = absolute * (kBase + kConflictWeight * std::pow(1.0f - agreement, 15.0f));
		const float childOpacity = sigmoidOf(f.opacity[i]) * s.childOpacityScale;
		if (score < s.longAxisThreshold || (gateByPruneOpacity && childOpacity < s.pruneMinOpacity))
			continue;
		float* logScale = f.logScale + 3 * i;
		const size_t axis = std::max_element(logScale, logScale + 3) - logScale;
		const RotationColumns axes = f.axesOf(i);
		const float3 offset = (axis == 0 ? axes.c0 : axis == 1 ? axes.c1 : axes.c2)
			* (std::exp(logScale[axis]) * s.childOffset);
		const float3 centre = f.positionOf(i);
		for (size_t k = 0; k < 3; ++k)
		{
			logScale[k] += k == axis ? longShrink : otherShrink;
			f.position[3 * i + k] = centre[k] + offset[k];
		}
		f.opacity[i] = logitOf(childOpacity);
		children.push_back({i, centre - offset, {logScale[0], logScale[1], logScale[2]}, f.opacity[i]});
		changed[i] = 1;
	}
	const Rearrangement r = rebuildModel(device, scene.model, children, std::vector<unsigned char>(count), changed,
		{s.splitMinOpacity, s.pruneMaxScale});
	scene.optimizer.rearrange(r, iteration);
	scene.optimizer.restartGradientStatistics();
	scene.meter.rearrange(r);
}

void densifyStructure(ComputeDevice& device, TrainedScene& scene, const DensitySettings& s, int iteration)
{
	const Fields f(scene.model);
	const uint count = scene.model.count;
	const std::vector<unsigned char> unchanged(count);
	std::vector<unsigned char> removed(count), protectedOnes(count), clones(count), splits(count);
	parallelFor(count, [&](size_t i) {
		const DensityStatistics& d = scene.optimizer.statistics()[i];
		const FrequencyStatistics& q = scene.meter.statistics()[i];
		const float gradient = meanOf(d.gradient, d.views), absolute = meanOf(d.absoluteGradient, d.views);
		const bool blurry = meanOf(float(q.high), q.views) > s.splitRatio && gradient >= s.splitRatioGradient;
		const float* logScale = f.logScale + 3 * i;
		const bool small = std::exp(std::max({logScale[0], logScale[1], logScale[2]})) <= s.denseExtent;
		const bool important = float(q.views) > s.minViews;
		clones[i] = important && small && (blurry || gradient >= s.cloneGradient);
		splits[i] = important && !small && (blurry || absolute >= s.splitAbsoluteGradient);
		removed[i] = (q.views != 0 && meanOf(float(q.low), q.views) > s.lowDetailRatio) || !d.everVisible;
		protectedOnes[i] = blurry || clones[i] || splits[i];
	});
	markUnimportant(scene, s, iteration, protectedOnes, removed);

	std::vector<Child> children;
	for (uint i = 0; i < count; ++i)
	{
		const float* logScale = f.logScale + 3 * i;
		if (clones[i])
			children.push_back({i, f.positionOf(i), {logScale[0], logScale[1], logScale[2]}, f.opacity[i]});
		if (!splits[i])
			continue;
		const FrequencyStatistics& q = scene.meter.statistics()[i];
		const uint cells[3] = {std::max(q.split[0], 1u), std::max(q.split[1], 1u), std::max(q.split[2], 1u)};
		const size_t before = children.size();
		appendGrid(children, f, i, cells, usefulProbes(scene.meter.probes()[i], s), s);
		if (children.size() > before)
			removed[i] = 1;
	}
	rebuildModel(device, scene.model, children, removed, unchanged, {s.pruneMinOpacity, s.pruneMaxScale});
	const Fields now(scene.model);
	constexpr float kOpacityCeiling = 0.8f;
	parallelFor(scene.model.count, [&](size_t i) {
		now.opacity[i] = std::min(now.opacity[i], logitOf(kOpacityCeiling));
	});
	scene.optimizer.restart(scene.model.count, iteration);
	scene.meter.restart(scene.model.count);
}

void pruneFaint(ComputeDevice& device, TrainedScene& scene, const DensitySettings& s)
{
	const std::vector<unsigned char> none(scene.model.count);
	const Rearrangement r = rebuildModel(device, scene.model, {}, none, none, {s.pruneMinOpacity, s.pruneMaxScale});
	scene.optimizer.rearrange(r, 0);
	scene.meter.rearrange(r);
}

void sortByPlace(ComputeDevice& device, TrainedScene& scene)
{
	const std::vector<unsigned char> none(scene.model.count);
	const Rearrangement r = rebuildModel(device, scene.model, {}, none, none, {0.0f, 0.0f});
	scene.optimizer.rearrange(r, 0);
	scene.meter.rearrange(r);
}

void decayOpacity(TrainedScene& scene, const DensitySettings& s, int iteration)
{
	const Fields f(scene.model);
	parallelFor(scene.model.count, [&](size_t i) {
		f.opacity[i] = logitOf(sigmoidOf(f.opacity[i]) * s.opacityDecay);
	});
	scene.optimizer.forgetMoments(iteration);
}
