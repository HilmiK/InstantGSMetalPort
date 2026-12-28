// A sorting network for any length. Every comparator moves the smaller value to the lower index, so entries
// past the end behave like +infinity: they read as the largest value and are never written.
// A pass runs three stages of the network on groups of eight entries, which saves two of three barriers.
// Lengths of blocks and spans are powers of two, given by their exponents.
#pragma once
#include "SplatTypes.h"

GS_CONSTANT uint kSortLaneBits = 3;
GS_CONSTANT uint kSortLanes = 1u << kSortLaneBits;

// The exponent of the padded length of a list. Even the shortest list takes one group.
inline uint sortBits(uint n)
{
	uint bits = kSortLaneBits;
	while ((1u << bits) < n)
		++bits;
	return bits;
}

inline uint sortGroups(uint bits) { return 1u << (bits - kSortLaneBits); }

// The span of the pass that follows inside a block, or zero after the last. The last pass has to end with
// neighbours, so it may repeat stages, which changes nothing.
inline uint nextSortSpan(uint spanBits)
{
	return spanBits <= kSortLaneBits ? 0u : max(spanBits - kSortLaneBits, kSortLaneBits);
}

inline void orderEntries(GS_THREAD TileEntry& low, GS_THREAD TileEntry& high)
{
	const TileEntry a = low, b = high;
	const bool swap = b.depthKey < a.depthKey || (b.depthKey == a.depthKey && b.pair < a.pair);
	low.depthKey = swap ? b.depthKey : a.depthKey;
	low.pair = swap ? b.pair : a.pair;
	high.depthKey = swap ? a.depthKey : b.depthKey;
	high.pair = swap ? a.pair : b.pair;
}

// One pass over one group. The first pass of a block has the span of the block and joins its two sorted halves by
// comparing them mirrored. A block of eight is sorted from scratch.
template <typename Entries>
inline void sortGroup(Entries entries, uint n, uint group, uint blockBits, uint spanBits)
{
	const uint gapBits = spanBits - kSortLaneBits, gap = 1u << gapBits;
	const uint start = (group >> gapBits) << spanBits, offset = group & (gap - 1);
	if (start + offset >= n)
		return;
	const bool mirrored = spanBits == blockBits;
	uint at[kSortLanes];
	TileEntry v[kSortLanes];
	for (uint lane = 0; lane < kSortLanes; ++lane)
	{
		at[lane] = start + (lane << gapBits) + (mirrored && lane >= kSortLanes / 2 ? gap - 1 - offset : offset);
		v[lane] = TileEntry{0xFFFFFFFFu, 0xFFFFFFFFu};
		if (at[lane] < n)
			v[lane] = entries[at[lane]];
	}
	if (blockBits == kSortLaneBits)
	{
		for (uint k = 0; k < kSortLanes; k += 2)
			orderEntries(v[k], v[k + 1]);
		for (uint k = 0; k < kSortLanes; k += 4)
		{
			orderEntries(v[k], v[k + 3]);
			orderEntries(v[k + 1], v[k + 2]);
			orderEntries(v[k], v[k + 1]);
			orderEntries(v[k + 2], v[k + 3]);
		}
	}
	if (mirrored)
		for (uint k = 0; k < kSortLanes / 2; ++k)
			orderEntries(v[k], v[kSortLanes - 1 - k]);
	else
		for (uint k = 0; k < kSortLanes / 2; ++k)
			orderEntries(v[k], v[k + kSortLanes / 2]);
	for (uint k = 0; k < kSortLanes; k += 4)
	{
		orderEntries(v[k], v[k + 2]);
		orderEntries(v[k + 1], v[k + 3]);
		orderEntries(v[k], v[k + 1]);
		orderEntries(v[k + 2], v[k + 3]);
	}
	for (uint lane = 0; lane < kSortLanes; ++lane)
		if (at[lane] < n)
			entries[at[lane]] = v[lane];
}
