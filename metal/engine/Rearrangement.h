// Moves per-Gaussian data after Gaussians were added, removed or sorted.
#pragma once
#include <cstring>
#include "ComputeDevice.h"
#include "Parallel.h"

struct Rearrangement
{
	std::vector<uint> source;           // the old place of each new Gaussian
	std::vector<unsigned char> fresh;   // whether it forgets what training has learned about its source
	uint count() const { return uint(source.size()); }
};

enum class FreshItems { Copied, Zeroed };

inline Buffer rearrange(ComputeDevice& device, const Buffer& old, size_t itemBytes, const Rearrangement& r,
	FreshItems freshItems)
{
	Buffer result = device.makeBuffer(r.count() * itemBytes);
	const char* from = static_cast<const char*>(old->contents());
	char* to = static_cast<char*>(result->contents());
	parallelFor(r.count(), [&](size_t i) {
		if (freshItems == FreshItems::Zeroed && r.fresh[i])
			std::memset(to + i * itemBytes, 0, itemBytes);
		else
			std::memcpy(to + i * itemBytes, from + r.source[i] * itemBytes, itemBytes);
	});
	return result;
}

inline Buffer makeZeroedBuffer(ComputeDevice& device, size_t bytes)
{
	Buffer buffer = device.makeBuffer(bytes);
	std::memset(buffer->contents(), 0, bytes);
	return buffer;
}
