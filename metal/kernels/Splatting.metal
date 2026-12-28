// One training view: project, bin into tiles, sort, blend, compare with the target, and differentiate.
#include "../shared/SplatMath.h"
#include "../shared/TileSort.h"

inline RawGaussian loadGaussian(device const float* position, device const float* opacity,
	device const float* logScale, device const float* rotation, uint i)
{
	return RawGaussian{float3{position[3 * i], position[3 * i + 1], position[3 * i + 2]}, opacity[i],
		float3{logScale[3 * i], logScale[3 * i + 1], logScale[3 * i + 2]},
		float4{rotation[4 * i], rotation[4 * i + 1], rotation[4 * i + 2], rotation[4 * i + 3]}};
}

inline float3 shCoefficient(device const half* shRest, uint i, int k)
{
	device const half* c = shRest + uint(kShRestValues) * i + uint(3 * k);
	return float3{float(c[0]), float(c[1]), float(c[2])};
}

kernel void clear_words(constant ScanUniforms& u [[buffer(0)]], device uint* words [[buffer(1)]],
	uint i [[thread_position_in_grid]])
{
	if (i < u.count)
		words[i] = 0;
}

kernel void project_splats(constant FrameUniforms& frame [[buffer(0)]], device const float* position [[buffer(1)]],
	device const float* opacity [[buffer(2)]], device const float* logScale [[buffer(3)]],
	device const float* rotation [[buffer(4)]], device const float* dc [[buffer(5)]],
	device const half* shRest [[buffer(6)]], device ProjectedSplat* splats [[buffer(7)]],
	device uint* pairCounts [[buffer(8)]], device atomic_uint* tileCounts [[buffer(9)]],
	uint i [[thread_position_in_grid]])
{
	const FrameUniforms f = frame;
	if (i >= f.gaussianCount)
		return;
	pairCounts[i] = 0;
	splats[i].depth = 0.0f;
	const RawGaussian g = loadGaussian(position, opacity, logScale, rotation, i);
	const Projection p = projectGaussian(g, f);
	if (!p.visible)
		return;
	ProjectedSplat s;
	s.centre = p.centre;
	s.conicA = kConicLog2Scale * p.conic.x;
	s.conicB = kConicLog2Scale * p.conic.y;
	s.conicC = kConicLog2Scale * p.conic.z;
	s.logOpacity = half(log2(min(p.opacity, kMaxAlpha)));
	s.depth = p.depth;

	const TileCover cover = tileCover(s, f);
	uint pairs = 0;
	for (int row = cover.firstRow; row < cover.endRow; ++row)
	{
		const int2 columns = coveredColumns(cover, s, row, f);
		for (int column = columns.x; column < columns.y; ++column, ++pairs)
			atomic_fetch_add_explicit(&tileCounts[uint(row) * f.tilesX + uint(column)], 1u, memory_order_relaxed);
	}
	if (pairs == 0)
		return;

	const float3 eye{f.cameraPosition[0], f.cameraPosition[1], f.cameraPosition[2]};
	const float3 direction = normalize(g.position - eye);
	float3 color = 0.5f + kShC0 * float3{dc[3 * i], dc[3 * i + 1], dc[3 * i + 2]};
	for (int k = 0; k < shCoefficientCount(f.shDegree); ++k)
		color += shBasis(k, direction) * shCoefficient(shRest, i, k);
	color = max(color, float3(0.0f));
	s.red = half(color.x);
	s.green = half(color.y);
	s.blue = half(color.z);
	pairCounts[i] = pairs;
	splats[i] = s;
}

// Exclusive prefix sum in three dispatches. No thread waits for another threadgroup.
kernel void scan_reduce(constant ScanUniforms& u [[buffer(0)]], device const uint* values [[buffer(1)]],
	device uint* blockSums [[buffer(2)]], threadgroup uint* simdTotals GS_LOCAL(0),
	uint block [[threadgroup_position_in_grid]], uint thread_ [[thread_position_in_threadgroup]],
	uint group [[simdgroup_index_in_threadgroup]])
{
	uint sum = 0;
	const uint first = block * kScanBlock + thread_ * kScanItemsPerThread;
	for (uint i = first; i < min(first + kScanItemsPerThread, u.count); ++i)
		sum += values[i];
	simdTotals[group] = simd_sum(sum);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (thread_ != 0)
		return;
	uint total = 0;
	for (uint g = 0; g < kScanThreads / kSimdWidth; ++g)
		total += simdTotals[g];
	blockSums[block] = total;
}

kernel void scan_spine(constant ScanUniforms& u [[buffer(0)]], device uint* blockSums [[buffer(1)]],
	device uint* offsets [[buffer(2)]], uint thread_ [[thread_position_in_grid]])
{
	if (thread_ != 0)
		return;
	uint running = 0;
	for (uint b = 0; b < (u.count + kScanBlock - 1) / kScanBlock; ++b)
	{
		const uint sum = blockSums[b];
		blockSums[b] = running;
		running += sum;
	}
	offsets[u.count] = running;
}

kernel void scan_apply(constant ScanUniforms& u [[buffer(0)]], device const uint* values [[buffer(1)]],
	device const uint* blockSums [[buffer(2)]], device uint* offsets [[buffer(3)]],
	threadgroup uint* simdTotals GS_LOCAL(0), uint block [[threadgroup_position_in_grid]],
	uint thread_ [[thread_position_in_threadgroup]], uint group [[simdgroup_index_in_threadgroup]])
{
	const uint first = block * kScanBlock + thread_ * kScanItemsPerThread;
	const uint end = min(first + kScanItemsPerThread, u.count);
	uint sum = 0;
	for (uint i = first; i < end; ++i)
		sum += values[i];
	const uint before = simd_prefix_exclusive_sum(sum);
	simdTotals[group] = simd_sum(sum);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint running = blockSums[block] + before;
	for (uint g = 0; g < group; ++g)
		running += simdTotals[g];
	for (uint i = first; i < end; ++i)
	{
		const uint value = values[i];
		offsets[i] = running;
		running += value;
	}
}

inline PairGradient emptyPairGradient()
{
	return PairGradient{};
}

kernel void emit_pairs(constant FrameUniforms& frame [[buffer(0)]], device const ProjectedSplat* splats [[buffer(1)]],
	device const uint* pairCounts [[buffer(2)]], device const uint* pairOffsets [[buffer(3)]],
	device const uint* tileStarts [[buffer(4)]], device atomic_uint* tileCursors [[buffer(5)]],
	device TileEntry* entries [[buffer(6)]], device uint* pairSplat [[buffer(7)]],
	device PairGradient* pairGradients [[buffer(8)]], uint i [[thread_position_in_grid]])
{
	const FrameUniforms f = frame;
	if (i >= f.gaussianCount || pairCounts[i] == 0)
		return;
	const uint first = pairOffsets[i], end = first + pairCounts[i];
	if (end > f.pairCapacity)
		return;  // the host sees the total, grows the buffers and draws again
	const ProjectedSplat s = splats[i];
	const TileCover cover = tileCover(s, f);
	uint pair = first;
	for (int row = cover.firstRow; row < cover.endRow; ++row)
	{
		const int2 columns = coveredColumns(cover, s, row, f);
		for (int column = columns.x; column < columns.y && pair < end; ++column, ++pair)
		{
			const uint tile = uint(row) * f.tilesX + uint(column);
			const uint slot = tileStarts[tile] + atomic_fetch_add_explicit(&tileCursors[tile], 1u, memory_order_relaxed);
			pairSplat[pair] = i;
			// Counting and emitting are compiled apart and may round an edge differently.
			if (slot < min(tileStarts[tile + 1], f.pairCapacity))
				entries[slot] = TileEntry{as_type<uint>(s.depth), pair};
			else
				pairGradients[pair] = emptyPairGradient();
		}
	}
	for (; pair < end; ++pair)
		pairGradients[pair] = emptyPairGradient();
}

inline uint tileLength(device const uint* tileStarts, device const uint* tileCursors, uint tile)
{
	return min(tileCursors[tile], tileStarts[tile + 1] - tileStarts[tile]);
}

// One pass of the network. Every thread of the tile takes part.
template <typename Entries>
inline void sortPass(Entries entries, uint n, uint bits, uint thread_, uint blockBits, uint spanBits)
{
	for (uint group = thread_; group < sortGroups(bits); group += kTilePixels)
		sortGroup(entries, n, group, blockBits, spanBits);
	threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

// Merges the two sorted halves of every block, from the given span on.
template <typename Entries>
inline void mergeBlocks(Entries entries, uint n, uint bits, uint thread_, uint blockBits, uint spanBits)
{
	for (uint span = spanBits; span != 0; span = nextSortSpan(span))
		sortPass(entries, n, bits, thread_, blockBits, span);
}

inline void loadPart(device const TileEntry* part, uint length, threadgroup TileEntry* local, uint thread_)
{
	for (uint i = thread_; i < length; i += kTilePixels)
		local[i] = part[i];
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void storePart(device TileEntry* part, uint length, threadgroup const TileEntry* local, uint thread_)
{
	for (uint i = thread_; i < length; i += kTilePixels)
		part[i] = local[i];
	threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

// Sorts a list that fits the threadgroup memory.
inline void sortPart(device TileEntry* part, uint length, threadgroup TileEntry* local, uint thread_)
{
	loadPart(part, length, local, thread_);
	const uint bits = sortBits(length);
	sortPass(local, length, bits, thread_, kSortLaneBits, kSortLaneBits);
	for (uint block = kSortLaneBits + 1; block <= bits; ++block)
		mergeBlocks(local, length, bits, thread_, block, block);
	storePart(part, length, local, thread_);
}

// Most tiles are short. With little threadgroup memory each, the GPU works on more of them at once.
kernel void sort_short_tiles(constant FrameUniforms& frame [[buffer(0)]], device const uint* tileStarts [[buffer(1)]],
	device const uint* tileCursors [[buffer(2)]], device TileEntry* entries [[buffer(3)]],
	threadgroup TileEntry* local GS_LOCAL(0), uint tile [[threadgroup_position_in_grid]],
	uint thread_ [[thread_position_in_threadgroup]])
{
	if (tileStarts[frame.tilesX * frame.tilesY] > frame.pairCapacity)
		return;
	const uint n = tileLength(tileStarts, tileCursors, tile);
	if (n > 1 && n <= kShortSortEntries)
		sortPart(entries + tileStarts[tile], n, local, thread_);
}

// Sorts parts that fit the threadgroup memory, then merges them. Only the wide spans work in device memory.
kernel void sort_long_tiles(constant FrameUniforms& frame [[buffer(0)]], device const uint* tileStarts [[buffer(1)]],
	device const uint* tileCursors [[buffer(2)]], device TileEntry* entries [[buffer(3)]],
	threadgroup TileEntry* local GS_LOCAL(0), uint tile [[threadgroup_position_in_grid]],
	uint thread_ [[thread_position_in_threadgroup]])
{
	if (tileStarts[frame.tilesX * frame.tilesY] > frame.pairCapacity)
		return;
	const uint n = tileLength(tileStarts, tileCursors, tile);
	if (n <= kShortSortEntries)
		return;
	device TileEntry* const list = entries + tileStarts[tile];
	for (uint start = 0; start < n; start += kLocalSortEntries)
		sortPart(list + start, min(kLocalSortEntries, n - start), local, thread_);
	const uint bits = sortBits(n), partBits = sortBits(kLocalSortEntries);
	for (uint block = partBits + 1; block <= bits; ++block)
	{
		uint span = block;
		for (; span > partBits; span = nextSortSpan(span))
			sortPass(list, n, bits, thread_, block, span);
		for (uint start = 0; start < n; start += kLocalSortEntries)
		{
			const uint length = min(kLocalSortEntries, n - start);
			loadPart(list + start, length, local, thread_);
			mergeBlocks(local, length, partBits, thread_, block, span);
			storePart(list + start, length, local, thread_);
		}
	}
}

inline uint sliceCount(uint n, uint sliceLength)
{
	return n > sliceLength ? (n + sliceLength - 1) / sliceLength : 0u;
}

// Lists the slices of all long tiles, in one group of threads that each handle a run of tiles. Then blending has one
// group for every tile and one for every slice.
kernel void cut_slices(constant FrameUniforms& frame [[buffer(0)]], device const uint* tileStarts [[buffer(1)]],
	device const uint* tileCursors [[buffer(2)]], device uint* sliceStarts [[buffer(3)]],
	device Slice* slices [[buffer(4)]], device uint* blendGroups [[buffer(5)]], threadgroup uint* simdTotals GS_LOCAL(0),
	uint thread_ [[thread_position_in_threadgroup]], uint group [[simdgroup_index_in_threadgroup]])
{
	const uint tiles = frame.tilesX * frame.tilesY, share = (tiles + kScanThreads - 1) / kScanThreads;
	const uint first = min(thread_ * share, tiles), end = min(first + share, tiles);
	const bool fits = tileStarts[tiles] <= frame.pairCapacity;
	uint own = 0;
	for (uint tile = first; tile < end && fits; ++tile)
		own += sliceCount(tileLength(tileStarts, tileCursors, tile), frame.sliceLength);
	uint slice = simd_prefix_exclusive_sum(own);
	simdTotals[group] = simd_sum(own);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint g = 0; g < group; ++g)
		slice += simdTotals[g];
	for (uint tile = first; tile < end; ++tile)
	{
		sliceStarts[tile] = slice;
		const uint count = fits ? sliceCount(tileLength(tileStarts, tileCursors, tile), frame.sliceLength) : 0u;
		for (uint k = 0; k < count; ++k)
			slices[slice++] = Slice{tile, k * frame.sliceLength};
	}
	if (thread_ != kScanThreads - 1)
		return;
	sliceStarts[tiles] = slice;
	blendGroups[0] = fits ? tiles + slice : 0u;  // the host draws again with larger buffers
	blendGroups[1] = blendGroups[2] = 1;
}

// What one group of threads blends: the whole list of a tile, or a slice for the groups after the last tile.
struct TileWork
{
	uint tile, begin, n;
	uint slicePixels;  // where the pixels of the slice start
	bool isSlice, isCut;  // a tile that is cut leaves everything to its slices
};

inline TileWork tileWork(constant FrameUniforms& frame, device const uint* tileStarts, device const uint* tileCursors,
	device const Slice* slices, uint group)
{
	const uint tiles = frame.tilesX * frame.tilesY;
	TileWork work;
	work.isSlice = group >= tiles;
	work.tile = work.isSlice ? slices[group - tiles].tile : group;
	work.begin = tileStarts[work.tile];
	work.n = tileLength(tileStarts, tileCursors, work.tile);
	work.isCut = !work.isSlice && sliceCount(work.n, frame.sliceLength) != 0;
	work.slicePixels = 0;
	if (work.isSlice)
	{
		const uint first = slices[group - tiles].first;
		work.begin += first;
		work.n = min(work.n - first, frame.sliceLength);
		work.slicePixels = (group - tiles) * kTilePixels;
	}
	return work;
}

inline uint2 tilePixel(constant FrameUniforms& f, uint tile, uint thread_)
{
	return uint2{tile % f.tilesX * uint(kTileWidth) + thread_ % uint(kTileWidth),
		tile / f.tilesX * uint(kTileHeight) + thread_ / uint(kTileWidth)};
}

inline float3 splatColor(ProjectedSplat s) { return float3{float(s.red), float(s.green), float(s.blue)}; }

struct PixelExit
{
	float transmittance;
	uint contributors;  // the pixel blended nothing from this entry on
};

kernel void blend_tiles(constant FrameUniforms& frame [[buffer(0)]], device const uint* tileStarts [[buffer(1)]],
	device const uint* tileCursors [[buffer(2)]], device const TileEntry* entries [[buffer(3)]],
	device const uint* pairSplat [[buffer(4)]], device const ProjectedSplat* splats [[buffer(5)]],
	device half4* color [[buffer(6)]], device PixelExit* exits [[buffer(7)]], device uint* depths [[buffer(8)]],
	device const Slice* slices [[buffer(9)]], device SlicePixel* slicePixels [[buffer(10)]],
	threadgroup ProjectedSplat* chunk GS_LOCAL(0), threadgroup uint* simdValues GS_LOCAL(1),
	uint workGroup [[threadgroup_position_in_grid]], uint thread_ [[thread_position_in_threadgroup]],
	uint group [[simdgroup_index_in_threadgroup]])
{
	const TileWork work = tileWork(frame, tileStarts, tileCursors, slices, workGroup);
	if (work.isCut)
		return;
	const uint begin = work.begin, n = work.n;
	const uint2 at = tilePixel(frame, work.tile, thread_);
	const bool inside = at.x < frame.width && at.y < frame.height;
	const float2 pixel{float(at.x), float(at.y)};
	float light = 1.0f;
	float3 sum(0.0f);
	uint contributors = 0;
	bool done = !inside;
	for (uint start = 0; start < n; start += kSplatChunk)
	{
		if (thread_ < kSplatChunk && start + thread_ < n)
			chunk[thread_] = splats[pairSplat[entries[begin + start + thread_].pair]];
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint length = min(kSplatChunk, n - start);
		for (uint j = 0; j < length && !done; ++j)
		{
			const ProjectedSplat s = chunk[j];
			const float power = splatPower(s, pixel);
			if (power < frame.minAlphaLog2)
				continue;
			const float weight = light * exp2(power);
			sum += weight * splatColor(s);
			light -= weight;
			contributors = start + j + 1;
			done = light <= frame.stopTransmittance;
		}
		simdValues[group] = simd_max(done ? 0u : 1u);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if ((simdValues[0] | simdValues[1] | simdValues[2] | simdValues[3]) == 0)
			break;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (work.isSlice)
		slicePixels[work.slicePixels + thread_] = SlicePixel{packed_float3(sum), light, contributors};
	else if (inside)
	{
		const uint index = at.y * frame.width + at.x;
		sum += light * float3{frame.background[0], frame.background[1], frame.background[2]};
		color[index] = half4{half(sum.x), half(sum.y), half(sum.z), half(0.0f)};
		exits[index] = PixelExit{light, contributors};
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	simdValues[group] = simd_max(contributors);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (thread_ == 0)
		depths[workGroup] = max(max(simdValues[0], simdValues[1]), max(simdValues[2], simdValues[3]));
}

// Joins the slices of a tile, and tells each slice what light is left after it and what colour lies behind it.
kernel void join_slices(constant FrameUniforms& frame [[buffer(0)]], device const uint* tileStarts [[buffer(1)]],
	device const uint* sliceStarts [[buffer(2)]], device SlicePixel* slicePixels [[buffer(3)]],
	device half4* color [[buffer(4)]], device uint* depths [[buffer(5)]], threadgroup uint* simdValues GS_LOCAL(0),
	uint tile [[threadgroup_position_in_grid]], uint thread_ [[thread_position_in_threadgroup]],
	uint group [[simdgroup_index_in_threadgroup]])
{
	const uint tiles = frame.tilesX * frame.tilesY;
	const uint first = sliceStarts[tile], end = sliceStarts[tile + 1];
	if (tileStarts[tiles] > frame.pairCapacity || first == end)
		return;
	const uint2 at = tilePixel(frame, tile, thread_);
	const bool inside = at.x < frame.width && at.y < frame.height;
	float light = 1.0f;
	uint reached = first;  // the pixel ends before this slice
	for (; reached < end && inside && light > frame.stopTransmittance; ++reached)
	{
		device SlicePixel& pixel = slicePixels[reached * kTilePixels + thread_];
		light *= pixel.light;
		pixel.light = light;
	}
	for (uint slice = reached; slice < end; ++slice)
		slicePixels[slice * kTilePixels + thread_].contributors = 0;
	float3 behind{frame.background[0], frame.background[1], frame.background[2]};
	for (uint slice = reached; slice-- > first;)
	{
		device SlicePixel& pixel = slicePixels[slice * kTilePixels + thread_];
		const float before = slice == first ? 1.0f : slicePixels[(slice - 1) * kTilePixels + thread_].light;
		const float3 own = float3(pixel.color);
		pixel.color = packed_float3(behind);
		behind = own + pixel.light / before * behind;
	}
	if (inside)
		color[at.y * frame.width + at.x] = half4{half(behind.x), half(behind.y), half(behind.z), half(0.0f)};
	simdValues[group] = simd_max(reached);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (thread_ != 0)
		return;
	const uint tileReached = max(max(simdValues[0], simdValues[1]), max(simdValues[2], simdValues[3]));
	for (uint slice = tileReached; slice < end; ++slice)
		depths[tiles + slice] = 0;  // hidden, so it needs no gradients
}

GS_CONSTANT float kSsimC1 = 0.0001f;
GS_CONSTANT float kSsimC2 = 0.0009f;

inline float windowTap(int offset) { return offset == 0 ? 0.384397341753f : 0.307801329123f; }

inline float3 rgb(half4 c) { return float3{float(c.x), float(c.y), float(c.z)}; }
inline float3 targetColor(uint word)
{
	return float3{float(word & 255u), float((word >> 8) & 255u), float((word >> 16) & 255u)} * (1.0f / 255.0f);
}

// Derivatives of the similarity at a pixel by its window sums: mean, square and product.
struct SsimTerms
{
	packed_float3 mean, square, product;
};

kernel void ssim_terms(constant FrameUniforms& f [[buffer(0)]], device const half4* color [[buffer(1)]],
	device const uint* target [[buffer(2)]], device SsimTerms* terms [[buffer(3)]], uint i [[thread_position_in_grid]])
{
	if (i >= f.width * f.height)
		return;
	const int x = int(i % f.width), y = int(i / f.width);
	float3 m1(0.0f), m2(0.0f), s11(0.0f), s22(0.0f), s12(0.0f);
	for (int v = max(y - 1, 0); v <= min(y + 1, int(f.height) - 1); ++v)
		for (int u = max(x - 1, 0); u <= min(x + 1, int(f.width) - 1); ++u)
		{
			const float w = windowTap(u - x) * windowTap(v - y);
			const uint at = uint(v) * f.width + uint(u);
			const float3 a = rgb(color[at]), b = targetColor(target[at]);
			m1 += w * a;
			m2 += w * b;
			s11 += w * a * a;
			s22 += w * b * b;
			s12 += w * a * b;
		}
	const float3 c = 2.0f * m1 * m2 + kSsimC1, d = 2.0f * (s12 - m1 * m2) + kSsimC2;
	const float3 a = m1 * m1 + m2 * m2 + kSsimC1, b = s11 - m1 * m1 + s22 - m2 * m2 + kSsimC2;
	const float3 inverse = 1.0f / (a * b);
	const float3 square = -c * d * inverse / b, product = 2.0f * c * inverse;
	terms[i].mean = packed_float3(2.0f * m2 * d * inverse - 2.0f * m1 * c * d * inverse / a - 2.0f * m1 * square
		- m2 * product);
	terms[i].square = packed_float3(square);
	terms[i].product = packed_float3(product);
}

// The loss gradient by each pixel, times the number of colour values so that it fits 16 bits.
kernel void loss_gradient(constant FrameUniforms& f [[buffer(0)]], device const half4* color [[buffer(1)]],
	device const uint* target [[buffer(2)]], device const SsimTerms* terms [[buffer(3)]],
	device half4* gradient [[buffer(4)]], uint i [[thread_position_in_grid]])
{
	if (i >= f.width * f.height)
		return;
	const int x = int(i % f.width), y = int(i / f.width);
	float3 mean(0.0f), square(0.0f), product(0.0f);
	for (int v = max(y - 1, 0); v <= min(y + 1, int(f.height) - 1); ++v)
		for (int u = max(x - 1, 0); u <= min(x + 1, int(f.width) - 1); ++u)
		{
			const float w = windowTap(u - x) * windowTap(v - y);
			const uint at = uint(v) * f.width + uint(u);
			mean += w * float3(terms[at].mean);
			square += w * float3(terms[at].square);
			product += w * float3(terms[at].product);
		}
	const float3 a = rgb(color[i]), b = targetColor(target[i]);
	const float3 g = f.lambdaL1 * sign(a - b) + 2.0f * f.lambdaL2 * (a - b)
		- f.lambdaDssim * (mean + 2.0f * a * square + b * product);
	gradient[i] = half4{half(g.x), half(g.y), half(g.z), half(0.0f)};
}

GS_CONSTANT float kLargestHalf = 65504.0f;

inline float3 unpacked(const thread half* v) { return float3{float(v[0]), float(v[1]), float(v[2])}; }

// No visible pixel is further than this from the centre, along x and along y.
inline float2 momentUnit(ProjectedSplat s, float minAlphaLog2)
{
	return ellipseRadius(s, float(s.logOpacity) - minAlphaLog2 + 1.0f);  // the one keeps it above zero
}

// Twelve sums over a SIMD group, three for each thread whose lowest three bits are zero: threads 0, 8, 16 and 24 get
// a, b, c and d. Every step halves the values that a thread still adds up, which beats twelve calls of simd_sum.
inline float3 sumByHalving(float3 a, float3 b, float3 c, float3 d, uint thread_)
{
	const bool upper = (thread_ & 16u) != 0, odd = (thread_ & 8u) != 0;
	const float3 even = (upper ? c : a) + simd_shuffle_xor(upper ? a : c, ushort(16));
	const float3 other = (upper ? d : b) + simd_shuffle_xor(upper ? b : d, ushort(16));
	float3 sum = (odd ? other : even) + simd_shuffle_xor(odd ? even : other, ushort(8));
	sum += simd_shuffle_xor(sum, ushort(4));
	sum += simd_shuffle_xor(sum, ushort(2));
	sum += simd_shuffle_xor(sum, ushort(1));
	return sum;
}

// Walks each pixel back to front. The light before a splat follows from the light after it.
// One SIMD group covers the tile, each thread four pixels of a column, so a splat is summed only once.
kernel void backprop_tiles(constant FrameUniforms& frame [[buffer(0)]], device const uint* tileStarts [[buffer(1)]],
	device const uint* tileCursors [[buffer(2)]], device const TileEntry* entries [[buffer(3)]],
	device const uint* pairSplat [[buffer(4)]], device const ProjectedSplat* splats [[buffer(5)]],
	device const PixelExit* exits [[buffer(6)]], device const uint* depths [[buffer(7)]],
	device const half4* pixelGradient [[buffer(8)]], device PairGradient* pairGradients [[buffer(9)]],
	device const Slice* slices [[buffer(10)]], device const SlicePixel* slicePixels [[buffer(11)]],
	threadgroup ProjectedSplat* chunk GS_LOCAL(0), threadgroup float2* inverseUnits GS_LOCAL(1),
	uint workGroup [[threadgroup_position_in_grid]], uint thread_ [[thread_position_in_threadgroup]])
{
	const TileWork work = tileWork(frame, tileStarts, tileCursors, slices, workGroup);
	if (work.isCut)
		return;
	const uint begin = work.begin, n = work.n, depth = depths[workGroup];
	for (uint i = depth + thread_; i < n; i += kSimdWidth)
		pairGradients[entries[begin + i].pair] = emptyPairGradient();

	const uint column = thread_ % uint(kTileWidth), firstRow = thread_ / uint(kTileWidth) * kColumnPixels;
	const uint2 at = tilePixel(frame, work.tile, firstRow * uint(kTileWidth) + column);
	const float x = float(at.x);
	const float4 y = float(at.y) + float4{0.0f, 1.0f, 2.0f, 3.0f};
	float4 light(1.0f), red(0.0f), green(0.0f), blue(0.0f);
	float4 behind(0.0f);  // the gradient dotted with the colour that shows behind the current splat
	uint4 contributors(0u);
	for (uint r = 0; r < kColumnPixels; ++r)
	{
		if (at.x >= frame.width || at.y + r >= frame.height)
			continue;
		const uint index = (at.y + r) * frame.width + at.x;
		float3 colorBehind{frame.background[0], frame.background[1], frame.background[2]};
		if (work.isSlice)
		{
			const SlicePixel pixel = slicePixels[work.slicePixels + (firstRow + r) * uint(kTileWidth) + column];
			contributors[r] = pixel.contributors;
			if (pixel.contributors != 0)
			{
				light[r] = pixel.light;
				colorBehind = float3(pixel.color);
			}
		}
		else
		{
			light[r] = exits[index].transmittance;
			contributors[r] = exits[index].contributors;
		}
		const float3 gradient = rgb(pixelGradient[index]);
		red[r] = gradient.x;
		green[r] = gradient.y;
		blue[r] = gradient.z;
		behind[r] = dot(gradient, colorBehind);
	}

	for (uint chunks = (depth + kSplatChunk - 1) / kSplatChunk; chunks > 0; --chunks)
	{
		const uint start = (chunks - 1) * kSplatChunk, length = min(kSplatChunk, depth - start);
		for (uint j = thread_; j < length; j += kSimdWidth)
		{
			const ProjectedSplat s = splats[pairSplat[entries[begin + start + j].pair]];
			chunk[j] = s;
			inverseUnits[j] = 1.0f / momentUnit(s, frame.minAlphaLog2);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint j = length; j-- > 0;)
		{
			const ProjectedSplat s = chunk[j];
			const float dx = s.centre.x - x;
			const float4 dy = s.centre.y - y;
			const float4 power = s.conicA * dx * dx + (2.0f * s.conicB * dx + s.conicC * dy) * dy + float(s.logOpacity);
			const bool4 active = (power >= frame.minAlphaLog2) & (contributors > start + j);
			float3 sum(0.0f);
			if (simd_any(any(active)))
			{
				const float4 alpha = select(float4(0.0f), exp2(power), active);
				light /= 1.0f - alpha;
				const float3 color = splatColor(s);
				const float4 delta = color.x * red + color.y * green + color.z * blue - behind;
				behind += alpha * delta;
				const float4 drawn = alpha * light, w = kLn2 * drawn * delta;
				const float2 inverseUnit = inverseUnits[j];
				const float across = dx * inverseUnit.x;
				const float4 along = dy * inverseUnit.y;
				const float weight = dot(w, float4(1.0f)), byY = dot(w, along);
				const float3 mean{weight, weight * across, byY};
				const float3 moments{weight * across * across, byY * across, dot(w * along, along)};
				const float3 colors{dot(drawn, red), dot(drawn, green), dot(drawn, blue)};
				float3 statistics(0.0f);
				if (frame.collectStatistics != 0)
				{
					statistics.x = dot(select(float4(0.0f), float4(1.0f), active & (light > frame.frontTransmittance)),
						float4(1.0f));
					statistics.y = dot(abs(w * (s.conicA * dx + s.conicB * dy)), float4(2.0f));
					statistics.z = dot(abs(w * (s.conicB * dx + s.conicC * dy)), float4(2.0f));
				}
				sum = sumByHalving(mean, moments, colors, statistics, thread_);
			}
			if (thread_ % 8 != 0)
				continue;
			sum = clamp(sum, float3(-kLargestHalf), float3(kLargestHalf));
			device half* const out = pairGradients[entries[begin + start + j].pair].sums[thread_ / 8];
			out[0] = half(sum.x);
			out[1] = half(sum.y);
			out[2] = half(sum.z);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

// The pairs of a Gaussian are contiguous, so its gradient needs no atomics.
kernel void gather_gradients(constant FrameUniforms& frame [[buffer(0)]], device const float* position [[buffer(1)]],
	device const float* opacity [[buffer(2)]], device const float* logScale [[buffer(3)]],
	device const float* rotation [[buffer(4)]], device const half* shRest [[buffer(5)]],
	device const ProjectedSplat* splats [[buffer(6)]], device const uint* pairCounts [[buffer(7)]],
	device const uint* pairOffsets [[buffer(8)]], device const PairGradient* pairGradients [[buffer(9)]],
	device SplatGradient* gradients [[buffer(10)]], device uint* visibility [[buffer(11)]],
	uint i [[thread_position_in_grid]])
{
	const FrameUniforms f = frame;
	if (i >= f.gaussianCount)
		return;
	const uint target = f.viewSlot * f.gaussianCount + i;
	const uint first = pairOffsets[i], end = first + pairCounts[i];
	if (first == end || end > f.pairCapacity)
	{
		visibility[target] = 0;
		return;
	}
	SplatGradient out = SplatGradient{};
	float3 weightAndMean(0.0f), moments(0.0f), colors(0.0f), statistics(0.0f);
	for (uint pair = first; pair < end; ++pair)
	{
		const PairGradient part = pairGradients[pair];
		weightAndMean += unpacked(part.sums[0]);
		moments += unpacked(part.sums[1]);
		colors += unpacked(part.sums[2]);
		statistics += unpacked(part.sums[3]);
	}
	visibility[target] = statistics.x > 0.0f ? kInView | kNearFront : kInView;
	const float3 magnitudes = abs(weightAndMean) + abs(moments) + abs(colors) + abs(statistics);
	if (dot(magnitudes, float3(1.0f)) == 0.0f)  // hidden behind others in every tile
	{
		gradients[target] = out;
		return;
	}
	const float unit = 1.0f / float(3 * f.width * f.height);
	const ProjectedSplat s = splats[i];
	const RawGaussian g = loadGaussian(position, opacity, logScale, rotation, i);
	const float2 reach = momentUnit(s, f.minAlphaLog2);
	const float2 mean = unit * reach * float2{weightAndMean.y, weightAndMean.z};
	ProjectedGradient projected;
	projected.centre = 2.0f * float2{s.conicA * mean.x + s.conicB * mean.y, s.conicB * mean.x + s.conicC * mean.y};
	projected.conic = unit * kConicLog2Scale
		* float3{reach.x * reach.x * moments.x, 2.0f * reach.x * reach.y * moments.y, reach.y * reach.y * moments.z};
	const GeometryGradient geometry = backpropProjection(g, f, projected);

	const float3 stored = splatColor(s);
	const float3 color = unit * float3{stored.x > 0.0f ? colors.x : 0.0f,
		stored.y > 0.0f ? colors.y : 0.0f, stored.z > 0.0f ? colors.z : 0.0f};
	const float3 eye{f.cameraPosition[0], f.cameraPosition[1], f.cameraPosition[2]};
	const float3 offset = g.position - eye;
	const float inverseLength = 1.0f / length(offset);
	const float3 direction = offset * inverseLength;
	float3 byDirection(0.0f);
	for (int k = 0; k < shCoefficientCount(f.shDegree); ++k)
		byDirection += shBasisGradient(k, direction) * dot(shCoefficient(shRest, i, k), color);
	const float3 byPosition = geometry.position
		+ (byDirection - direction * dot(direction, byDirection)) * inverseLength;

	// As in the CUDA version, the opacity filter counts as a constant of one here.
	const float opaqueness = sigmoid(g.opacity);
	out.opacity = unit * weightAndMean.x / (kLn2 * exp2(float(s.logOpacity))) * opaqueness * (1.0f - opaqueness);
	for (int k = 0; k < 3; ++k)
	{
		out.position[k] = byPosition[k];
		out.logScale[k] = geometry.logScale[k];
		out.color[k] = color[k];
	}
	for (int k = 0; k < 4; ++k)
		out.rotation[k] = geometry.rotation[k];
	out.centre[0] = projected.centre.x;
	out.centre[1] = projected.centre.y;
	out.centreAbs[0] = unit * statistics.y;
	out.centreAbs[1] = unit * statistics.z;
	gradients[target] = out;
}
