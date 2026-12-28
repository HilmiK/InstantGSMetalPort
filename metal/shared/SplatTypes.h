// Data layouts shared by the Metal kernels and the C++ host.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define GS_THREAD thread
#define GS_LOCAL(index) [[threadgroup(index)]]
#define GS_CONSTANT constant constexpr
#else
#include <bit>
#include <cmath>
#include <type_traits>
#include <simd/simd.h>
using uint = unsigned int;
using ushort = unsigned short;
using half = _Float16;
using half4 = simd::half4;
using simd::float2;
using simd::float3;
using simd::float4;
using simd::int2;
using simd::uint2;
using simd::dot;
using std::ceil;
using std::exp;
using std::floor;
using std::isfinite;
using std::sqrt;
struct packed_float3
{
	float v[3];
	packed_float3() = default;
	explicit packed_float3(float3 f) : v{f.x, f.y, f.z} {}
	operator float3() const { return float3{v[0], v[1], v[2]}; }
};
#define GS_THREAD
#define GS_LOCAL(index)
#define GS_CONSTANT constexpr

// The Metal standard library functions that the shared code uses.
template <typename To, typename From> inline To as_type(From v) { return std::bit_cast<To>(v); }
template <typename T> requires std::is_arithmetic_v<T> inline T min(T a, T b) { return b < a ? b : a; }
template <typename T> requires std::is_arithmetic_v<T> inline T max(T a, T b) { return a < b ? b : a; }
inline float2 min(float2 a, float2 b) { return simd_min(a, b); }
inline float2 max(float2 a, float2 b) { return simd_max(a, b); }
inline float3 max(float3 a, float3 b) { return simd_max(a, b); }
inline float clamp(float x, float low, float high) { return min(max(x, low), high); }
inline float3 clamp(float3 x, float3 low, float3 high) { return simd_min(simd_max(x, low), high); }
inline float2 clamp(float2 x, float2 low, float2 high) { return min(max(x, low), high); }
#endif

GS_CONSTANT int kTileWidth = 16;
GS_CONSTANT int kTileHeight = 8;
GS_CONSTANT uint kTilePixels = 128;
GS_CONSTANT uint kSimdWidth = 32;
GS_CONSTANT uint kTileSimdGroups = kTilePixels / kSimdWidth;
GS_CONSTANT uint kColumnPixels = kTilePixels / kSimdWidth;
GS_CONSTANT uint kSplatChunk = 64;         // splats of one tile held in threadgroup memory at a time
GS_CONSTANT uint kShortSortEntries = 1024;  // the longest tile list that is sorted with little threadgroup memory
GS_CONSTANT uint kLocalSortEntries = 4096;  // as much of a tile list as threadgroup memory holds
GS_CONSTANT uint kSliceLength = 512;    // longer tile lists are cut in small images
GS_CONSTANT uint kFewTiles = 512;       // the most tiles of a small image
GS_CONSTANT uint kScanItemsPerThread = 4;
GS_CONSTANT uint kScanThreads = 256;
GS_CONSTANT uint kScanBlock = kScanItemsPerThread * kScanThreads;
GS_CONSTANT int kShRestCoefficients = 15;
GS_CONSTANT int kShRestValues = 3 * kShRestCoefficients;

struct FrameUniforms
{
	float view[16];  // column-major world to camera
	float cameraPosition[3];
	float tanHalfFovX, tanHalfFovY;
	float background[3];
	float compactBoxMult;
	float minAlphaLog2;       // fainter contributions are skipped
	float stopTransmittance;  // a pixel ends once less light than this passes
	float frontTransmittance;  // more light than this reaches a splat that is near the front
	float lambdaL1, lambdaL2, lambdaDssim;
	uint width, height, tilesX, tilesY;
	uint gaussianCount, shDegree;
	uint pairCapacity;
	uint viewSlot;  // where a batch keeps the gradients of this view
	uint collectStatistics;  // also fill centreAbs and nearFront, which only densification needs
	uint sliceLength;  // longer tile lists are cut
};

struct ScanUniforms
{
	uint count;
};

struct ProjectedSplat
{
	float2 centre;
	float conicA, conicB, conicC;  // log2 alpha = A dx^2 + 2B dx dy + C dy^2 + logOpacity
	half logOpacity;
	half red, green, blue;
	float depth;  // zero when the splat is not drawn
};
static_assert(sizeof(ProjectedSplat) == 32, "a splat stays a 32-byte record");

struct TileEntry
{
	uint depthKey, pair;
};

// A part of the list of a tile.
struct Slice
{
	uint tile, first;
};

// A pixel of a slice. blend_tiles fills it as if the slice were in front, and join_slices turns it into its surroundings.
struct SlicePixel
{
	packed_float3 color;  // of the slice, then of all that lies behind it
	float light;          // that passes the slice, then that is left after it and all in front
	uint contributors;    // the pixel blended nothing from this entry of the slice on
};

// Sums over the pixels of one tile. w is the derivative of the loss by the log2 alpha of a pixel, and u and v are the
// distances to the centre over momentUnit, which keeps the sums in the range of a half.
struct PairGradient
{
	half sums[4][3];  // w, w u, w v; w u u, w u v, w v v; red, green, blue; pixels near the front, |w d/dx|, |w d/dy|
};
static_assert(sizeof(PairGradient) == 24, "writing pairs takes much of the time of backprop_tiles");

struct SplatGradient
{
	float position[3];
	float opacity;
	float logScale[3];
	float rotation[4];
	float color[3];
	float centre[2], centreAbs[2];  // in pixels, for densification
};

// What a view sees of a Gaussian. Only a Gaussian in view gets a SplatGradient, which saves writing and reading the
// records of all the others. Their records keep what an earlier view left there.
GS_CONSTANT uint kInView = 1;     // the splat reached at least one tile
GS_CONSTANT uint kNearFront = 2;  // some pixel sees it through almost nothing

GS_CONSTANT uint kMaxBatchViews = 4;
GS_CONSTANT int kColorCoefficients = 1 + kShRestCoefficients;

struct AdamUniforms
{
	float cameraPosition[kMaxBatchViews][3];
	float halfSize[kMaxBatchViews][2];
	float beta1, beta2, epsilon, inverseRootCorrection;
	float positionStep, dcStep, shRestStep, opacityStep, scaleStep, rotationStep;  // rates over the bias correction
	float opacityRate, scaleRate;
	float scaleRegularizer, entropyWeight;
	float averageDecay;  // zero while no average is kept
	uint gaussianCount, viewCount, shDegree, step, collectStatistics;
};

// Mean gradients and roots of mean squares. They are scaled up to suit the range of a half.
struct AdamMoments
{
	half4 color[kColorCoefficients];  // RGB means with one shared root; the base colour comes first
	half position[6], logScale[6], rotation[8], opacity[2];  // the means, then the roots
};

struct DensityStatistics
{
	float gradient, absoluteGradient;  // sums of lengths, in normalized screen units
	uint views;
	uint everVisible;
	uint momentStart;  // the iteration when the optimizer last forgot this Gaussian
};

GS_CONSTANT uint kProbeCells = 27;

struct FrequencyUniforms
{
	FrameUniforms frame;
	float minOpacity, minGradient, highThreshold, lowThreshold, probeRadius;
	uint seed;
};

// In how many views a Gaussian was too coarse or too fine, and into how many parts each axis should be split.
struct FrequencyStatistics
{
	uint views, high, low;
	uint split[3];
};

struct ProbeCell
{
	ushort seen, high;
};

// The same for 3 x 3 x 3 points inside the Gaussian, with the loss around each.
struct ProbeStatistics
{
	ProbeCell cells[kProbeCells];
	float loss[kProbeCells];
};

// How far the running average is ahead of the parameters.
struct AverageLag
{
	float opacity, logScale[3];
};
