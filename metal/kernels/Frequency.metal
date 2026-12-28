// Compares the detail that an image asks for with the detail that each Gaussian can show.
#include "../shared/SplatMath.h"
#include "../shared/AdamMath.h"

GS_CONSTANT float kDetailOffset = 1e-5f;
GS_CONSTANT float kPi = 3.14159265358979f;

inline float valueAt(device const half* detail, uint pixel)
{
	return float(detail[pixel]);
}

// The size of the loss gradient of a pixel.
inline float valueAt(device const half4* gradient, uint pixel)
{
	const half4 change = gradient[pixel];
	return abs(float(change.x)) + abs(float(change.y)) + abs(float(change.z));
}

template <typename Map>
inline float bilinear(float2 at, int width, int height, Map map)
{
	const float left = floor(at.x), top = floor(at.y);
	const float right = at.x - left, bottom = at.y - top;
	const int x = int(left), y = int(top);
	float sum = 0.0f;
	for (int dy = 0; dy < 2; ++dy)
		for (int dx = 0; dx < 2; ++dx)
			if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height)
				sum += (dx == 1 ? right : 1.0f - right) * (dy == 1 ? bottom : 1.0f - bottom)
					* valueAt(map, uint(y + dy) * uint(width) + uint(x + dx));
	return sum;
}

// Squared lengths, in pixels, of the three axes of the Gaussian moved to a point in camera space.
inline float3 axisLengthsSquared(GS_THREAD const ProjectionTerms& t, GS_THREAD const FrameUniforms& f, float3 camera)
{
	const float2 limit = kFrustumGuard * float2{f.tanHalfFovX, f.tanHalfFovY};
	const float inverseDepth = 1.0f / camera.z;
	const float2 ratio = clamp(float2{camera.x, camera.y} * inverseDepth, -limit, limit);
	const float3 depthRow = viewRow(f, 2);
	const float3 rowX = t.focal.x * inverseDepth * (viewRow(f, 0) - ratio.x * depthRow);
	const float3 rowY = t.focal.y * inverseDepth * (viewRow(f, 1) - ratio.y * depthRow);
	const float3 u = t.scale * float3{dot(t.axes.c0, rowX), dot(t.axes.c1, rowX), dot(t.axes.c2, rowX)};
	const float3 v = t.scale * float3{dot(t.axes.c0, rowY), dot(t.axes.c1, rowY), dot(t.axes.c2, rowY)};
	return u * u + v * v + float3(1e-8f);
}

inline float2 pixelOf(GS_THREAD const ProjectionTerms& t, GS_THREAD const FrameUniforms& f, float3 camera)
{
	return float2{t.focal.x * camera.x / camera.z + 0.5f * float(f.width - 1),
		t.focal.y * camera.y / camera.z + 0.5f * float(f.height - 1)};
}

kernel void measure_frequencies(constant FrequencyUniforms& u [[buffer(0)]],
	device const float* position [[buffer(1)]], device const float* opacity [[buffer(2)]],
	device const float* logScale [[buffer(3)]], device const float* rotation [[buffer(4)]],
	device const SplatGradient* gradients [[buffer(5)]], device const half4* pixelGradient [[buffer(6)]],
	device const half* detail [[buffer(7)]], device FrequencyStatistics* statistics [[buffer(8)]],
	device ProbeStatistics* probes [[buffer(9)]], device const uint* visibility [[buffer(10)]],
	uint i [[thread_position_in_grid]])
{
	const FrameUniforms f = u.frame;
	if (i >= f.gaussianCount || (visibility[f.viewSlot * f.gaussianCount + i] & kNearFront) == 0)
		return;
	device const SplatGradient& gradient = gradients[f.viewSlot * f.gaussianCount + i];
	const float2 slope = 0.5f * float2{gradient.centre[0] * float(f.width), gradient.centre[1] * float(f.height)};
	const RawGaussian g = loadGaussian(position, opacity, logScale, rotation, i);
	if (!(1.0f / (1.0f + exp(-g.opacity)) > u.minOpacity)
		|| !(dot(slope, slope) > u.minGradient * u.minGradient))
		return;
	const ProjectionTerms t = projectionTerms(g, f);
	const int width = int(f.width), height = int(f.height);

	// One random pixel of the splat stands for all of them.
	const float radius = sqrt(-2.0f * log(1.0f - hashNoise(u.seed, i, 0)));
	const float angle = 2.0f * kPi * hashNoise(u.seed, i, 1);
	const float l11 = sqrt(max(t.rawCovariance.x + kFilterVariance, 1e-6f));
	const float l21 = t.rawCovariance.y / l11;
	const float l22 = sqrt(max(t.rawCovariance.z + kFilterVariance - l21 * l21, 1e-6f));
	const float2 normal = radius * float2{cos(angle), sin(angle)};
	const float2 sample = pixelOf(t, f, t.camera) + float2{l11 * normal.x, l21 * normal.x + l22 * normal.y};
	const float wanted = bilinear(sample, width, height, detail) + kDetailOffset;

	const float3 lengths = axisLengthsSquared(t, f, t.camera);
	FrequencyStatistics s = statistics[i];
	++s.views;
	float largest = 0.0f;
	for (int k = 0; k < 3; ++k)
	{
		const float cycles = sqrt(lengths[k]) * wanted;
		largest = max(largest, cycles);
		s.split[k] = max(s.split[k], uint(min(ceil(sqrt(max(cycles, 1.0f))), 65535.0f)));
	}
	if (largest > u.highThreshold)
		++s.high;
	else if (largest <= u.lowThreshold)
		++s.low;
	statistics[i] = s;

	for (uint cell = 0; cell < kProbeCells; ++cell)
	{
		const float3 local = u.probeRadius * t.scale
			* float3{float(cell / 9u) - 1.0f, float(cell / 3u % 3u) - 1.0f, float(cell % 3u) - 1.0f};
		const float3 offset = t.axes.c0 * local.x + t.axes.c1 * local.y + t.axes.c2 * local.z;
		const float3 camera = t.camera
			+ float3{dot(viewRow(f, 0), offset), dot(viewRow(f, 1), offset), dot(viewRow(f, 2), offset)};
		if (!(camera.z > kNearPlane))
			continue;
		const float2 at = pixelOf(t, f, camera);
		if (at.x < 0.0f || at.x >= float(width) || at.y < 0.0f || at.y >= float(height))
			continue;
		const float3 size = axisLengthsSquared(t, f, camera);
		const float cycles = sqrt(max(size.x, max(size.y, size.z)))
			* (bilinear(at, width, height, detail) + kDetailOffset);
		probes[i].cells[cell].seen += 1;
		if (cycles > u.highThreshold)
			probes[i].cells[cell].high += 1;
		probes[i].loss[cell] += bilinear(at, width, height, pixelGradient);
	}
}
