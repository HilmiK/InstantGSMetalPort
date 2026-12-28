// Projection, tile coverage and blending of one Gaussian, with their derivatives. No I/O.
#pragma once
#include "SplatTypes.h"

GS_CONSTANT float kNearPlane = 0.2f;
GS_CONSTANT float kFrustumGuard = 1.3f;
GS_CONSTANT float kFilterVariance = 0.1f;
GS_CONSTANT float kDeterminantFloor = 1e-6f;
GS_CONSTANT float kMaxAlpha = 255.0f / 256.0f;
GS_CONSTANT float kLog2e = 1.4426950408889634f;
GS_CONSTANT float kLn2 = 0.6931471805599453f;
GS_CONSTANT float kConicLog2Scale = -0.5f * kLog2e;
GS_CONSTANT float kShC0 = 0.28209479177387814f;

struct RawGaussian
{
	float3 position;
	float opacity;
	float3 logScale;
	float4 rotation;  // scalar first
};

struct Projection
{
	bool visible;
	float2 centre;
	float3 conic;  // inverse covariance xx, xy, yy
	float opacity;
	float depth;
};

struct ProjectedGradient
{
	float2 centre;
	float3 conic;  // the xy entry counts both off-diagonal places
};

struct GeometryGradient
{
	float3 position, logScale;
	float4 rotation;
};

struct RotationColumns
{
	float3 c0, c1, c2;
};

inline float2 focalLengths(const GS_THREAD FrameUniforms& f)
{
	return float2{float(f.width) / (2.0f * f.tanHalfFovX), float(f.height) / (2.0f * f.tanHalfFovY)};
}

inline float3 viewRow(const GS_THREAD FrameUniforms& f, int row)
{
	return float3{f.view[row], f.view[4 + row], f.view[8 + row]};
}

inline float3 toCamera(const GS_THREAD FrameUniforms& f, float3 p)
{
	return float3{dot(viewRow(f, 0), p) + f.view[12], dot(viewRow(f, 1), p) + f.view[13],
		dot(viewRow(f, 2), p) + f.view[14]};
}

inline RotationColumns rotationColumns(float4 q)
{
	const float w = q.x, x = q.y, y = q.z, z = q.w;
	return RotationColumns{
		float3{1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y)},
		float3{2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x)},
		float3{2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y)}};
}

inline float4 rotationGradient(float4 q, const GS_THREAD RotationColumns& g)
{
	const float w = q.x, x = q.y, y = q.z, z = q.w;
	return 2.0f * float4{
		z * g.c0.y - y * g.c0.z - z * g.c1.x + x * g.c1.z + y * g.c2.x - x * g.c2.y,
		y * g.c0.y + z * g.c0.z + y * g.c1.x - 2.0f * x * g.c1.y + w * g.c1.z + z * g.c2.x - w * g.c2.y
			- 2.0f * x * g.c2.z,
		-2.0f * y * g.c0.x + x * g.c0.y - w * g.c0.z + x * g.c1.x + z * g.c1.z + w * g.c2.x + z * g.c2.y
			- 2.0f * y * g.c2.z,
		-2.0f * z * g.c0.x + w * g.c0.y + x * g.c0.z - w * g.c1.x - 2.0f * z * g.c1.y + y * g.c1.z + x * g.c2.x
			+ y * g.c2.y};
}

// Everything the projection and its derivative share.
struct ProjectionTerms
{
	float3 camera;
	float2 focal, ratio, clampedRatio;
	float inverseDepth, inverseRotationNorm;
	float4 rotation;
	float3 scale;
	RotationColumns axes;
	float3 t0, t1;  // rows of the world to pixel Jacobian
	float3 u0, u1;  // the same rows in the scaled frame of the Gaussian
	float3 rawCovariance;
};

inline ProjectionTerms projectionTerms(const GS_THREAD RawGaussian& g, const GS_THREAD FrameUniforms& f)
{
	ProjectionTerms t;
	t.camera = toCamera(f, g.position);
	t.focal = focalLengths(f);
	t.inverseDepth = 1.0f / t.camera.z;
	t.ratio = t.camera.xy * t.inverseDepth;
	const float2 limit = kFrustumGuard * float2{f.tanHalfFovX, f.tanHalfFovY};
	t.clampedRatio = clamp(t.ratio, -limit, limit);
	t.inverseRotationNorm = 1.0f / sqrt(max(dot(g.rotation, g.rotation), 1e-24f));
	t.rotation = g.rotation * t.inverseRotationNorm;
	t.scale = float3{exp(g.logScale.x), exp(g.logScale.y), exp(g.logScale.z)};
	t.axes = rotationColumns(t.rotation);
	const float2 j = t.focal * t.inverseDepth;
	const float3 depthRow = viewRow(f, 2);
	t.t0 = j.x * (viewRow(f, 0) - t.clampedRatio.x * depthRow);
	t.t1 = j.y * (viewRow(f, 1) - t.clampedRatio.y * depthRow);
	t.u0 = t.scale * float3{dot(t.axes.c0, t.t0), dot(t.axes.c1, t.t0), dot(t.axes.c2, t.t0)};
	t.u1 = t.scale * float3{dot(t.axes.c0, t.t1), dot(t.axes.c1, t.t1), dot(t.axes.c2, t.t1)};
	t.rawCovariance = float3{dot(t.u0, t.u0), dot(t.u0, t.u1), dot(t.u1, t.u1)};
	return t;
}

inline float3 inverseSymmetric(float3 m, float determinant)
{
	return float3{m.z, -m.y, m.x} / determinant;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline Projection projectGaussian(const GS_THREAD RawGaussian& g, const GS_THREAD FrameUniforms& f)
{
	Projection p;
	p.depth = toCamera(f, g.position).z;
	p.visible = p.depth > kNearPlane;
	if (!p.visible)
		return p;
	const ProjectionTerms t = projectionTerms(g, f);
	const float3 raw = t.rawCovariance;
	const float3 covariance = raw + float3{kFilterVariance, 0.0f, kFilterVariance};
	const float determinant = covariance.x * covariance.z - covariance.y * covariance.y;
	const float rawDeterminant = max(kDeterminantFloor, raw.x * raw.z - raw.y * raw.y);
	p.centre = t.focal * t.ratio + 0.5f * float2{float(f.width) - 1.0f, float(f.height) - 1.0f};
	p.conic = inverseSymmetric(covariance, determinant);
	// The filter widens the splat, so its opacity drops to keep the same total light.
	p.opacity = sigmoid(g.opacity) * sqrt(rawDeterminant / determinant);
	p.visible = determinant > 0.0f && isfinite(determinant);
	return p;
}

inline GeometryGradient backpropProjection(const GS_THREAD RawGaussian& g, const GS_THREAD FrameUniforms& f,
	const GS_THREAD ProjectedGradient& d)
{
	const ProjectionTerms t = projectionTerms(g, f);
	const float3 covariance = t.rawCovariance + float3{kFilterVariance, 0.0f, kFilterVariance};
	const float3 q = inverseSymmetric(covariance, covariance.x * covariance.z - covariance.y * covariance.y);

	// dL/dV = -Q G Q with the symmetric G that holds half of the xy gradient in each place.
	const float gxx = d.conic.x, gxy = 0.5f * d.conic.y, gyy = d.conic.z;
	const float2 row0{q.x * gxx + q.y * gxy, q.x * gxy + q.y * gyy};
	const float2 row1{q.y * gxx + q.z * gxy, q.y * gxy + q.z * gyy};
	const float vxx = -(row0.x * q.x + row0.y * q.y), vxy = -(row0.x * q.y + row0.y * q.z);
	const float vyy = -(row1.x * q.y + row1.y * q.z);
	const float3 du0 = 2.0f * (vxx * t.u0 + vxy * t.u1);
	const float3 du1 = 2.0f * (vxy * t.u0 + vyy * t.u1);

	GeometryGradient out;
	out.logScale = du0 * t.u0 + du1 * t.u1;
	const float3 s0 = du0 * t.scale, s1 = du1 * t.scale;
	const RotationColumns dAxes{s0.x * t.t0 + s1.x * t.t1, s0.y * t.t0 + s1.y * t.t1, s0.z * t.t0 + s1.z * t.t1};
	const float4 dq = rotationGradient(t.rotation, dAxes);
	out.rotation = (dq - t.rotation * dot(dq, t.rotation)) * t.inverseRotationNorm;

	const float3 dt0 = s0.x * t.axes.c0 + s0.y * t.axes.c1 + s0.z * t.axes.c2;
	const float3 dt1 = s1.x * t.axes.c0 + s1.y * t.axes.c1 + s1.z * t.axes.c2;
	const float3 depthRow = viewRow(f, 2);
	const float2 j = t.focal * t.inverseDepth;
	const float2 dRatioOfRows = -j * float2{dot(dt0, depthRow), dot(dt1, depthRow)};
	const float2 dRatio = d.centre * t.focal + float2{
		t.ratio.x == t.clampedRatio.x ? dRatioOfRows.x : 0.0f, t.ratio.y == t.clampedRatio.y ? dRatioOfRows.y : 0.0f};
	const float2 dCamera = dRatio * t.inverseDepth;
	const float dDepth = -t.inverseDepth * (dot(dt0, t.t0) + dot(dt1, t.t1)) - dot(dCamera, t.ratio);
	out.position = viewRow(f, 0) * dCamera.x + viewRow(f, 1) * dCamera.y + depthRow * dDepth;
	return out;
}

inline float shBasis(int k, float3 d)
{
	const float x = d.x, y = d.y, z = d.z;
	switch (k)
	{
	case 0: return -0.4886025119029199f * y;
	case 1: return 0.4886025119029199f * z;
	case 2: return -0.4886025119029199f * x;
	case 3: return 1.0925484305920792f * x * y;
	case 4: return -1.0925484305920792f * y * z;
	case 5: return 0.31539156525252005f * (2.0f * z * z - x * x - y * y);
	case 6: return -1.0925484305920792f * x * z;
	case 7: return 0.5462742152960396f * (x * x - y * y);
	case 8: return -0.5900435899266435f * y * (3.0f * x * x - y * y);
	case 9: return 2.890611442640554f * x * y * z;
	case 10: return -0.4570457994644658f * y * (4.0f * z * z - x * x - y * y);
	case 11: return 0.3731763325901154f * z * (2.0f * z * z - 3.0f * x * x - 3.0f * y * y);
	case 12: return -0.4570457994644658f * x * (4.0f * z * z - x * x - y * y);
	case 13: return 1.445305721320277f * z * (x * x - y * y);
	default: return -0.5900435899266435f * x * (x * x - 3.0f * y * y);
	}
}

inline float3 shBasisGradient(int k, float3 d)
{
	const float x = d.x, y = d.y, z = d.z;
	const float xx = x * x, yy = y * y, zz = z * z;
	switch (k)
	{
	case 0: return float3{0.0f, -0.4886025119029199f, 0.0f};
	case 1: return float3{0.0f, 0.0f, 0.4886025119029199f};
	case 2: return float3{-0.4886025119029199f, 0.0f, 0.0f};
	case 3: return 1.0925484305920792f * float3{y, x, 0.0f};
	case 4: return -1.0925484305920792f * float3{0.0f, z, y};
	case 5: return 0.31539156525252005f * float3{-2.0f * x, -2.0f * y, 4.0f * z};
	case 6: return -1.0925484305920792f * float3{z, 0.0f, x};
	case 7: return 0.5462742152960396f * float3{2.0f * x, -2.0f * y, 0.0f};
	case 8: return -0.5900435899266435f * float3{6.0f * x * y, 3.0f * (xx - yy), 0.0f};
	case 9: return 2.890611442640554f * float3{y * z, x * z, x * y};
	case 10: return -0.4570457994644658f * float3{-2.0f * x * y, 4.0f * zz - xx - 3.0f * yy, 8.0f * y * z};
	case 11: return 0.3731763325901154f * float3{-6.0f * x * z, -6.0f * y * z, 6.0f * zz - 3.0f * xx - 3.0f * yy};
	case 12: return -0.4570457994644658f * float3{4.0f * zz - 3.0f * xx - yy, -2.0f * x * y, 8.0f * x * z};
	case 13: return 1.445305721320277f * float3{2.0f * x * z, -2.0f * y * z, xx - yy};
	default: return -0.5900435899266435f * float3{3.0f * (xx - yy), -6.0f * x * y, 0.0f};
	}
}

inline int shCoefficientCount(uint degree) { return int((degree + 1) * (degree + 1)) - 1; }

inline float splatPower(const GS_THREAD ProjectedSplat& s, float2 pixel)
{
	const float2 d = s.centre - pixel;
	return s.conicA * d.x * d.x + 2.0f * s.conicB * d.x * d.y + s.conicC * d.y * d.y + float(s.logOpacity);
}

// The ellipse of a splat cut into tile rows.
struct TileCover
{
	int firstRow, endRow;
	float reach;           // quadratic form at the edge
	float2 radius;
	float rowOfRightmost;  // dy at the largest dx, the smallest dx lies at its negative
	int2 pixelLow, pixelHigh;
};

inline float2 ellipseRadius(const GS_THREAD ProjectedSplat& s, float reach)
{
	const float determinant = s.conicA * s.conicC - s.conicB * s.conicB;
	return float2{sqrt(reach * -s.conicC / determinant), sqrt(reach * -s.conicA / determinant)};
}

inline TileCover tileCover(const GS_THREAD ProjectedSplat& s, const GS_THREAD FrameUniforms& f)
{
	TileCover c;
	c.firstRow = c.endRow = 0;
	const float visibleReach = float(s.logOpacity) - f.minAlphaLog2;
	const float determinant = s.conicA * s.conicC - s.conicB * s.conicB;
	if (!(visibleReach >= 0.0f && determinant > 0.0f && s.conicA < 0.0f))
		return c;
	c.reach = f.compactBoxMult * visibleReach;
	c.radius = ellipseRadius(s, c.reach);
	c.rowOfRightmost = -s.conicB * c.radius.x / s.conicC;

	const float2 last{float(f.width) - 1.0f, float(f.height) - 1.0f};
	const float2 visible = ellipseRadius(s, visibleReach) + 0.01f;
	const float2 low = max(s.centre - visible, float2(0.0f)), high = min(s.centre + visible, last);
	if (!(low.x <= high.x && low.y <= high.y))
		return c;
	c.pixelLow = int2{int(low.x), int(low.y)};
	c.pixelHigh = int2{int(high.x), int(high.y)};
	const float top = (s.centre.y - c.radius.y) / float(kTileHeight);
	const float bottom = (s.centre.y + c.radius.y) / float(kTileHeight);
	if (bottom < 0.0f || top >= float(f.tilesY))
		return c;
	c.firstRow = max(int(max(top, 0.0f)), c.pixelLow.y / kTileHeight);
	c.endRow = min(int(min(bottom, float(f.tilesY) - 1.0f)), c.pixelHigh.y / kTileHeight) + 1;
	return c;
}

// Half-open range of the tile columns that the ellipse touches within one tile row.
inline int2 coveredColumns(const GS_THREAD TileCover& c, const GS_THREAD ProjectedSplat& s, int row,
	const GS_THREAD FrameUniforms& f)
{
	const float low = max(float(row * kTileHeight) - s.centre.y, -c.radius.y);
	const float high = min(float((row + 1) * kTileHeight) - s.centre.y, c.radius.y);
	const float dyRight = clamp(c.rowOfRightmost, low, high), dyLeft = clamp(-c.rowOfRightmost, low, high);
	const float determinant = s.conicA * s.conicC - s.conicB * s.conicB;
	const float rootRight = sqrt(max(0.0f, -c.reach * s.conicA - determinant * dyRight * dyRight));
	const float rootLeft = sqrt(max(0.0f, -c.reach * s.conicA - determinant * dyLeft * dyLeft));
	// The conic is negative definite, so the minus root lies on the right.
	const float right = s.centre.x + (-s.conicB * dyRight - rootRight) / s.conicA;
	const float left = s.centre.x + (-s.conicB * dyLeft + rootLeft) / s.conicA;
	if (right < 0.0f || left >= float(f.tilesX * kTileWidth))
		return int2{0, 0};
	const int first = max(int(max(left, 0.0f)), c.pixelLow.x) / kTileWidth;
	const int last = min(int(min(right, float(f.width) - 1.0f)), c.pixelHigh.x) / kTileWidth;
	return int2{first, max(first, last + 1)};
}
