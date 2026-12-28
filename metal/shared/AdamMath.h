// Rounding that keeps slowly changing optimizer state correct on average. No I/O.
#pragma once
#include "SplatTypes.h"

GS_CONSTANT float kMaxHalf = 65504.0f;
GS_CONSTANT float kSmallestHalf = 5.9604644775390625e-8f;

inline uint mixBits(uint x)
{
	const uint state = x * 747796405u + 2891336453u;
	const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

// A number in [0, 1) that differs by step, Gaussian and stored value.
inline float hashNoise(uint step, uint gaussian, uint stream)
{
	return float(mixBits(gaussian ^ mixBits(step * 256u + stream)) >> 8) * (1.0f / 16777216.0f);
}

// Rounds to one of the two nearest halves, to each as often as it is near, with noise in [0, 1).
inline half roundToHalf(float x, float noise)
{
	const float magnitude = min(x < 0.0f ? -x : x, kMaxHalf);
	const float unit = magnitude < 6.103515625e-5f ? kSmallestHalf
		: as_type<float>((as_type<uint>(magnitude) & 0x7f800000u) - (10u << 23));
	const float steps = magnitude / unit;
	float whole = float(uint(steps));
	if (steps - whole > noise)
		whole += 1.0f;
	const float rounded = min(whole * unit, kMaxHalf);
	return half(x < 0.0f ? -rounded : rounded);
}
