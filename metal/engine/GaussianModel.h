// The parameters of a scene, in buffers that a device can train.
#pragma once
#include "ComputeDevice.h"

struct GaussianSet
{
	std::vector<float> position, opacity, logScale, rotation, dc;  // 3, 1, 3, 4 and 3 values each
	std::vector<half> shRest;                                      // 15 coefficients of RGB each
	uint count() const { return uint(opacity.size()); }
};

struct GaussianModel
{
	uint count = 0;
	Buffer position, opacity, logScale, rotation, dc, shRest;
};

GaussianModel uploadGaussians(ComputeDevice& device, const GaussianSet& set);
GaussianSet downloadGaussians(const GaussianModel& model);
