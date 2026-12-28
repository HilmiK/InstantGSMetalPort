// How fine the texture of an image is around each pixel, in cycles that a Gaussian must be able to show.
#pragma once
#include <vector>
#include "../shared/SplatTypes.h"

// The image holds RGBA8 words. The result has one value per pixel, near 1 for texture at the pixel scale and
// lower for smoother places. Images must be at least 8 pixels in each direction.
std::vector<half> detailMap(const uint* image, uint width, uint height);
