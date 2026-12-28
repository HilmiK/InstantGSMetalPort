// The Gaussians that training starts from.
#pragma once
#include "GaussianModel.h"

// One round Gaussian per point, as wide as the distance to its three nearest neighbours, and if asked a faint
// grid on each face of the bounding box for what lies beyond the points. Colours are in [0, 1].
GaussianSet initialGaussians(const float* points, const float* colors, uint count, float opacity, bool boxFaces);

// The mean of the squared distances to the three nearest other points.
std::vector<float> meanSquaredNeighbourDistance(const float* points, uint count);
