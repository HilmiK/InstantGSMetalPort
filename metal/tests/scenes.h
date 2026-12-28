#pragma once
#include "../shared/SplatTypes.h"

// A camera at z = -4 that looks along +z.
inline FrameUniforms testFrame(unsigned width, unsigned height, unsigned gaussians)
{
	FrameUniforms f{};
	for (int i = 0; i < 4; ++i)
		f.view[5 * i] = 1.0f;
	f.view[14] = 4.0f;
	f.cameraPosition[2] = -4.0f;
	f.tanHalfFovX = 0.6f;
	f.tanHalfFovY = 0.6f * height / width;
	f.width = width;
	f.height = height;
	f.tilesX = (width + kTileWidth - 1) / kTileWidth;
	f.tilesY = (height + kTileHeight - 1) / kTileHeight;
	f.gaussianCount = gaussians;
	f.shDegree = 3;
	f.compactBoxMult = 1.0f;
	f.minAlphaLog2 = -8.0f;
	f.stopTransmittance = 1.0f / 8192.0f;
	f.frontTransmittance = 0.9f;
	f.collectStatistics = 1;
	return f;
}
