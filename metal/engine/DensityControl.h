// Adds Gaussians where the images need more, and removes those that they do not need.
#pragma once
#include "AdamOptimizer.h"
#include "FrequencyMeter.h"

struct DensitySettings
{
	// Splitting along the longest axis
	float longAxisThreshold = 0.00075f, childShrink = 0.45f, childOpacityScale = 0.8f, childOffset = 1.0f;
	float splitMinOpacity = 0.005f;
	// Structure densification
	float splitRatioGradient = 1e-5f, splitRatio = 0.8f, lowDetailRatio = 0.8f;
	float cloneGradient = 0.0002f, splitAbsoluteGradient = 0.0002f, denseExtent = 0.001f, minViews = 0.5f;
	float probeSplitRatio = 0.6f, probeLossRatio = 0.7f, structureOpacityScale = 1.0f, structureScalePower = 1.0f;
	float optimizerPruneFraction = 0.25f, beta2 = 0.9985f;
	// Pruning. A largest scale of zero means no limit.
	float pruneMinOpacity = 0.05f, pruneMaxScale = 0.0f, opacityDecay = 0.9f;
};

struct TrainedScene
{
	GaussianModel model;
	AdamOptimizer optimizer;
	FrequencyMeter meter;
};

// Every function sorts the Gaussians by place. The iteration tells how old the optimizer's averages are.
void splitLongAxis(ComputeDevice& device, TrainedScene& scene, const DensitySettings& settings, bool gateByPruneOpacity,
	int iteration = 0);
void densifyStructure(ComputeDevice& device, TrainedScene& scene, const DensitySettings& settings, int iteration);
void pruneFaint(ComputeDevice& device, TrainedScene& scene, const DensitySettings& settings);
void sortByPlace(ComputeDevice& device, TrainedScene& scene);
void decayOpacity(TrainedScene& scene, const DensitySettings& settings, int iteration);
