// Gathers over many views how much finer than a Gaussian the images are where it is seen.
#pragma once
#include "GradientEngine.h"
#include "Rearrangement.h"

struct FrequencySettings
{
	float minOpacity = 0.4f, minGradient = 0.0f, highThreshold = 0.75f, lowThreshold = 0.1f, probeRadius = 1.0f;
};

class FrequencyMeter
{
public:
	FrequencyMeter(ComputeDevice& device, uint gaussians);

	// Call this right after the engine has differentiated the view. The map holds one half per pixel.
	void measure(const GaussianModel& model, const GradientEngine& engine, const Buffer& detailMap, FrameUniforms frame,
		uint viewSlot, uint seed, const FrequencySettings& settings);

	FrequencyStatistics* statistics() { return static_cast<FrequencyStatistics*>(statistics_->contents()); }
	ProbeStatistics* probes() { return static_cast<ProbeStatistics*>(probes_->contents()); }
	void rearrange(const Rearrangement& r);
	void restart(uint gaussians);
	// Frees the memory when no more structure events follow.
	void retire() { statistics_ = probes_ = nullptr; }

private:
	ComputeDevice* device_;
	Buffer statistics_, probes_;
};
