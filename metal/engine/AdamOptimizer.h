// Moves the Gaussians against the gradients of a batch of views.
#pragma once
#include "GaussianModel.h"
#include "Rearrangement.h"

struct AdamRates
{
	float position, dc, shRest, opacity, scale, rotation;
};

struct AdamStep
{
	static constexpr uint kMaxViews = kMaxBatchViews;
	struct View
	{
		float cameraPosition[3];
		float halfSize[2];  // half the image size in pixels
	};
	View views[kMaxViews];
	uint viewCount, shDegree;
	float beta1, beta2, epsilon;
	AdamRates rates;
	float scaleRegularizer, entropyWeight;
	bool collectStatistics;
};

class AdamOptimizer
{
public:
	AdamOptimizer(ComputeDevice& device, uint gaussians);

	// The gradients hold one SplatGradient per Gaussian for the first view, then for the next.
	void step(GaussianModel& model, const Buffer& gradients, const AdamStep& step);
	// The same without waiting: the model has moved once the device has finished. Nothing may be pending before.
	void encodeStep(GaussianModel& model, const Buffer& gradients, const AdamStep& step);
	DensityStatistics* statistics() const { return static_cast<DensityStatistics*>(statistics_->contents()); }
	// The average squared opacity gradient of a Gaussian, corrected for its start at zero. Only ratios matter.
	float opacityMeanSquare(uint gaussian, float beta2, int iteration) const;

	// The next functions keep the state in line with a changed model.
	void rearrange(const Rearrangement& r, int iteration);
	void restart(uint gaussians, int iteration);
	void forgetMoments(int iteration);
	void restartGradientStatistics();

	// From here on a running average of opacity and scale is kept. Finishing puts it into the model.
	void startAveraging(float decay);
	void finishAveraging(GaussianModel& model);

private:
	ComputeDevice* device_;
	uint count_, steps_ = 0;
	int momentsForgotten_ = 0;
	float averageDecay_ = 0.0f;
	Buffer moments_, statistics_, lags_, visibleCounts_;
};
