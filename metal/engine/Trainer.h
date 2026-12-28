// Runs the iterations of a training schedule. The schedule itself is decided by the caller.
#pragma once
#include "DensityControl.h"
#include "GradientEngine.h"

struct TrainingView
{
	float view[16];  // column-major world to camera
	float cameraPosition[3];
	float tanHalfFovX, tanHalfFovY;
	uint width, height;
};

struct TrainingSettings
{
	float beta1, beta2, epsilon, averageDecay;
	float lambdaL1, lambdaL2, lambdaDssim;
	float compactBoxMult;
	float background[3];
	float frontTransmittance;
	FrequencySettings frequency;
	DensitySettings density;
};

enum class DensityEvent : uint { None, Structure, LongAxis, LongAxisGatedByOpacity };

struct IterationPlan
{
	uint iteration, viewCount;
	uint images[kMaxBatchViews];
	uint shDegree;
	AdamRates rates;
	float scaleRegularizer, entropyWeight;
	uint measureFrequencies, collectStatistics;
	DensityEvent event;
	uint decayOpacity, pruneFaint;
	uint lastStructureEvent;  // nothing measures frequencies afterwards
	uint startAveraging;      // after this iteration
};

struct TrainingTimes
{
	double steps, frequencies, density;  // seconds
};

class Trainer
{
public:
	Trainer(ComputeDevice& device, const GaussianSet& initial, const TrainingSettings& settings);

	// Copies an image of RGBA8 words and returns its number.
	uint addImage(const TrainingView& view, const uint* pixels);
	// Iterations that measure frequencies need this for their images.
	void prepareDetailMaps(const std::vector<uint>& images);
	void run(const IterationPlan& plan);
	// Puts the running averages into the model.
	void finish();
	// Writes RGB values, clamped to [0, 1].
	void render(const TrainingView& view, uint shDegree, float* rgb);

	const GaussianModel& model() const { return scene_.model; }
	const TrainingTimes& times() const { return times_; }

private:
	struct Image
	{
		TrainingView view;
		Buffer pixels, detail;
	};
	FrameUniforms frameOf(const TrainingView& view, uint shDegree) const;
	void differentiateViews(const IterationPlan& plan);
	void measureViews(const IterationPlan& plan);
	void moveGaussians(const IterationPlan& plan);
	void changeDensity(const IterationPlan& plan);

	ComputeDevice& device_;
	TrainingSettings settings_;
	TrainedScene scene_;
	GradientEngine engine_;
	std::vector<Image> images_;
	TrainingTimes times_{};
};
