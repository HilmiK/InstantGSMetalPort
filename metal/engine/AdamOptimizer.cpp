#include "AdamOptimizer.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

AdamOptimizer::AdamOptimizer(ComputeDevice& device, uint gaussians)
	: device_(&device), count_(gaussians), moments_(makeZeroedBuffer(device, gaussians * sizeof(AdamMoments))),
	  statistics_(makeZeroedBuffer(device, gaussians * sizeof(DensityStatistics))), lags_(device.makeBuffer(sizeof(AverageLag))),
	  visibleCounts_(device.makeBuffer(kMaxBatchViews * sizeof(uint)))
{
}

void AdamOptimizer::step(GaussianModel& model, const ViewGradients& gradients, const AdamStep& s)
{
	encodeStep(model, gradients, s);
	device_->finish();
}

void AdamOptimizer::encodeStep(GaussianModel& model, const ViewGradients& gradients, const AdamStep& s)
{
	if (model.count != count_ || s.viewCount == 0 || s.viewCount > kMaxBatchViews
		|| gradients.records->size() < size_t(s.viewCount) * count_ * sizeof(SplatGradient)
		|| gradients.visibility->size() < size_t(s.viewCount) * count_ * sizeof(uint))
		throw std::invalid_argument("the step does not fit the model or its gradients");
	++steps_;
	const double correction1 = 1.0 - std::pow(double(s.beta1), steps_);
	const double correction2 = 1.0 - std::pow(double(s.beta2), steps_);
	const auto corrected = [&](float rate) { return float(rate / correction1); };
	AdamUniforms u{};
	for (uint v = 0; v < s.viewCount; ++v)
	{
		std::copy_n(s.views[v].cameraPosition, 3, u.cameraPosition[v]);
		std::copy_n(s.views[v].halfSize, 2, u.halfSize[v]);
	}
	u.beta1 = s.beta1;
	u.beta2 = s.beta2;
	u.epsilon = s.epsilon;
	u.inverseRootCorrection = float(1.0 / std::sqrt(correction2));
	u.positionStep = corrected(s.rates.position);
	u.dcStep = corrected(s.rates.dc);
	u.shRestStep = corrected(s.rates.shRest);
	u.opacityStep = corrected(s.rates.opacity);
	u.scaleStep = corrected(s.rates.scale);
	u.rotationStep = corrected(s.rates.rotation);
	u.opacityRate = s.rates.opacity;
	u.scaleRate = s.rates.scale;
	u.scaleRegularizer = s.scaleRegularizer;
	u.entropyWeight = s.entropyWeight;
	u.averageDecay = averageDecay_;
	u.gaussianCount = count_;
	u.viewCount = s.viewCount;
	u.shDegree = s.shDegree;
	u.step = steps_;
	u.collectStatistics = s.collectStatistics;

	std::memset(visibleCounts_->contents(), 0, kMaxBatchViews * sizeof(uint));
	const uint groups = groupsFor(count_, kItemGroup);
	if (s.entropyWeight != 0.0f)
		device_->dispatch(Kernel::CountVisible, &u, sizeof(u), {gradients.visibility, visibleCounts_}, groups);
	device_->dispatch(Kernel::AdamStep, &u, sizeof(u), {gradients.records, gradients.visibility, visibleCounts_, model.position, model.opacity,
		model.logScale, model.rotation, model.dc, model.shRest, moments_, statistics_, lags_}, groups);
}

void AdamOptimizer::startAveraging(float decay)
{
	lags_ = makeZeroedBuffer(*device_, count_ * sizeof(AverageLag));
	averageDecay_ = decay;
}

void AdamOptimizer::finishAveraging(GaussianModel& model)
{
	if (averageDecay_ == 0.0f)
		return;
	const AverageLag* lags = static_cast<const AverageLag*>(lags_->contents());
	float* opacity = static_cast<float*>(model.opacity->contents());
	float* logScale = static_cast<float*>(model.logScale->contents());
	for (uint i = 0; i < count_; ++i)
	{
		opacity[i] += lags[i].opacity;
		for (uint k = 0; k < 3; ++k)
			logScale[3 * i + k] += lags[i].logScale[k];
	}
	averageDecay_ = 0.0f;
}

float AdamOptimizer::opacityMeanSquare(uint i, float beta2, int iteration) const
{
	const float root = float(static_cast<const AdamMoments*>(moments_->contents())[i].opacity[1]);
	const int age = std::max(iteration - std::max(int(statistics()[i].momentStart), momentsForgotten_), 1);
	return root * root / (1.0f - std::pow(beta2, float(age)));
}

void AdamOptimizer::rearrange(const Rearrangement& r, int iteration)
{
	moments_ = ::rearrange(*device_, moments_, sizeof(AdamMoments), r, FreshItems::Zeroed);
	statistics_ = ::rearrange(*device_, statistics_, sizeof(DensityStatistics), r, FreshItems::Zeroed);
	if (averageDecay_ != 0.0f)
		lags_ = ::rearrange(*device_, lags_, sizeof(AverageLag), r, FreshItems::Zeroed);
	count_ = r.count();
	parallelFor(count_, [&](size_t i) {
		if (r.fresh[i])
			statistics()[i].momentStart = uint(iteration);
	});
}

void AdamOptimizer::restart(uint gaussians, int iteration)
{
	count_ = gaussians;
	moments_ = makeZeroedBuffer(*device_, count_ * sizeof(AdamMoments));
	statistics_ = makeZeroedBuffer(*device_, count_ * sizeof(DensityStatistics));
	momentsForgotten_ = iteration;
}

void AdamOptimizer::forgetMoments(int iteration)
{
	std::memset(moments_->contents(), 0, count_ * sizeof(AdamMoments));
	momentsForgotten_ = iteration;
}

void AdamOptimizer::restartGradientStatistics()
{
	parallelFor(count_, [&](size_t i) {
		DensityStatistics& s = statistics()[i];
		s.gradient = s.absoluteGradient = 0.0f;
		s.views = 0;
	});
}
