#include "FrequencyMeter.h"

FrequencyMeter::FrequencyMeter(ComputeDevice& device, uint gaussians) : device_(&device) { restart(gaussians); }

void FrequencyMeter::restart(uint gaussians)
{
	statistics_ = makeZeroedBuffer(*device_, gaussians * sizeof(FrequencyStatistics));
	probes_ = makeZeroedBuffer(*device_, gaussians * sizeof(ProbeStatistics));
}

void FrequencyMeter::rearrange(const Rearrangement& r)
{
	if (!statistics_)
		return;
	statistics_ = ::rearrange(*device_, statistics_, sizeof(FrequencyStatistics), r, FreshItems::Zeroed);
	probes_ = ::rearrange(*device_, probes_, sizeof(ProbeStatistics), r, FreshItems::Zeroed);
}

void FrequencyMeter::measure(const GaussianModel& m, const GradientEngine& engine, const Buffer& detailMap,
	FrameUniforms frame, uint viewSlot, uint seed, const FrequencySettings& s)
{
	frame.gaussianCount = m.count;
	frame.viewSlot = viewSlot;
	const FrequencyUniforms u{frame, s.minOpacity, s.minGradient, s.highThreshold, s.lowThreshold, s.probeRadius, seed};
	device_->dispatch(Kernel::MeasureFrequencies, &u, sizeof(u), {m.position, m.opacity, m.logScale, m.rotation,
		engine.gradients().records, engine.pixelGradient(), detailMap, statistics_, probes_, engine.gradients().visibility},
		groupsFor(m.count, kItemGroup));
	device_->finish();
}
