#include "Trainer.h"
#include <chrono>
#include <stdexcept>
#include "DetailMap.h"

namespace {

// Adds the time until the end of the scope to a total.
class Stopwatch
{
public:
	explicit Stopwatch(double& total) : total_(total), start_(Clock::now()) {}
	~Stopwatch() { total_ += std::chrono::duration<double>(Clock::now() - start_).count(); }

private:
	using Clock = std::chrono::steady_clock;
	double& total_;
	Clock::time_point start_;
};

}

Trainer::Trainer(ComputeDevice& device, const GaussianSet& initial, const TrainingSettings& settings)
	: device_(device), settings_(settings),
	  scene_{uploadGaussians(device, initial), AdamOptimizer(device, initial.count()),
		  FrequencyMeter(device, initial.count())},
	  engine_(device)
{
	settings_.density.beta2 = settings.beta2;
	sortByPlace(device_, scene_);
}

uint Trainer::addImage(const TrainingView& view, const uint* pixels)
{
	const size_t bytes = size_t(view.width) * view.height * sizeof(uint);
	Image image{view, device_.makeBuffer(bytes), nullptr};
	std::memcpy(image.pixels->contents(), pixels, bytes);
	images_.push_back(std::move(image));
	return uint(images_.size() - 1);
}

void Trainer::prepareDetailMaps(const std::vector<uint>& numbers)
{
	for (uint number : numbers)
	{
		Image& image = images_.at(number);
		image.detail = device_.makeBuffer(size_t(image.view.width) * image.view.height * sizeof(half));
	}
	parallelFor(numbers.size(), [&](size_t i) {
		Image& image = images_[numbers[i]];
		const std::vector<half> map =
			detailMap(static_cast<const uint*>(image.pixels->contents()), image.view.width, image.view.height);
		std::copy(map.begin(), map.end(), static_cast<half*>(image.detail->contents()));
	}, 1);
}

FrameUniforms Trainer::frameOf(const TrainingView& v, uint shDegree) const
{
	constexpr float kMinAlphaLog2 = -8.0f, kStopTransmittance = 1.0f / 8192.0f;
	FrameUniforms f{};
	std::copy_n(v.view, 16, f.view);
	std::copy_n(v.cameraPosition, 3, f.cameraPosition);
	std::copy_n(settings_.background, 3, f.background);
	f.tanHalfFovX = v.tanHalfFovX;
	f.tanHalfFovY = v.tanHalfFovY;
	f.compactBoxMult = settings_.compactBoxMult;
	f.minAlphaLog2 = kMinAlphaLog2;
	f.stopTransmittance = kStopTransmittance;
	f.frontTransmittance = settings_.frontTransmittance;
	f.lambdaL1 = settings_.lambdaL1;
	f.lambdaL2 = settings_.lambdaL2;
	f.lambdaDssim = settings_.lambdaDssim;
	f.width = v.width;
	f.height = v.height;
	f.tilesX = groupsFor(v.width, uint(kTileWidth));
	f.tilesY = groupsFor(v.height, uint(kTileHeight));
	f.shDegree = shDegree;
	return f;
}

void Trainer::run(const IterationPlan& plan)
{
	if (plan.viewCount == 0 || plan.viewCount > kMaxBatchViews)
		throw std::invalid_argument("an iteration needs one to four views");
	if (plan.measureFrequencies)
		measureViews(plan);
	else
		differentiateViews(plan);
	moveGaussians(plan);
	if (plan.event != DensityEvent::None || plan.lastStructureEvent || plan.decayOpacity || plan.pruneFaint)
		changeDensity(plan);
	if (plan.startAveraging)
		scene_.optimizer.startAveraging(settings_.averageDecay);
}

// Also completes the optimizer step of the previous iteration, so the CPU waits for the GPU only once.
void Trainer::differentiateViews(const IterationPlan& plan)
{
	const Stopwatch watch(times_.steps);
	do
		for (uint v = 0; v < plan.viewCount; ++v)
		{
			const Image& image = images_.at(plan.images[v]);
			FrameUniforms frame = frameOf(image.view, plan.shDegree);
			frame.collectStatistics = plan.collectStatistics;
			engine_.encodeView(scene_.model, frame, image.pixels, v);
		}
	while (!engine_.settle());
}

void Trainer::measureViews(const IterationPlan& plan)
{
	const Stopwatch watch(times_.frequencies);
	for (uint v = 0; v < plan.viewCount; ++v)
	{
		const Image& image = images_.at(plan.images[v]);
		if (!image.detail)
			throw std::invalid_argument("an image that measures frequencies needs a detail map");
		FrameUniforms frame = frameOf(image.view, plan.shDegree);
		frame.collectStatistics = 1;
		engine_.renderAndDifferentiate(scene_.model, frame, image.pixels, v);
		scene_.meter.measure(scene_.model, engine_, image.detail, frame, v, plan.iteration * kMaxBatchViews + v,
			settings_.frequency);
	}
}

void Trainer::moveGaussians(const IterationPlan& plan)
{
	AdamStep step{};
	for (uint v = 0; v < plan.viewCount; ++v)
	{
		const TrainingView& view = images_[plan.images[v]].view;
		std::copy_n(view.cameraPosition, 3, step.views[v].cameraPosition);
		step.views[v].halfSize[0] = 0.5f * float(view.width);
		step.views[v].halfSize[1] = 0.5f * float(view.height);
	}
	step.viewCount = plan.viewCount;
	step.shDegree = plan.shDegree;
	step.beta1 = settings_.beta1;
	step.beta2 = settings_.beta2;
	step.epsilon = settings_.epsilon;
	step.rates = plan.rates;
	step.scaleRegularizer = plan.scaleRegularizer;
	step.entropyWeight = plan.entropyWeight;
	step.collectStatistics = plan.collectStatistics;
	scene_.optimizer.encodeStep(scene_.model, engine_.gradients(), step);
}

void Trainer::changeDensity(const IterationPlan& plan)
{
	const Stopwatch watch(times_.density);
	device_.finish();
	const int iteration = int(plan.iteration);
	if (plan.event == DensityEvent::Structure)
		densifyStructure(device_, scene_, settings_.density, iteration);
	else if (plan.event != DensityEvent::None)
		splitLongAxis(device_, scene_, settings_.density, plan.event == DensityEvent::LongAxisGatedByOpacity, iteration);
	if (plan.lastStructureEvent)
		scene_.meter.retire();
	if (plan.decayOpacity)
		decayOpacity(scene_, settings_.density, iteration);
	if (plan.pruneFaint)
		pruneFaint(device_, scene_, settings_.density);
}

void Trainer::finish()
{
	device_.finish();
	scene_.optimizer.finishAveraging(scene_.model);
}

void Trainer::render(const TrainingView& view, uint shDegree, float* rgb)
{
	engine_.render(scene_.model, frameOf(view, shDegree));
	for (uint y = 0; y < view.height; ++y)
		for (uint x = 0; x < view.width; ++x)
		{
			const float3 color = engine_.pixel(x, y);
			for (int c = 0; c < 3; ++c)
				*rgb++ = clamp(color[c], 0.0f, 1.0f);
		}
}
