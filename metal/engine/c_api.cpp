#include "c_api.h"
#include <exception>
#include <string>
#include "InitialGaussians.h"
#include "MetalDevice.h"

struct InstantGsTrainer
{
	std::unique_ptr<ComputeDevice> device;
	Trainer trainer;
	std::vector<double> kernelSeconds;
};

namespace {

thread_local std::string t_error;

int guarded(const auto& body)
{
	try
	{
		return body();
	}
	catch (const std::exception& error)
	{
		t_error = error.what();
		return -1;
	}
}

}

const char* gs_last_error() { return t_error.c_str(); }

void gs_struct_sizes(uint* settings, uint* view, uint* plan, uint* times)
{
	*settings = sizeof(TrainingSettings);
	*view = sizeof(TrainingView);
	*plan = sizeof(IterationPlan);
	*times = sizeof(TrainingTimes);
}

InstantGsTrainer* gs_create(const float* points, const float* colors, uint count, float opacity, int boxFaces,
	const TrainingSettings* settings, int profile)
{
	InstantGsTrainer* result = nullptr;
	guarded([&] {
		auto device = makeMetalDevice(profile ? KernelTiming::PerKernel : KernelTiming::Off);
		Trainer trainer(*device, initialGaussians(points, colors, count, opacity, boxFaces != 0), *settings);
		result = new InstantGsTrainer{std::move(device), std::move(trainer), {}};
		return 0;
	});
	return result;
}

void gs_destroy(InstantGsTrainer* t) { delete t; }

int gs_add_image(InstantGsTrainer* t, const TrainingView* view, const uint* pixels)
{
	return guarded([&] { return int(t->trainer.addImage(*view, pixels)); });
}

int gs_prepare_detail_maps(InstantGsTrainer* t, const uint* images, uint count)
{
	return guarded([&] { return t->trainer.prepareDetailMaps({images, images + count}), 0; });
}

int gs_run(InstantGsTrainer* t, const IterationPlan* plan)
{
	return guarded([&] { return t->trainer.run(*plan), 0; });
}

int gs_finish(InstantGsTrainer* t)
{
	return guarded([&] { return t->trainer.finish(), 0; });
}

int gs_render(InstantGsTrainer* t, const TrainingView* view, uint shDegree, float* rgb)
{
	return guarded([&] { return t->trainer.render(*view, shDegree, rgb), 0; });
}

int gs_gaussian_count(const InstantGsTrainer* t) { return int(t->trainer.model().count); }

int gs_kernel_time(InstantGsTrainer* t, uint kernel, const char** name, double* seconds)
{
	if (kernel == 0)
		t->kernelSeconds = t->device->takeKernelSeconds();
	if (kernel >= t->kernelSeconds.size())
		return 0;
	*name = kernelInfo(Kernel(kernel)).name;
	*seconds = t->kernelSeconds[kernel];
	return 1;
}

void gs_times(const InstantGsTrainer* t, TrainingTimes* times) { *times = t->trainer.times(); }

int gs_read_gaussians(const InstantGsTrainer* t, float* position, float* opacity, float* logScale, float* rotation,
	float* dc, float* shRest)
{
	return guarded([&] {
		const GaussianSet set = downloadGaussians(t->trainer.model());
		std::copy(set.position.begin(), set.position.end(), position);
		std::copy(set.opacity.begin(), set.opacity.end(), opacity);
		std::copy(set.logScale.begin(), set.logScale.end(), logScale);
		std::copy(set.rotation.begin(), set.rotation.end(), rotation);
		std::copy(set.dc.begin(), set.dc.end(), dc);
		std::copy(set.shRest.begin(), set.shRest.end(), shRest);
		return 0;
	});
}
