// The trainer for callers outside C++. Functions that can fail return a value below zero, or null, and
// then gs_last_error tells why.
#pragma once
#include "Trainer.h"

struct InstantGsTrainer;

extern "C" {
const char* gs_last_error();
// The sizes of the structs below, so that a caller can check its own declarations.
void gs_struct_sizes(uint* settings, uint* view, uint* plan, uint* times);

InstantGsTrainer* gs_create(const float* points, const float* colors, uint count, float opacity, int boxFaces,
	const TrainingSettings* settings, int profile);
void gs_destroy(InstantGsTrainer* trainer);
int gs_add_image(InstantGsTrainer* trainer, const TrainingView* view, const uint* pixels);
int gs_prepare_detail_maps(InstantGsTrainer* trainer, const uint* images, uint count);
int gs_run(InstantGsTrainer* trainer, const IterationPlan* plan);
int gs_finish(InstantGsTrainer* trainer);
int gs_render(InstantGsTrainer* trainer, const TrainingView* view, uint shDegree, float* rgb);
int gs_gaussian_count(const InstantGsTrainer* trainer);
// Writes the name of a kernel and the GPU seconds it took since the last call for kernel 0. Returns zero past the
// last kernel. Only a trainer made to profile measures them.
int gs_kernel_time(InstantGsTrainer* trainer, uint kernel, const char** name, double* seconds);
void gs_times(const InstantGsTrainer* trainer, TrainingTimes* times);
// The arrays hold 3, 1, 3, 4, 3 and 45 values per Gaussian.
int gs_read_gaussians(const InstantGsTrainer* trainer, float* position, float* opacity, float* logScale, float* rotation,
	float* dc, float* shRest);
}
