// Renders a camera and differentiates the training loss by every Gaussian.
#pragma once
#include "GaussianModel.h"
#include "ViewGradients.h"

class GradientEngine
{
public:
	explicit GradientEngine(ComputeDevice& device, size_t initialPairCapacity = 1u << 20,
		uint sliceLength = kSliceLength);

	void render(const GaussianModel& model, const FrameUniforms& frame);
	// The target holds one RGBA8 word per pixel, red in the low byte. The gradients go to the slot of the view.
	void renderAndDifferentiate(const GaussianModel& model, const FrameUniforms& frame, const Buffer& target,
		uint viewSlot = 0);
	// The same for a batch without waiting in between: encode the views, then settle. When settle returns false the
	// buffers were too small and have grown, and all views must be encoded again.
	void encodeView(const GaussianModel& model, const FrameUniforms& frame, const Buffer& target, uint viewSlot);
	bool settle();

	float3 pixel(uint x, uint y) const;
	// Slot 0 comes first, then slot 1, and so on.
	const ViewGradients& gradients() const { return gradients_; }
	// The derivative of the loss by each pixel of the last view, times the number of values in the image.
	const Buffer& pixelGradient() const { return pixelGradient_; }
	uint pairCount() const { return pairCount_; }
	// Into how many slices the last view cut its long tile lists.
	uint sliceCount() const { return sliceCount_; }

private:
	void reserveGaussians(uint count);
	void reserveImage(const FrameUniforms& frame);
	void reservePairs(size_t pairs);
	void encodeForward(const GaussianModel& model, const FrameUniforms& frame);
	void encodeBackward(const GaussianModel& model, const FrameUniforms& frame, const Buffer& target);
	void encodeScan(const Buffer& values, const Buffer& offsets, const Buffer& blockSums, uint count);
	void clear(const Buffer& buffer, uint words);
	void encode(const GaussianModel& model, FrameUniforms frame, const Buffer* target);
	void reserve(Buffer& buffer, size_t bytes);

	ComputeDevice& device_;
	uint width_ = 0;
	size_t pairCapacity_ = 0;
	uint pairCount_ = 0, sliceCount_ = 0;
	const uint sliceLength_;
	Buffer splats_, pairCounts_, pairOffsets_, pairBlockSums_;
	ViewGradients gradients_;
	// Kept apart for each view of a batch, because the last word tells how many pairs the view has.
	Buffer tileStarts_[kMaxBatchViews];
	uint tileTotals_[kMaxBatchViews] = {};  // the tiles of each encoded view, zero for the others
	Buffer tileCounts_, tileBlockSums_, tileCursors_, depths_;
	Buffer entries_, pairSplat_, pairGradients_;
	Buffer sliceStarts_, slices_, slicePixels_, blendGroups_;
	Buffer color_, exit_, ssimTerms_, pixelGradient_;
};
