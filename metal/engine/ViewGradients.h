// The gradients of a batch of views by every Gaussian.
#pragma once
#include "ComputeDevice.h"

struct ViewGradients
{
	Buffer records;     // one SplatGradient per Gaussian for the first view, then for the next
	Buffer visibility;  // one word of kInView and kNearFront each, in the same order
};
