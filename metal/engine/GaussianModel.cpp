#include "GaussianModel.h"
#include <cstring>
#include <stdexcept>

namespace {

template <typename T>
Buffer upload(ComputeDevice& device, const std::vector<T>& values)
{
	Buffer buffer = device.makeBuffer(values.size() * sizeof(T));
	std::memcpy(buffer->contents(), values.data(), values.size() * sizeof(T));
	return buffer;
}

template <typename T>
std::vector<T> download(const Buffer& buffer, size_t count)
{
	const T* values = static_cast<const T*>(buffer->contents());
	return {values, values + count};
}

}

GaussianModel uploadGaussians(ComputeDevice& device, const GaussianSet& set)
{
	const size_t n = set.count();
	if (n == 0 || set.position.size() != 3 * n || set.logScale.size() != 3 * n || set.rotation.size() != 4 * n
		|| set.dc.size() != 3 * n || set.shRest.size() != kShRestValues * n)
		throw std::invalid_argument("every Gaussian field must cover the same, non-zero number of Gaussians");
	return {set.count(), upload(device, set.position), upload(device, set.opacity), upload(device, set.logScale),
		upload(device, set.rotation), upload(device, set.dc), upload(device, set.shRest)};
}

GaussianSet downloadGaussians(const GaussianModel& m)
{
	const size_t n = m.count;
	return {download<float>(m.position, 3 * n), download<float>(m.opacity, n), download<float>(m.logScale, 3 * n),
		download<float>(m.rotation, 4 * n), download<float>(m.dc, 3 * n), download<half>(m.shRest, kShRestValues * n)};
}
