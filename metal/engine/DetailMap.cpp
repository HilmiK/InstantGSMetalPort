#include "DetailMap.h"
#include <algorithm>
#include <stdexcept>

namespace {

constexpr double kScales[] = {1.0, 1.5, 2.25, 3.375};  // in pixels
constexpr int kLevels = 4;
constexpr double kSupport = 4.0;  // standard deviations that a blur covers

struct Plane
{
	Plane(int width, int height) : width(width), height(height), values(size_t(width) * height) {}
	float& at(int x, int y) { return values[size_t(y) * width + x]; }
	float at(int x, int y) const { return values[size_t(y) * width + x]; }
	int width, height;
	std::vector<float> values;
};
using Planes = std::vector<Plane>;

struct Size
{
	int width, height;
};

int reflected(int x, int size)
{
	while (x < 0 || x >= size)
		x = x < 0 ? -x : 2 * size - 2 - x;
	return x;
}

Plane blurred(const Plane& in, double sigma, int radius)
{
	std::vector<float> weights(2 * radius + 1);
	double total = 0;
	for (int k = -radius; k <= radius; ++k)
		total += std::exp(-k * k / (2 * sigma * sigma));
	for (int k = -radius; k <= radius; ++k)
		weights[k + radius] = float(std::exp(-k * k / (2 * sigma * sigma)) / total);

	Plane rows(in.width, in.height), out(in.width, in.height);
	std::vector<float> padded(in.width + 2 * radius);
	for (int y = 0; y < in.height; ++y)
	{
		for (int x = -radius; x < in.width + radius; ++x)
			padded[x + radius] = in.at(reflected(x, in.width), y);
		for (int x = 0; x < in.width; ++x)
			for (int k = 0; k <= 2 * radius; ++k)
				rows.at(x, y) += weights[k] * padded[x + k];
	}
	for (int y = 0; y < in.height; ++y)
		for (int k = -radius; k <= radius; ++k)
		{
			const float* source = &rows.at(0, reflected(y + k, in.height));
			for (int x = 0; x < in.width; ++x)
				out.at(x, y) += weights[k + radius] * source[x];
		}
	return out;
}

int blurRadius(Size size, double sigma)
{
	return std::min({int(2 * kSupport * sigma + 1) | 1, (size.height - 1) * 2 - 1, (size.width - 1) * 2 - 1}) / 2;
}

float sampled(const Plane& p, Size target, int x, int y)
{
	const auto place = [](int size, int targetSize, int index) {
		return std::max(float(size) / float(targetSize) * (float(index) + 0.5f) - 0.5f, 0.0f);
	};
	const float sx = place(p.width, target.width, x), sy = place(p.height, target.height, y);
	const int x0 = std::min(int(sx), p.width - 1), y0 = std::min(int(sy), p.height - 1);
	const int x1 = std::min(x0 + 1, p.width - 1), y1 = std::min(y0 + 1, p.height - 1);
	const float right = std::min(sx - x0, 1.0f), bottom = std::min(sy - y0, 1.0f);
	return (1 - bottom) * ((1 - right) * p.at(x0, y0) + right * p.at(x1, y0))
		+ bottom * ((1 - right) * p.at(x0, y1) + right * p.at(x1, y1));
}

Plane resized(const Plane& in, Size size)
{
	Plane out(size.width, size.height);
	for (int y = 0; y < size.height; ++y)
		for (int x = 0; x < size.width; ++x)
			out.at(x, y) = sampled(in, size, x, y);
	return out;
}

// Wide blurs run on a smaller image, which the final interpolation enlarges again.
Plane shrunkAndBlurred(const Plane& in, Size full, double sigma)
{
	const int factor = std::min({int(sigma), full.height / 4, full.width / 4});
	const Size size{full.width / factor, full.height / factor};
	const double smaller = sigma / (double(full.height) / size.height);
	return blurred(resized(in, size), smaller, blurRadius(size, smaller));
}

// The length of the colour difference of two sets of planes.
Plane response(const Planes& a, const Planes& b)
{
	Plane out(a[0].width, a[0].height);
	const Size size{out.width, out.height};
	const bool same = b[0].width == out.width && b[0].height == out.height;
	for (int y = 0; y < out.height; ++y)
		for (int x = 0; x < out.width; ++x)
		{
			float sum = 0;
			for (int c = 0; c < 3; ++c)
			{
				const float d = a[c].at(x, y) - (same ? b[c].at(x, y) : sampled(b[c], size, x, y));
				sum += d * d;
			}
			out.at(x, y) = std::sqrt(sum);
		}
	return out;
}

// Sums over the colours of the products of the image slopes: xx, xy, yy.
Planes slopeProducts(const Planes& image)
{
	const int width = image[0].width, height = image[0].height;
	Planes out(3, Plane(width, height));
	for (const Plane& plane : image)
		for (int y = 0; y < height; ++y)
			for (int x = 0; x < width; ++x)
			{
				float ix = 0, iy = 0;
				for (int dy = -1; dy <= 1; ++dy)
					for (int dx = -1; dx <= 1; ++dx)
					{
						if (x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height)
							continue;
						const float v = plane.at(x + dx, y + dy);
						ix += float(dx * (dy == 0 ? 2 : 1)) * v;
						iy += float(dy * (dx == 0 ? 2 : 1)) * v;
					}
				out[0].at(x, y) += ix * ix;
				out[1].at(x, y) += ix * iy;
				out[2].at(x, y) += iy * iy;
			}
	return out;
}

}

std::vector<half> detailMap(const uint* image, uint width, uint height)
{
	if (width < 8 || height < 8)
		throw std::invalid_argument("a detail map needs an image of at least 8x8 pixels");
	const Size full{int(width), int(height)};
	constexpr double kBaseSigma = 1.0;
	constexpr int kBaseRadius = 4;
	Planes original(3, Plane(full.width, full.height)), smooth;
	for (int c = 0; c < 3; ++c)
	{
		for (size_t p = 0; p < original[c].values.size(); ++p)
			original[c].values[p] = float(image[p] >> (8 * c) & 255u) / 255.0f;
		smooth.push_back(blurred(original[c], kBaseSigma, kBaseRadius));
	}
	Planes tensor = slopeProducts(smooth);
	float largest = 0;
	for (Plane& plane : tensor)
		plane = blurred(plane, kBaseSigma, kBaseRadius);
	for (size_t p = 0; p < tensor[0].values.size(); ++p)
		largest = std::max(largest, tensor[0].values[p] + tensor[2].values[p]);
	for (Plane& plane : tensor)
		for (float& value : plane.values)
			value /= largest + 1e-6f;

	// Each level pairs the direction of the texture with the strength of a band of frequencies.
	Planes bands{response(original, smooth)}, directions[kLevels];
	for (int level = 0; level < kLevels; ++level)
	{
		for (const Plane& plane : tensor)
			directions[level].push_back(shrunkAndBlurred(plane, full, 3.0 * kScales[level]));
		if (level == 0)
			continue;
		const double sigma = std::sqrt(kScales[level] * kScales[level] - kScales[level - 1] * kScales[level - 1]);
		Planes next;
		for (const Plane& plane : smooth)
			next.push_back(level + 1 == kLevels ? shrunkAndBlurred(plane, full, sigma)
				: blurred(plane, sigma, blurRadius(full, sigma)));
		bands.push_back(shrunkAndBlurred(response(smooth, next), full, 2.0 * kScales[level]));
		smooth = std::move(next);
	}

	std::vector<half> out(size_t(width) * height);
	for (int y = 0; y < full.height; ++y)
		for (int x = 0; x < full.width; ++x)
		{
			float xx = 0, xy = 0, yy = 0, total = 0;
			for (int level = 0; level < kLevels; ++level)
			{
				const float band = sampled(bands[level], full, x, y), weight = band * band * band;
				const float a = sampled(directions[level][0], full, x, y), b = sampled(directions[level][1], full, x, y),
					c = sampled(directions[level][2], full, x, y);
				const float scale = weight / float(kScales[level] * kScales[level]) / (a + c + 1e-6f);
				xx += scale * a;
				xy += scale * b;
				yy += scale * c;
				total += weight;
			}
			total += 1e-6f;
			const float mean = 0.5f * (xx + yy) / total, product = (xx * yy - xy * xy) / (total * total);
			out[size_t(y) * width + x] = half(std::sqrt(mean + std::sqrt(std::max(mean * mean - product, 0.0f))));
		}
	return out;
}
