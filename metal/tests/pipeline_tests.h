// The engine's behaviour on any compute device.
#pragma once
#include <random>
#include "check.h"
#include "reference.h"
#include "scenes.h"

inline GaussianSet randomGaussians(uint count, float logScale, unsigned seed, float spread = 1.0f)
{
	std::mt19937 generator(seed);
	const auto uniform = [&](float low, float high) {
		return low + (high - low) * float(generator() >> 8) / 16777216.0f;
	};
	GaussianSet set;
	for (uint i = 0; i < count; ++i)
	{
		for (float extent : {2.2f * spread, 1.6f * spread, 1.2f})
			set.position.push_back(uniform(-extent, extent));
		set.opacity.push_back(uniform(-1.5f, 1.5f));
		for (int k = 0; k < 3; ++k)
			set.logScale.push_back(logScale + uniform(-0.4f, 0.4f));
		for (int k = 0; k < 4; ++k)
			set.rotation.push_back(uniform(-1.0f, 1.0f) + (k == 0 ? 1.2f : 0.0f));
		for (int k = 0; k < 3; ++k)
			set.dc.push_back(uniform(-0.8f, 1.2f));
		for (int k = 0; k < kShRestValues; ++k)
			set.shRest.push_back(half(uniform(-0.08f, 0.08f)));
	}
	return set;
}

inline void checkImage(const char* name, const GradientEngine& engine, const ReferenceImage& expected, double tolerance)
{
	double worst = 0;
	for (uint y = 0; y < expected.height; ++y)
		for (uint x = 0; x < expected.width; ++x)
			for (int c = 0; c < 3; ++c)
				worst = std::max(worst, std::abs(double(engine.pixel(x, y)[c]) - expected.at(x, y, c)));
	CHECK_NEAR(name, worst, 0.0, tolerance);
}

inline Buffer uploadImage(ComputeDevice& device, const std::vector<uint>& image)
{
	Buffer buffer = device.makeBuffer(image.size() * sizeof(uint));
	std::copy(image.begin(), image.end(), static_cast<uint*>(buffer->contents()));
	return buffer;
}

inline const SplatGradient* gradientsOf(const GradientEngine& engine, uint slot, uint gaussians)
{
	return static_cast<const SplatGradient*>(engine.gradients().records->contents()) + slot * gaussians;
}

inline const uint* visibilityOf(const GradientEngine& engine, uint slot, uint gaussians)
{
	return static_cast<const uint*>(engine.gradients().visibility->contents()) + slot * gaussians;
}

inline void rendersLikeTheReference(ComputeDevice& device)
{
	const GaussianSet set = randomGaussians(150, -2.2f, 1);
	FrameUniforms f = testFrame(61, 45, set.count());
	f.background[0] = 0.2f;
	GradientEngine engine(device);
	const GaussianModel model = uploadGaussians(device, set);
	engine.render(model, f);
	checkImage("image", engine, referenceRender(set, f), 6e-3);
}

inline void growsThePairBuffers(ComputeDevice& device)
{
	const GaussianSet set = randomGaussians(150, -2.2f, 1);
	const FrameUniforms f = testFrame(61, 45, set.count());
	GradientEngine engine(device, 16);
	const GaussianModel model = uploadGaussians(device, set);
	engine.render(model, f);
	CHECK("more pairs than the first capacity", engine.pairCount() > 16);
	checkImage("image after growing", engine, referenceRender(set, f), 6e-3);
}

inline void sortsTilesLongerThanTheLocalSort(ComputeDevice& device)
{
	GaussianSet set = randomGaussians(2 * kLocalSortEntries + 700, -2.6f, 3, 0.15f);
	for (float& opacity : set.opacity)
		opacity -= 5.0f;
	for (uint i = 0; i < set.count(); ++i)  // red in front and blue behind, so that a wrong order shows
		for (uint c = 0; c < 3; c += 2)
			set.dc[3 * i + c] = (set.position[3 * i + 2] < 0.0f) == (c == 0) ? 1.5f : -1.5f;
	FrameUniforms f = testFrame(32, 24, set.count());
	f.minAlphaLog2 = -12.0f;
	GradientEngine engine(device);
	const GaussianModel model = uploadGaussians(device, set);
	engine.render(model, f);
	checkImage("image of deep tiles", engine, referenceRender(set, f), 2e-2);
}

// Lists around the limits of both sorting kernels, next to each other so that a stray write shows.
inline void sortsEveryTileLength(ComputeDevice& device)
{
	const std::vector<uint> lengths{0, 1, 9, kShortSortEntries - 1, kShortSortEntries, kShortSortEntries + 1, 300,
		kLocalSortEntries, kLocalSortEntries + 1, 2 * kLocalSortEntries + 700};
	std::vector<uint> starts{0};
	for (uint length : lengths)
		starts.push_back(starts.back() + length);
	std::vector<TileEntry> entries(starts.back());
	std::mt19937 generator(4);
	for (uint i = 0; i < entries.size(); ++i)
		entries[i] = TileEntry{uint(generator() % 5000), i};  // some depths are equal
	const auto upload = [&](const auto& values) {
		Buffer buffer = device.makeBuffer(values.size() * sizeof(values[0]));
		std::copy(values.begin(), values.end(), static_cast<std::decay_t<decltype(values[0])>*>(buffer->contents()));
		return buffer;
	};
	FrameUniforms f{};
	f.tilesX = uint(lengths.size());
	f.tilesY = 1;
	f.pairCapacity = starts.back();
	const Buffer sorted = upload(entries);
	for (Kernel kernel : {Kernel::SortShortTiles, Kernel::SortLongTiles})
		device.dispatch(kernel, &f, sizeof(f), {upload(starts), upload(lengths), sorted}, f.tilesX);
	device.finish();
	const TileEntry* result = static_cast<const TileEntry*>(sorted->contents());
	const auto before = [](const TileEntry& a, const TileEntry& b) {
		return a.depthKey != b.depthKey ? a.depthKey < b.depthKey : a.pair < b.pair;
	};
	for (size_t tile = 0; tile < lengths.size(); ++tile)
	{
		std::sort(entries.begin() + starts[tile], entries.begin() + starts[tile + 1], before);
		CHECK("the tile is sorted", std::equal(entries.begin() + starts[tile], entries.begin() + starts[tile + 1],
			result + starts[tile], [](const TileEntry& a, const TileEntry& b) {
				return a.depthKey == b.depthKey && a.pair == b.pair;
			}));
	}
}

// The gradients of a batch do not depend on whether each view was waited for, nor on buffers that had to grow.
inline void differentiatesABatchAtOnce(ComputeDevice& device)
{
	const GaussianSet set = randomGaussians(150, -2.2f, 1);
	const GaussianModel model = uploadGaussians(device, set);
	FrameUniforms frames[2] = {testFrame(61, 45, set.count()), testFrame(40, 30, set.count())};
	const Buffer target = uploadImage(device, std::vector<uint>(61 * 45, 0x00806040u));
	frames[0].lambdaL2 = frames[1].lambdaL2 = 1.0f;
	GradientEngine single(device), batch(device, 16);
	uint attempts = 0;
	do
	{
		for (uint v = 0; v < 2; ++v)
			batch.encodeView(model, frames[v], target, v);
		++attempts;
	} while (!batch.settle());
	CHECK("the buffers grew once", attempts == 2);
	double largest = 0;
	for (uint v = 0; v < 2; ++v)
	{
		single.renderAndDifferentiate(model, frames[v], target, v);
		for (uint i = 0; i < set.count(); ++i)
		{
			const SplatGradient &a = gradientsOf(batch, v, set.count())[i], &b = gradientsOf(single, v, set.count())[i];
			CHECK("the same visibility", visibilityOf(batch, v, set.count())[i] == visibilityOf(single, v, set.count())[i]);
			CHECK_NEAR("the same opacity gradient", a.opacity, b.opacity, 1e-7);
			CHECK_NEAR("the same position gradient", a.position[0], b.position[0], 1e-7);
			largest = std::max(largest, std::abs(double(b.position[0])));
		}
	}
	CHECK("gradients are not all zero", largest > 1e-5);
}

inline void leavesOutUnneededStatistics(ComputeDevice& device)
{
	const GaussianSet set = randomGaussians(150, -2.2f, 1);
	const GaussianModel model = uploadGaussians(device, set);
	FrameUniforms f = testFrame(61, 45, set.count());
	f.lambdaL2 = 1.0f;
	const Buffer target = uploadImage(device, std::vector<uint>(61 * 45, 0x00806040u));
	GradientEngine engine(device);
	engine.renderAndDifferentiate(model, f, target, 0);
	f.collectStatistics = 0;
	engine.renderAndDifferentiate(model, f, target, 1);
	double statistics = 0;
	uint nearFront = 0;
	for (uint i = 0; i < set.count(); ++i)
	{
		nearFront += visibilityOf(engine, 0, set.count())[i] & kNearFront;
		if (visibilityOf(engine, 0, set.count())[i] == 0)
			continue;  // it has no gradients
		const SplatGradient &with = gradientsOf(engine, 0, set.count())[i], &without = gradientsOf(engine, 1, set.count())[i];
		statistics += with.centreAbs[0];
		CHECK("no statistics", without.centreAbs[0] == 0.0f && without.centreAbs[1] == 0.0f
			&& visibilityOf(engine, 1, set.count())[i] == kInView);
		CHECK_NEAR("the same opacity gradient", with.opacity, without.opacity, 1e-7);
		CHECK_NEAR("the same scale gradient", with.logScale[1], without.logScale[1], 1e-7);
		CHECK_NEAR("the same colour gradient", with.color[2], without.color[2], 1e-7);
	}
	CHECK("statistics when asked for", statistics > 0 && nearFront > 0);
}

inline void rendersAnEmptyView(ComputeDevice& device)
{
	GaussianSet set = randomGaussians(3, -2.0f, 5);
	for (uint i = 0; i < 3; ++i)
		set.position[3 * i + 2] = -9.0f;
	FrameUniforms f = testFrame(20, 12, 3);
	f.background[1] = 0.5f;
	f.lambdaL1 = 1.0f;
	GradientEngine engine(device);
	const GaussianModel model = uploadGaussians(device, set);
	engine.renderAndDifferentiate(model, f, uploadImage(device, std::vector<uint>(20 * 12, 0u)));
	CHECK_NEAR("background", engine.pixel(7, 7).y, 0.5, 1e-3);
	CHECK("not in view behind the camera", visibilityOf(engine, 0, 3)[1] == 0);
}

// A Gaussian out of view costs one word: its gradients stay as an earlier view left them, and nobody may read them.
inline void marksGaussiansThatLeaveTheView(ComputeDevice& device)
{
	GaussianSet set = randomGaussians(40, -2.0f, 5);
	FrameUniforms f = testFrame(61, 45, set.count());
	f.lambdaL1 = 1.0f;
	const Buffer target = uploadImage(device, std::vector<uint>(61 * 45, 0x00806040u));
	GradientEngine engine(device);
	engine.renderAndDifferentiate(uploadGaussians(device, set), f, target);
	uint seen = 0, moving = 0;
	for (uint i = 0; i < set.count(); ++i)
	{
		seen += visibilityOf(engine, 0, set.count())[i] & kInView;
		moving += gradientsOf(engine, 0, set.count())[i].position[0] != 0.0f;
	}
	CHECK("most are in view and have gradients", seen > 20 && moving > 20);
	for (uint i = 0; i < set.count(); ++i)
		set.position[3 * i + 2] = -9.0f;  // behind the camera
	engine.renderAndDifferentiate(uploadGaussians(device, set), f, target);
	seen = 0;
	for (uint i = 0; i < set.count(); ++i)
		seen += visibilityOf(engine, 0, set.count())[i];
	CHECK("none is in view any more", seen == 0);
}

inline void checkGradients(ComputeDevice& device, GaussianSet& set, const FrameUniforms& f,
	const std::vector<uint>& target, uint sliceLength = kSliceLength);

inline void gradientsMatchFiniteDifferences(ComputeDevice& device)
{
	// Wide splats and a distant cutoff keep the loss smooth, and the opacity filter close to one.
	GaussianSet set = randomGaussians(14, -0.9f, 11, 0.6f);
	FrameUniforms f = testFrame(64, 48, set.count());
	f.minAlphaLog2 = -22.0f;
	f.stopTransmittance = 1e-9f;
	f.lambdaL2 = 6.0f;
	f.lambdaDssim = 0.65f;
	f.background[2] = 0.3f;
	const GaussianSet other = randomGaussians(14, -0.9f, 12, 0.6f);
	const ReferenceImage picture = referenceRender(other, f);
	std::vector<uint> target(f.width * f.height);
	for (size_t p = 0; p < target.size(); ++p)
		for (int c = 0; c < 3; ++c)
			target[p] |= uint(std::lround(255.0 * std::clamp(picture.rgb[3 * p + c], 0.0, 1.0))) << (8 * c);
	checkGradients(device, set, f, target);
	checkGradients(device, set, f, target, 4);  // the lists of most tiles are cut
}

// Pixels hundreds of pixels from the centre have second moments beyond the range of a half.
inline void gradientsOfWideGaussiansMatch(ComputeDevice& device)
{
	GaussianSet set = randomGaussians(4, 0.3f, 21, 0.6f);
	FrameUniforms f = testFrame(640, 16, set.count());
	f.minAlphaLog2 = -22.0f;
	f.stopTransmittance = 1e-9f;
	f.lambdaL2 = 6.0f;
	checkGradients(device, set, f, std::vector<uint>(f.width * f.height, 0x00806040u));
}

inline void checkGradients(ComputeDevice& device, GaussianSet& set, const FrameUniforms& f,
	const std::vector<uint>& target, uint sliceLength)
{
	GradientEngine engine(device, 4096, sliceLength);
	const GaussianModel model = uploadGaussians(device, set);
	engine.renderAndDifferentiate(model, f, uploadImage(device, target), 2);
	const SplatGradient* gradients = gradientsOf(engine, 2, set.count());
	const auto compare = [&](const char* name, std::vector<float>& field, size_t index, double analytic, double scale) {
		const float original = field[index], step = 4e-3f;
		field[index] = original + step;
		const double above = referenceLoss(referenceRender(set, f), target, f);
		field[index] = original - step;
		const double below = referenceLoss(referenceRender(set, f), target, f);
		field[index] = original;
		const double numeric = (above - below) / (2.0 * step);
		CHECK_NEAR(name, analytic, numeric, 0.04 * std::abs(numeric) + 0.01 * scale);
	};
	const auto scaleOf = [&](auto component) {
		double sum = 0;
		for (uint i = 0; i < set.count(); ++i)
			sum += std::abs(double(component(gradients[i])));
		return sum / set.count();
	};
	CHECK("gradients are not all zero", scaleOf([](auto& g) { return g.opacity; }) > 1e-6);
	for (uint i = 0; i < set.count(); ++i)
	{
		const SplatGradient& g = gradients[i];
		for (int k = 0; k < 3; ++k)
		{
			compare("d position", set.position, 3 * i + k, g.position[k], scaleOf([k](auto& s) { return s.position[k]; }));
			compare("d scale", set.logScale, 3 * i + k, g.logScale[k], scaleOf([k](auto& s) { return s.logScale[k]; }));
			compare("d colour", set.dc, 3 * i + k, kShC0 * g.color[k], kShC0 * scaleOf([k](auto& s) { return s.color[k]; }));
		}
		for (int k = 0; k < 4; ++k)
			compare("d rotation", set.rotation, 4 * i + k, g.rotation[k], scaleOf([k](auto& s) { return s.rotation[k]; }));
		compare("d opacity", set.opacity, i, g.opacity, scaleOf([](auto& s) { return s.opacity; }));
	}
}

// Opaque Gaussians hide whole slices, faint ones let light through all of them.
inline void slicesChangeNothing(ComputeDevice& device)
{
	for (const float opacity : {-3.0f, 3.0f})
	{
		GaussianSet set = randomGaussians(1200, -2.2f, 17);
		for (float& value : set.opacity)
			value += opacity;
		FrameUniforms f = testFrame(61, 45, set.count());
		f.lambdaL2 = 6.0f;
		f.background[1] = 0.4f;
		const GaussianModel model = uploadGaussians(device, set);
		const Buffer target = uploadImage(device, std::vector<uint>(61 * 45, 0x00806040u));
		GradientEngine whole(device, 1u << 16, 1u << 30), sliced(device, 64, 50);  // the second one also has to grow
		whole.renderAndDifferentiate(model, f, target);
		sliced.renderAndDifferentiate(model, f, target);
		CHECK("lists were cut", whole.sliceCount() == 0 && sliced.sliceCount() > 20);
		double image = 0, position = 0, colour = 0, absolute = 0, largest[3] = {};
		for (uint y = 0; y < f.height; ++y)
			for (uint x = 0; x < f.width; ++x)
				image = std::max(image, double(simd_reduce_max(simd_abs(whole.pixel(x, y) - sliced.pixel(x, y)))));
		for (uint i = 0; i < set.count(); ++i)
		{
			const SplatGradient &a = gradientsOf(whole, 0, set.count())[i], &b = gradientsOf(sliced, 0, set.count())[i];
			CHECK("the same visibility", visibilityOf(whole, 0, set.count())[i] == visibilityOf(sliced, 0, set.count())[i]);
			const auto compare = [&](double& worst, double& most, double x, double y) {
				worst = std::max(worst, std::abs(x - y));
				most = std::max(most, std::abs(x));
			};
			compare(position, largest[0], a.position[1], b.position[1]);
			compare(colour, largest[1], a.color[0], b.color[0]);
			compare(absolute, largest[2], a.centreAbs[0], b.centreAbs[0]);
		}
		CHECK_NEAR("the same image", image, 0.0, 2e-3);
		CHECK_NEAR("the same position gradients", position / largest[0], 0.0, 3e-3);
		CHECK_NEAR("the same colour gradients", colour / largest[1], 0.0, 3e-3);
		CHECK_NEAR("the same absolute gradients", absolute / largest[2], 0.0, 3e-3);
	}
}

// Slices also blend what the slices before them hide, which only pays off where few tiles share the work.
inline void cutsOnlyInSmallImages(ComputeDevice& device)
{
	GaussianSet set = randomGaussians(300, -5.0f, 23, 0.02f);  // all in the middle
	const GaussianModel model = uploadGaussians(device, set);
	GradientEngine engine(device, 1u << 14, 4);
	engine.render(model, testFrame(160, 80, set.count()));
	CHECK("long lists are cut in a small image", engine.sliceCount() > 10);
	engine.render(model, testFrame(480, 240, set.count()));
	CHECK("lists stay whole in a large image", engine.sliceCount() == 0);
}

inline void runPipelineTests(ComputeDevice& device)
{
	rendersLikeTheReference(device);
	growsThePairBuffers(device);
	sortsTilesLongerThanTheLocalSort(device);
	sortsEveryTileLength(device);
	rendersAnEmptyView(device);
	marksGaussiansThatLeaveTheView(device);
	differentiatesABatchAtOnce(device);
	leavesOutUnneededStatistics(device);
	gradientsMatchFiniteDifferences(device);
	gradientsOfWideGaussiansMatch(device);
	slicesChangeNothing(device);
	cutsOnlyInSmallImages(device);
}
