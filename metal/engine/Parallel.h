// Runs a loop on all CPU cores.
#pragma once
#include <algorithm>
#include <cstddef>
#include <dispatch/dispatch.h>

template <typename Body>
void parallelFor(size_t count, const Body& body, size_t chunk = 4096)
{
	struct Work { const Body& body; size_t count, chunk; } work{body, count, chunk};
	dispatch_apply_f((count + chunk - 1) / chunk, DISPATCH_APPLY_AUTO, &work, [](void* context, size_t index) {
		const Work& w = *static_cast<Work*>(context);
		const size_t end = std::min(w.count, (index + 1) * w.chunk);
		for (size_t i = index * w.chunk; i < end; ++i)
			w.body(i);
	});
}
