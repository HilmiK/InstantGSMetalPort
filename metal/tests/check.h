#pragma once
#include <cmath>
#include <cstdio>

inline int g_failures = 0, g_checks = 0;

inline bool recordCheck(bool passed)
{
	++g_checks;
	g_failures += !passed;
	return !passed && g_failures <= 20;
}

#define CHECK(name, condition) \
	do { if (recordCheck(condition)) std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, name); } while (0)
#define CHECK_NEAR(name, actual, expected, tolerance) \
	do { const double a_ = (actual), e_ = (expected), t_ = (tolerance); \
		if (recordCheck(std::abs(a_ - e_) <= t_)) \
			std::printf("FAIL %s:%d %s: got %g, expected %g +- %g\n", __FILE__, __LINE__, name, a_, e_, t_); } while (0)

inline int testResult(const char* suite)
{
	std::printf("%s: %d checks, %d failed\n", suite, g_checks, g_failures);
	return g_failures != 0;
}
