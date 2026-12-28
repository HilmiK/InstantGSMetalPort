# make library   what train.py uses
# make check     every test that needs no GPU
# make check-gpu the same tests on the GPU, then timings
CXXFLAGS := -std=c++20 -O2 -Wall -Wno-unknown-attributes -fPIC -MMD -MP
FRAMEWORKS := -framework Metal -framework Foundation
ENGINE := $(patsubst engine/%.cpp,build/%.o,$(wildcard engine/*.cpp))
METAL := build/MetalDevice.o build/SplattingSource.o
EMULATOR := build/EmulatedDevice.o
SHADERS := shared/SplatTypes.h shared/SplatMath.h shared/TileSort.h kernels/Splatting.metal \
	shared/AdamMath.h kernels/Optimizer.metal kernels/Frequency.metal
CPU_TESTS := splat_math_tests adam_math_tests emulated_pipeline_tests emulated_training_tests emulated_trainer_tests

library: build/libinstantgs.dylib
check: $(CPU_TESTS:%=run-%) run-python
check-gpu: build/metal_pipeline_tests
	build/metal_pipeline_tests
.PHONY: library check check-gpu run-python $(CPU_TESTS:%=run-%)
.SECONDARY:

$(CPU_TESTS:%=run-%): run-%: build/%
	@$<
run-python: build/libinstantgs_emulated.dylib
	@python3 tests/train_command_tests.py

build/libinstantgs.dylib: $(ENGINE) $(METAL)
	clang++ -dynamiclib $^ $(FRAMEWORKS) -o $@
build/libinstantgs_emulated.dylib: $(ENGINE) $(EMULATOR) build/emulated_metal_device.o
	clang++ -dynamiclib $^ -o $@
build/metal_pipeline_tests: build/metal_pipeline_tests.o $(ENGINE) $(METAL)
	clang++ $^ $(FRAMEWORKS) -o $@
build/%_tests: build/%_tests.o $(ENGINE) $(EMULATOR) build/emulated_metal_device.o
	clang++ $^ -o $@

build/%.o: engine/%.cpp | build
	clang++ $(CXXFLAGS) -c $< -o $@
build/%.o: engine/%.mm | build
	clang++ $(CXXFLAGS) -fobjc-arc -c $< -o $@
build/%.o: tests/%.cpp | build
	clang++ $(CXXFLAGS) -c $< -o $@
build/%.o: tests/%.mm | build
	clang++ $(CXXFLAGS) -fobjc-arc -c $< -o $@
build/SplattingSource.o: build/SplattingSource.cpp
	clang++ $(CXXFLAGS) -c $< -o $@
build/SplattingSource.cpp: $(SHADERS) | build
	@{ echo 'extern const char* const kSplattingSource;'; echo 'const char* const kSplattingSource = R"METAL('; \
		cat $(SHADERS) | grep -v -e '^#pragma once' -e '^#include "'; echo ')METAL";'; } > $@
build:
	mkdir -p build

-include $(wildcard build/*.d)
