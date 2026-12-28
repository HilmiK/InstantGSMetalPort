#!/bin/zsh
# Builds the Metal port, tests it on the CPU and on the GPU, and times it. Writes only to metal/build.
set -euo pipefail
cd "${0:A:h}"
mkdir -p build
{
	make -s -j 6 check
	make -s -j 6 check-gpu
} 2>&1 | tee build/check.log
