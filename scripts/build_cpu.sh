#!/usr/bin/env bash
# CPU-only build + tests (no CUDA toolchain required).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${PD_BUILD_DIR:-${ROOT}/build/cpu}"
JOBS="${PD_JOBS:-8}"

cmake -S "${ROOT}" -B "${BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DPD_BUILD_CUDA=OFF
cmake --build "${BUILD}" -j "${JOBS}"
ctest --test-dir "${BUILD}" --output-on-failure
