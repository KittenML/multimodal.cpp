#!/usr/bin/env bash
# CUDA build of the same source through kk_gpu.h (parity checks on NVIDIA; device host only).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../build-cuda}
mkdir -p "$out"
nvcc -x cu -O3 -std=c++17 -arch=${KK_SM:-sm_86} -Xcompiler -fPIC -shared "$here/kokoro_hip.cpp" -lcublas -o "$out/libkokoro_hip.so"
echo "built $out/libkokoro_hip.so"
