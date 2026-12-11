#!/usr/bin/env bash
# Stand-alone build of the Kokoro CUDA forward (libkokoro_cuda.so, kk_* C API in kokoro_cuda.h) for the Python
# parity/bench tools (tools/kokoro_vc.py). The plugin itself builds in the root CMake tree (backend.cmake).
# Rented device/build host only.   usage: build_host.sh [outdir]   (env KC_ARCH, default 86)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-$root/build-kokoro-cuda}
VCK=$root/kernels/gpu
ARCH=${KC_ARCH:-86}
mkdir -p "$out/obj"
NV="nvcc -O3 -std=c++17 -gencode arch=compute_${ARCH},code=sm_${ARCH} -Xcompiler -fPIC --ftz=false --prec-div=true --prec-sqrt=true -lineinfo"
# vck exactly as kernels/gpu/CMakeLists.txt: no FMA contraction beyond explicit fmaf (batch-invariant bytes)
for f in conv/vck_conv1d.cu rnn/vck_lstm.cu norm/vck_norm.cu; do
  $NV -fmad=false -I"$VCK/include" -c "$VCK/$f" -o "$out/obj/$(basename "$f" .cu).o" &
done
$NV -I"$VCK/include" -c "$here/kokoro_cuda.cu" -o "$out/obj/kokoro_cuda.o" -Xptxas -warn-spills &
wait
$NV -shared -o "$out/libkokoro_cuda.so" "$out"/obj/*.o -lcublas
echo "built $out/libkokoro_cuda.so"
