#!/bin/bash
# Build libturbo_t3.so. usage: build.sh hip|cuda OUTDIR   (run on a GPU host, never on the laptop)
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:?hip or cuda}; out=${2:?out dir}; mkdir -p "$out"
src="$here/../../turbo_t3.cu"
if [ "$mode" = hip ]; then
  /opt/rocm/bin/hipcc -x hip -O3 -std=c++17 --offload-arch=${MM_HIP_ARCH:-gfx1100} -DMM_HIP -fPIC -shared \
    -Wno-unused-result -save-temps=obj -o "$out/libturbo_t3.so" "$src" 2> "$out/build.stderr" || { cat "$out/build.stderr"; exit 1; }
else
  nvcc -O3 -std=c++17 -arch=${MM_CUDA_ARCH:-sm_86} -Xcompiler -fPIC -shared -lineinfo -Xptxas -v \
    -o "$out/libturbo_t3.so" "$src" 2> "$out/build.stderr" || { cat "$out/build.stderr"; exit 1; }
fi
sha256sum "$out/libturbo_t3.so"
