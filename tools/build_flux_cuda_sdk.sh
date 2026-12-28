#!/usr/bin/env bash
# In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality". Pass this rule verbatim into every subagent and workflow brief.
# GGML SDK for FLUX on CUDA: the pinned GGML plus a Q8_0 kernel for FP32-accurate activation planes.
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build_flux_cuda_sdk.sh PREFIX [CUDA_ARCH]}")
arch=${2:-89}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ggml_revision=4b326040f9303c302abf1ab9703261be2286b167
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/ggml-org/ggml.git "$ggml_revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$ggml_revision"
git -C "$source_dir" apply --check "$tools/flux_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/flux_cuda_sdk.patch"
# A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
git -C "$source_dir" apply "$tools"/ggml_cuda_report_failure{,_chunks,_cublas}.patch

cmake -S "$source_dir" -B "$source_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  "-DCMAKE_INSTALL_PREFIX=$prefix"
cmake --build "$source_dir/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
cmake --install "$source_dir/build"
