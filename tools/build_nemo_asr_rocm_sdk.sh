#!/usr/bin/env bash
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build_nemo_asr_rocm_sdk.sh PREFIX [GPU_ARCH]}")
arch=${2:-gfx1100}
rocm=${ROCM_PATH:-/opt/rocm}
revision=e790e463b2913cff9f989a3df224c587f14b4c5c
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT
export PATH="$rocm/bin:$PATH"
export ROCM_PATH="$rocm"

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/NVIDIA/NeMo-Speech.cpp.git "$revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
git -C "$source_dir" submodule update --init --recursive --depth=1

build="$source_dir/build"
cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_HIP_GRAPHS=ON \
  -DNEMO_SPEECH_GGML_PATCHED=OFF -DCMAKE_HIP_ARCHITECTURES="$arch" -DAMDGPU_TARGETS="$arch" \
  -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm" -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DNEMO_SPEECH_BUILD_TTS=OFF -DNEMO_SPEECH_BUILD_NMT=OFF -DNEMO_SPEECH_BUILD_GRPC=OFF \
  -DNEMO_SPEECH_BUILD_DIAR=OFF -DNEMO_SPEECH_BUILD_MIC_CAPTURE=OFF -DNEMO_SPEECH_BUILD_TESTS=OFF
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" --target nemo_speech_asr_c
install -Dm644 "$source_dir/include/nemo_speech/asr.h" "$prefix/include/nemo_speech/asr.h"
mkdir -p "$prefix/lib"
cp -a "$build"/bin/lib{nemo_speech_asr,ggml}*.so* "$prefix/lib/"
