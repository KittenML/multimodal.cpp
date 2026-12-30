#!/usr/bin/env bash
set -euo pipefail

usage="usage: build_parakeet_cuda_sdk.sh PREFIX GGML_PREFIX"
prefix=$(realpath -m "${1:?$usage}")
ggml=$(realpath "${2:?$usage}")  # the package's shared ggml: the GPU kernels are there, so none are compiled here
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
speech_revision=d4b53e6091d28e0f127e718aec06eaa433f407dd
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/nyosegawa/speech.cpp.git "$speech_revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$speech_revision"
git -C "$source_dir" apply --check "$tools/parakeet_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/parakeet_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/parakeet_buffered_tdt.patch"
git -C "$source_dir" apply "$tools/speech_qwen_asr_batch.patch"
git -C "$source_dir" apply --check "$tools/speech_qwen_asr_cuda_transient.patch"
git -C "$source_dir" apply "$tools/speech_qwen_asr_cuda_transient.patch"
git -C "$source_dir" apply "$tools/speech_qwen_asr_cuda_compact.patch"
git -C "$source_dir" apply "$tools/speech_shared_ggml.patch"

build="$source_dir/build"
cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSPEECH_INSTALLED_GGML=ON -DCMAKE_PREFIX_PATH="$ggml"
cmake --build "$build" --target libspeech.so --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

install -Dm644 "$source_dir/include/speech.h" "$prefix/include/speech.h"
mkdir -p "$prefix/lib" "$prefix/share/speech.cpp/fastconformer"
cp -a "$build"/libspeech.so* "$prefix/lib/"
install -m644 "$source_dir/reference/fastconformer/"{convert,pins}.py "$prefix/share/speech.cpp/fastconformer/"
install -Dm644 "$source_dir/LICENSE" "$prefix/share/licenses/speech.cpp/LICENSE"
