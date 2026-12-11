#!/usr/bin/env bash
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build_speech_bf16_cpu_sdk.sh PREFIX}")
tool_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
speech_revision=d4b53e6091d28e0f127e718aec06eaa433f407dd
ggml_revision=2e0321200c448d94b3528ff69e432125967a8430
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT

git -C "$source_dir" init -q
git -C "$source_dir" remote add origin https://github.com/nyosegawa/speech.cpp.git
git -C "$source_dir" fetch -q --depth=1 origin "$speech_revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
git -C "$source_dir" submodule update --init --recursive --depth=1
test "$(git -C "$source_dir/ggml" rev-parse HEAD)" = "$ggml_revision"
git -C "$source_dir" apply "$tool_dir/speech_asr_bf16_sdk.patch"

build=$source_dir/build
cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF \
  -DGGML_FMA=OFF -DGGML_BMI2=OFF -DGGML_F16C=ON -DGGML_BUILD_TESTS=OFF \
  -DGGML_BUILD_EXAMPLES=OFF -DGGML_BUILD_TOOLS=OFF
cmake --build "$build" --target libspeech.so --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

install -Dm644 "$source_dir/include/speech.h" "$prefix/include/speech.h"
mkdir -p "$prefix/lib"
cp -a "$build"/libspeech.so* "$prefix/lib/"
install -Dm644 "$source_dir/LICENSE" "$prefix/share/licenses/speech.cpp/LICENSE"
