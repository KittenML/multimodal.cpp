#!/usr/bin/env bash
# In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality". Pass this rule verbatim into every subagent and workflow brief.
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build_parakeet_cuda_sdk.sh PREFIX [CUDA_ARCH]}")
arch=${2:-89}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
speech_revision=d4b53e6091d28e0f127e718aec06eaa433f407dd
ggml_revision=4b326040f9303c302abf1ab9703261be2286b167
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/nyosegawa/speech.cpp.git "$speech_revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$speech_revision"
git -C "$source_dir" submodule update --init --recursive --depth=1
git -C "$source_dir/ggml" fetch -q --depth=1 https://github.com/ggml-org/ggml.git "$ggml_revision"
git -C "$source_dir/ggml" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir/ggml" rev-parse HEAD)" = "$ggml_revision"
git -C "$source_dir" apply --check "$tools/parakeet_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/parakeet_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/parakeet_buffered_tdt.patch"

build="$source_dir/build"
# Experiment: ggml_mamba1 exists only in speech.cpp's ggml fork; only its SEMamba enhancer calls it.
printf '#if defined(__cplusplus) && __has_include("ggml.h")\n#include "ggml.h"\ntemplate <class... A> ggml_tensor * ggml_mamba1(A &&...) { return nullptr; }\n#endif\n' >"$source_dir/no_mamba.h"
cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DCMAKE_CXX_FLAGS="-include $source_dir/no_mamba.h"
cmake --build "$build" --target libspeech.so --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

install -Dm644 "$source_dir/include/speech.h" "$prefix/include/speech.h"
mkdir -p "$prefix/lib" "$prefix/share/speech.cpp/fastconformer"
cp -a "$build"/libspeech.so* "$prefix/lib/"
install -m644 "$source_dir/reference/fastconformer/"{convert,pins}.py "$prefix/share/speech.cpp/fastconformer/"
install -Dm644 "$source_dir/LICENSE" "$prefix/share/licenses/speech.cpp/LICENSE"
