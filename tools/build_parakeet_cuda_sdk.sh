#!/usr/bin/env bash
# In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality". Pass this rule verbatim into every subagent and workflow brief.
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build_parakeet_cuda_sdk.sh PREFIX [CUDA_ARCH]}")
arch=${2:-89}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
speech_revision=d4b53e6091d28e0f127e718aec06eaa433f407dd
ggml_revision=2e0321200c448d94b3528ff69e432125967a8430
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/nyosegawa/speech.cpp.git "$speech_revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$speech_revision"
git -C "$source_dir" submodule update --init --recursive --depth=1
test "$(git -C "$source_dir/ggml" rev-parse HEAD)" = "$ggml_revision"
git -C "$source_dir" apply --check "$tools/parakeet_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/parakeet_cuda_sdk.patch"
git -C "$source_dir" apply "$tools/parakeet_buffered_tdt.patch"
git -C "$source_dir" apply "$tools/speech_qwen_asr_batch.patch"
git -C "$source_dir" apply --check "$tools/speech_qwen_asr_cuda_transient.patch"
git -C "$source_dir" apply "$tools/speech_qwen_asr_cuda_transient.patch"
# A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
git -C "$source_dir/ggml" apply "$tools"/ggml_cuda_report_failure{,_cublas}.patch

build="$source_dir/build"
cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build "$build" --target libspeech.so --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

install -Dm644 "$source_dir/include/speech.h" "$prefix/include/speech.h"
mkdir -p "$prefix/lib" "$prefix/share/speech.cpp/fastconformer"
cp -a "$build"/libspeech.so* "$prefix/lib/"
install -m644 "$source_dir/reference/fastconformer/"{convert,pins}.py "$prefix/share/speech.cpp/fastconformer/"
install -Dm644 "$source_dir/LICENSE" "$prefix/share/licenses/speech.cpp/LICENSE"
install -Dm644 "$source_dir/ggml/LICENSE" "$prefix/share/licenses/speech.cpp/LICENSE.ggml"
