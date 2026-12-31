#!/usr/bin/env bash
set -euo pipefail

usage='usage: build_kitten_asr_sdk.sh PREFIX cpu|metal|rocm|cuda|android|ios [GPU_ARCH [SHARED_GGML_PREFIX]]'
destination=${1:?$usage}
backend=${2:?$usage}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/multimodal-kasr.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

llama_pin=9048bad8d6e3a0f9f1726e238e451181c7e02613
options=(-DGGML_METAL=OFF -DGGML_HIP=OFF -DGGML_CUDA=OFF)
case "$backend" in
  cpu) ;;
  android)
    ndk=${ANDROID_NDK:?Set ANDROID_NDK to Android NDK r27c or newer}
    options+=("-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake"
              -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DANDROID_STL=c++_static
              -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON
              # The package's ARM64 baseline (packaging/runners.json, checked by the CLI): without it ggml builds for
              # plain Armv8.0 and its matrix kernels have no dot-product or FP16 instructions.
              -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16)
    ;;
  metal)
    if [[ $(uname -s) != Darwin ]]; then
      printf '%s\n' 'The KittenASR Metal SDK requires macOS.' >&2
      exit 2
    fi
    options+=(-DGGML_METAL=ON -DCMAKE_OSX_ARCHITECTURES=arm64)
    ;;
  ios)
    options+=("-DCMAKE_TOOLCHAIN_FILE=${IOS_TOOLCHAIN:?Set IOS_TOOLCHAIN to the iPhoneOS toolchain file}"
              -DGGML_METAL=ON -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16)
    ;;
  rocm)
    rocm=${ROCM_PATH:-/opt/rocm}
    export PATH="$rocm/bin:$PATH"
    options+=(-DGGML_HIP=ON "-DCMAKE_HIP_ARCHITECTURES=${3:-gfx1100}"
              "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm" "-DCMAKE_PREFIX_PATH=$rocm")
    ;;
  cuda)
    options+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${3:-86}")
    ;;
  *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac
# With a shared ggml (built with the Kitten ASR patches, tools/package_release.py) libkasr links it and carries none.
if [[ -n "${4:-}" ]]; then
  options+=(-DKASR_SYSTEM_GGML=ON "-DCMAKE_PREFIX_PATH=$4${rocm:+;$rocm}")
fi

fetch_pin() {
  local checkout=$1 repository=$2 revision=$3
  git init -q "$checkout"
  git -C "$checkout" -c http.version=HTTP/1.1 fetch --quiet --depth=1 "$repository" "$revision"
  test "$(git -C "$checkout" rev-parse FETCH_HEAD)" = "$revision"
}

# The engine is models/kitten_asr/kasr; its ggml, libllama and libmtmd come from llama.cpp at llama_pin plus
# KittenML's changes (llama.cpp.patch). KASR_LLAMA_SOURCE may name an existing checkout of llama_pin.
engine="$root/../models/kitten_asr/kasr"
llama="$scratch/llama.cpp"
if [[ -n ${KASR_LLAMA_SOURCE:-} ]]; then
  git init -q "$llama"
  git -C "$KASR_LLAMA_SOURCE" archive "$llama_pin" | tar -xf - -C "$llama"
else
  fetch_pin "$llama" https://github.com/ggml-org/llama.cpp.git "$llama_pin"
  git -C "$llama" -c core.autocrlf=false checkout --quiet --detach FETCH_HEAD
fi
git -C "$llama" apply --check "$engine/llama.cpp.patch"
git -C "$llama" apply "$engine/llama.cpp.patch"
# The architecture kernels reference types and activation packing added by the common patch.
patches=("$engine/llama-audio-groups.patch" "$engine/llama-arm-packed.patch")
# BF16 kernels for 64-bit Arm on the same ARM baseline, chosen from the CPU at run time (Linux, Android, Apple).
case "$backend" in
  cpu|android|metal|ios) patches+=("$engine/llama-arm-bf16.patch") ;;
esac
case "$backend" in
  cuda|rocm) patches+=("$engine/llama.cpp-cuda-packed.patch") ;;
  metal|ios) patches+=("$engine/llama-metal-packed.patch") ;;
esac
for patch in "${patches[@]}"; do
  git -C "$llama" apply --check "$patch"
  git -C "$llama" apply "$patch"
done
if [[ $backend == metal || $backend == ios ]]; then
  # Compile the Metal kernels a graph uses, not all of them at a first start. Made for ggml 4b32604, hence -C1.
  git -C "$llama" apply -C1 --directory=ggml "$root/ggml_metal_on_demand.patch"
  # No tensor API where it cannot take bfloat: the first iOS 26.0, whose tensor matmuls return wrong values.
  git -C "$llama" apply -C1 --directory=ggml "$root/ggml_metal_tensor_bfloat.patch"
  # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
  git -C "$llama" apply -C2 --directory=ggml "$root/ggml_metal_report_failure.patch"
  git -C "$llama" apply "$engine/llama-metal-report-failure.patch"
fi
if [[ $backend == cuda || $backend == rocm ]]; then
  # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
  git -C "$llama" apply --directory=ggml "$root"/ggml_cuda_report_failure{,_chunks,_cublas}.patch
  if [[ $backend == cuda ]]; then git -C "$llama" apply --directory=ggml "$root/ggml_cuda_report_failure_pool.patch"; fi
fi

mkdir -p "$destination"
prefix=$(cd "$destination" && pwd)
cmake -S "$engine" -B "$scratch/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      "-DKASR_LLAMA_DIR=$llama" "${options[@]}"
cmake --build "$scratch/build" --target kasr --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
if [[ -n ${KASR_TEST:-} ]]; then  # for CI: the threads of the CPU engine beside a busy program
  cmake --build "$scratch/build" --target kasr-busy-cpu-test --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
  "$scratch/build/kasr-busy-cpu-test"
fi
cmake --install "$scratch/build" --component sdk --prefix "$prefix"
if [[ "$backend" == ios ]]; then
  if [[ $(uname -s) == Darwin ]]; then
    libtool=(xcrun --sdk iphoneos libtool)
  else
    libtool=("llvm-libtool-darwin${IOS_LLVM_SUFFIX:--19}")
  fi
  llama="$scratch/build/llama.cpp"
  ggml="$llama/ggml/src"
  "${libtool[@]}" -static -o "$prefix/lib/libkasr.a" "$scratch/build/libkasr.a" \
    "$llama/src/libllama.a" "$llama/tools/mtmd/libmtmd.a" "$llama/vendor/hash/libvendor-hash.a" \
    "$ggml/libggml.a" "$ggml/libggml-base.a" "$ggml/libggml-cpu.a" "$ggml/ggml-metal/libggml-metal.a"
fi
