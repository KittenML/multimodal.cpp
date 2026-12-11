#!/usr/bin/env bash
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build_qwen_asr_rocm_sdk.sh PREFIX [GPU_ARCH]}")
arch=${2:-gfx1100}
rocm=${ROCM_PATH:-/opt/rocm}
revision=924694251d9e0f18e5d86bbd06aa3ab5f870002d
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
direct_weights=${MM_QWEN_ROCM_DIRECT_WEIGHTS:-0}
if [[ "$direct_weights" != 0 && "$direct_weights" != 1 ]]; then
  printf '%s\n' 'MM_QWEN_ROCM_DIRECT_WEIGHTS must be 0 or 1' >&2
  exit 2
fi
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT
export PATH="$rocm/bin:$PATH"

git -C "$source_dir" init -q
git -C "$source_dir" fetch -q --depth=1 https://github.com/antirez/qwen-asr.git "$revision"
git -C "$source_dir" checkout -q --detach FETCH_HEAD
git -C "$source_dir" apply "$script_dir/qwen_asr_rocm_live_cancel.patch"
defines=
if [[ "$direct_weights" == 1 ]]; then
  git -C "$source_dir" apply "$script_dir/qwen_asr_rocm_direct_weights.patch"
  defines=-DMM_QWEN_ROCM_DIRECT_WEIGHTS
fi
cd "$source_dir"
make -j"${CMAKE_BUILD_PARALLEL_LEVEL:-2}" rocm GPU_ARCH="$arch" \
  ROCM_CFLAGS="-Wall -Wextra -O3 -march=x86-64-v3 -fPIC $defines" \
  HIPFLAGS="-O3 -std=c++17 -fPIC $defines"

read -ra sources <<< "$(sed -n 's/^SRCS = //p' Makefile)"
objects=()
for source in "${sources[@]}"; do
  objects+=("build/rocm/$arch/${source%.c}.o")
done
"$rocm/bin/hipcc" --offload-arch="$arch" -shared -o libqwen_asr_rocm.so \
  "${objects[@]}" "build/rocm/$arch/qwen_asr_rocm.o" \
  -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" -lrocblas -lm -lpthread
install -Dm644 qwen_asr.h "$prefix/include/qwen_asr.h"
install -Dm755 libqwen_asr_rocm.so "$prefix/lib/libqwen_asr_rocm.so"
