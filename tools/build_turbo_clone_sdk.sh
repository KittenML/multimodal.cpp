#!/usr/bin/env bash
set -euo pipefail

usage='usage: build_turbo_clone_sdk.sh PREFIX ONNXRUNTIME_ROOT'
if [[ $# -ne 2 ]]; then
  printf '%s\n' "$usage" >&2
  exit 2
fi
destination=$1
ort_root=$(cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/multimodal-turbo-clone.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

revision=1a9a4fc00a6caa8c8bb9bee533225f40661e4220
source="$scratch/chatterboxcpp"
git init -q "$source"
git -C "$source" -c http.version=HTTP/1.1 fetch --quiet --depth=1 https://github.com/birdup000/chatterboxcpp.git "$revision"
test "$(git -C "$source" rev-parse FETCH_HEAD)" = "$revision"
git -C "$source" checkout --quiet --detach FETCH_HEAD
git -C "$source" apply "$root/chatterboxcpp_explicit_device.patch"

mkdir -p "$destination"
prefix=$(cd "$destination" && pwd)
cmake -S "$source" -B "$scratch/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DCHATTERBOXCPP_WITH_ONNXRUNTIME=ON -DCHATTERBOXCPP_BUILD_EXAMPLES=OFF -DCHATTERBOXCPP_BUILD_TESTS=OFF \
  "-DONNXRUNTIME_ROOT=$ort_root" "-DCMAKE_INSTALL_PREFIX=$prefix"
cmake --build "$scratch/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cmake --install "$scratch/build"
