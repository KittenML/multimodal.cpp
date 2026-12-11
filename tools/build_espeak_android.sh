#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf '%s\n' 'usage: build_espeak_android.sh PREFIX' >&2
    exit 2
fi
ndk=${ANDROID_NDK:?set ANDROID_NDK to the Android NDK root}
mkdir -p "$1"
prefix=$(cd "$1" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/multimodal-espeak.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
source="$scratch/source"

git init -q "$source"
git -C "$source" fetch -q --depth=1 https://github.com/espeak-ng/espeak-ng.git 4870adfa25b1a32b4361592f1be8a40337c58d6c
git -C "$source" checkout --quiet --detach FETCH_HEAD
options=(-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DUSE_ASYNC=OFF -DUSE_LIBSONIC=OFF
    -DUSE_LIBPCAUDIO=OFF -DUSE_MBROLA=OFF -DUSE_SPEECHPLAYER=OFF -DESPEAK_BUILD_MANPAGES=OFF)

cmake -S "$source" -B "$scratch/host" -G Ninja "${options[@]}" -DBUILD_SHARED_LIBS=OFF
cmake --build "$scratch/host" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" --target data
cmake -S "$source" -B "$scratch/android" -G Ninja "${options[@]}" -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON
cmake --build "$scratch/android" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" --target espeak-ng

test -f "$scratch/host/espeak-ng-data/phontab"
mkdir -p "$prefix/lib"
cp -L "$scratch/android/src/libespeak-ng/libespeak-ng.so" "$prefix/lib/libespeak-ng.so"
cp -R "$scratch/host/espeak-ng-data" "$prefix/"
cp "$source/COPYING" "$prefix/COPYING"
