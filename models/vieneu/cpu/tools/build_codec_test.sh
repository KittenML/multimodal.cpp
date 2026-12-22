#!/usr/bin/env bash
# Build the standalone native codec test library (rented host only).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${1:-$here/build}
mkdir -p "$out"
g++ -O3 -std=c++17 -march=znver2 -mavx2 -mfma -ffp-contract=off -fno-math-errno -fPIC -shared -pthread -DVCMC_STANDALONE \
    -Wall -Wno-unused-function -o "$out/libmm_moss_codec.so" "$here/../codec/moss_codec.cpp" "$here/../codec/moss_codec_capi.cpp" "$here/../vcpk.cc"
echo "built $out/libmm_moss_codec.so"
