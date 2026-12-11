#!/usr/bin/env bash
# Build libkokoro_hip.so for gfx1100 (device host only).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../build}
mkdir -p "$out"
/opt/rocm/bin/hipcc -x hip -O3 -std=c++17 --offload-arch=${KK_ARCH:-gfx1100} -fPIC -shared \
  -I/opt/rocm/include "$here/kokoro_hip.cpp" -L/opt/rocm/lib -lrocblas -o "$out/libkokoro_hip.so"
echo "built $out/libkokoro_hip.so"
