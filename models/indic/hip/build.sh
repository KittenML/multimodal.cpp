#!/usr/bin/env bash
# Build libindic_hip.so (run on a host with ROCm; never on the laptop).
set -euo pipefail
cd "$(dirname "$0")"
ARCH=${HIP_ARCH:-gfx1100}
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=$ARCH -fPIC -shared -I/opt/rocm/include \
  -Wno-unused-result indic_engine.cpp -o libindic_hip.so.new -L/opt/rocm/lib -lrocblas -Wl,-rpath,/opt/rocm/lib
mv -f libindic_hip.so.new libindic_hip.so && echo built $(pwd)/libindic_hip.so
