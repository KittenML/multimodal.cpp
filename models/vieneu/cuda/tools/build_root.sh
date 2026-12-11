#!/usr/bin/env bash
# Root-project build with the VieNeu CUDA plugin and multimodal-server.
# usage: build_root.sh [src=.] [build=work/vcbuild]
set -euo pipefail
SRC=${1:-.}; B=${2:-work/vcbuild}
cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=CUDA -DKT2N_CUDA_ARCHS=86 \
  -DMM_MODELS="stub;vieneu" -DMM_BUILD_SERVER=ON -DMM_BUILD_TESTS=OFF > "$B.configure.log" 2>&1 || { tail -30 "$B.configure.log"; exit 1; }
cmake --build "$B" -j "${JOBS:-24}" > "$B.build.log" 2>&1 || { grep -n "error" "$B.build.log" | head -30; tail -20 "$B.build.log"; exit 1; }
ls -la "$B"/server/multimodal-server "$B"/models/vn_cli 2>/dev/null || find "$B" -name multimodal-server -o -name vn_cli | head
echo ROOT-BUILD-OK
