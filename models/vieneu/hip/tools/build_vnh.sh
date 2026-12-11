#!/usr/bin/env bash
# Standalone build of the vieneu-hip engine as libvnh.so (C test ABI: parity harness + direct bench). The plugin build
# goes through the root CMake (preset hip-gfx1100, MM_MODELS=...;vieneu); this script only speeds up iteration.
#   build_vnh.sh <repo root> <out dir> [gfx arch]
set -euo pipefail
SRC=${1:?repo root}; OUT=${2:?out dir}; ARCH=${3:-gfx1100}
mkdir -p "$OUT"
HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
FLAGS=(-O3 -std=c++20 -fPIC --offload-arch=$ARCH -fhip-fp32-correctly-rounded-divide-sqrt
       -fno-gpu-flush-denormals-to-zero -fno-fast-math -Xarch_device -ffp-contract=fast-honor-pragmas
       -Wall -Wno-unused-parameter -DVNH_EXPORT_TEST_ABI -I"$SRC/models/vieneu/hip")
pids=()
$HIPCC "${FLAGS[@]}" -c "$SRC/kernels/hip/vieneu/vn_lm.hip" -o "$OUT/vn_lm.o" & pids+=($!)
$HIPCC "${FLAGS[@]}" -c "$SRC/kernels/hip/vieneu/vn_codec.hip" -o "$OUT/vn_codec.o" & pids+=($!)
$HIPCC "${FLAGS[@]}" -x hip -c "$SRC/models/vieneu/hip/vn_engine.cc" -o "$OUT/vn_engine.o" & pids+=($!)
g++ -O2 -std=c++20 -fPIC -ffp-contract=off -Wall -c "$SRC/models/vieneu/hip/vn_pack.cc" -o "$OUT/vn_pack.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
$HIPCC -shared -fPIC --offload-arch=$ARCH "$OUT/vn_lm.o" "$OUT/vn_codec.o" "$OUT/vn_engine.o" "$OUT/vn_pack.o" \
  -o "$OUT/libvnh.so" -lpthread
sha256sum "$OUT/libvnh.so"
