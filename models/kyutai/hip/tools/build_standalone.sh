#!/usr/bin/env bash
# Standalone build of the native engine (no Multimodal.cpp core): libkyutai_hip.so (ctypes parity tests) and kyh_cli.
# Remote only (rented XTX). Usage: bash build_standalone.sh <models/kyutai/hip dir> <out dir>
set -euo pipefail
SRC=${1:?src}; OUT=${2:?out}
mkdir -p "$OUT"
HIPCC=/opt/rocm/bin/hipcc
FLAGS="-O3 -std=c++17 -fPIC --offload-arch=gfx1100 -fno-fast-math"
$HIPCC $FLAGS -c "$SRC/kdep.hip" -o "$OUT/kdep.o" &
$HIPCC $FLAGS -c "$SRC/kyutai_engine.hip" -I"$SRC" -o "$OUT/kyutai_engine.o" &
g++ -O2 -std=c++17 -fPIC -c "$SRC/kyutai_text.cc" -I"$SRC" -o "$OUT/kyutai_text.o" &
wait
$HIPCC $FLAGS -shared -o "$OUT/libkyutai_hip.so" "$OUT/kyutai_engine.o" "$OUT/kdep.o" "$OUT/kyutai_text.o" -lsentencepiece
$HIPCC $FLAGS -o "$OUT/kyh_cli" "$SRC/tools/kyh_cli.cc" -I"$SRC" -L"$OUT" -lkyutai_hip -Wl,-rpath,"$OUT" -lpthread
echo BUILD_OK
