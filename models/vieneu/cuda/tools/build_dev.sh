#!/usr/bin/env bash
# Dev build of the VieNeu CUDA engine + vn_cli without the full Multimodal.cpp tree (fast iteration on a GPU host).
# usage: build_dev.sh [src=.] [out=work/vnbuild]
set -euo pipefail
SRC=${1:-.}; OUT=${2:-work/vnbuild}; ARCH=${VN_ARCH:-sm_86}
mkdir -p "$OUT"
NV="nvcc -O3 -std=c++17 -arch=$ARCH -lineinfo -I$SRC/core/include -I$SRC"
$NV -c "$SRC/kernels/gpu/vieneu/vn_lm.cu" -o "$OUT/vn_lm.o" &
$NV -fmad=false -c "$SRC/kernels/gpu/vieneu/vn_codec.cu" -o "$OUT/vn_codec.o" &
CXX="g++ -O2 -std=c++17 -I/usr/local/cuda/include -I$SRC/core/include -I$SRC"
$CXX -c "$SRC/models/vieneu/cuda/vn_engine.cc" -o "$OUT/vn_engine.o" &
$CXX -c "$SRC/core/src/registry/json_lite.cc" -o "$OUT/json_lite.o" &
$CXX -c "$SRC/models/vieneu/cuda/tools/vn_cli.cc" -o "$OUT/vn_cli.o" &
$CXX -c "$SRC/models/vieneu/cuda/vn_frontend.cc" -o "$OUT/vn_frontend.o" &
$CXX -c "$SRC/models/vieneu/cuda/tools/fe_cli.cc" -o "$OUT/fe_cli.o" &
$CXX -O3 -c "$SRC/models/vieneu/cuda/vn_perth.cc" -o "$OUT/vn_perth.o" &
$CXX -c "$SRC/models/vieneu/cuda/tools/perth_cli.cc" -o "$OUT/perth_cli.o" &
wait
g++ -o "$OUT/vn_cli" "$OUT"/vn_lm.o "$OUT"/vn_codec.o "$OUT"/vn_engine.o "$OUT"/json_lite.o "$OUT"/vn_cli.o \
  -L/usr/local/cuda/lib64 -lcudart -lcublas -lpthread
g++ -o "$OUT/fe_cli" "$OUT"/fe_cli.o "$OUT"/vn_frontend.o "$OUT"/json_lite.o -ldl
g++ -o "$OUT/perth_cli" "$OUT"/perth_cli.o "$OUT"/vn_perth.o -ldl
echo BUILD-OK
