#!/usr/bin/env bash
# Build libvcw.so on a CUDA host (never on the laptop). Usage: build.sh <fa2_root> <cutlass_root> [out_dir]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FA2=${1:?flash-attention v2.6.3 checkout}; CUTLASS=${2:?cutlass v3.5.1 checkout}; OUT=${3:-$HERE/build}
mkdir -p "$OUT"
ARCH=${VCW_ARCH:-sm_86}
COMMON="-std=c++17 -O3 -arch=$ARCH -Xcompiler -fPIC --expt-relaxed-constexpr --expt-extended-lambda"
FAI="-I$FA2/csrc/flash_attn/src -I$CUTLASS/include -I$HERE/third_party/fa2_shim"
# FA2 objects use upstream FA2's flags (it is built with fast math upstream); our kernels are not.
[ -f "$OUT/fa2_hdim64.o" ] || nvcc $COMMON $FAI --use_fast_math -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ \
  -c "$FA2/csrc/flash_attn/src/flash_fwd_hdim64_fp16_sm80.cu" -o "$OUT/fa2_hdim64.o"
[ -f "$OUT/fa2_m64.o" ] && [ "$OUT/fa2_m64.o" -nt "$HERE/fa2_m64.cu" ] || nvcc $COMMON $FAI --use_fast_math -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ \
  -c "$HERE/fa2_m64.cu" -o "$OUT/fa2_m64.o"
nvcc $COMMON $FAI --use_fast_math -c "$HERE/fa2_glue.cu" -o "$OUT/fa2_glue.o"
nvcc $COMMON -lineinfo -c "$HERE/engine.cu" -o "$OUT/engine.o"
nvcc $COMMON -lineinfo -I$CUTLASS/include -c "$HERE/gemm_gelu.cu" -o "$OUT/gemm_gelu.o"
nvcc $COMMON -lineinfo -I$CUTLASS/include -c "$HERE/decode_gemm.cu" -o "$OUT/decode_gemm.o"
nvcc -shared -arch=$ARCH -o "$OUT/libvcw.so" "$OUT/engine.o" "$OUT/gemm_gelu.o" "$OUT/decode_gemm.o" "$OUT/fa2_glue.o" "$OUT/fa2_m64.o" "$OUT/fa2_hdim64.o" -lcublasLt -lcublas
echo "built $OUT/libvcw.so"
