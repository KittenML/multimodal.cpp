#!/usr/bin/env bash
# Standalone build of the IndicConformer CUDA engine as libmm_indic.so for the lane's ctypes parity tools
# (models/indic/cuda/python). The production build is the root CMake project (MM_MODELS=indic, MM_GPU=CUDA), which
# links the same mm_indic.cu into libmultimodal. Run on a rented host, never on the laptop.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/build}"
mkdir -p "$out"
nvcc -O3 -std=c++17 -arch=sm_86 -lineinfo --ftz=false --prec-div=true --prec-sqrt=true -shared -Xcompiler -fPIC \
  -o "$out/libmm_indic.so" "$here/mm_indic.cu" -lcublasLt -lcublas -lcufft
sha256sum "$out/libmm_indic.so"
