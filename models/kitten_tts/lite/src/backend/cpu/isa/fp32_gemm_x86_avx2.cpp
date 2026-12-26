// Per-level copy of ops/fp32_gemm.cpp: the x86_64 baseline (AVX2 + FMA), the code the release packages are built for.
// Compiled only in the x86_64 dispatch build (see backend/cpu/x86_isa.hpp).
#define KT_ISA_SUFFIX avx2
#include "isa_rename_fp32.hpp"
#include "../ops/fp32_gemm.cpp"
