// Per-level copy of ops/fp32_gemm.cpp: x86_64 with AVX-512 (F/BW/VL/DQ): 16 floats per register. Compiled with the same
// flags as gemm_int8_x86_avx512.cpp and only called when kt_x86_avx512_vnni_hw() is true (see backend/cpu/x86_isa.hpp).
#define KT_ISA_SUFFIX avx512
#include "isa_rename_fp32.hpp"
#include "../ops/fp32_gemm.cpp"
