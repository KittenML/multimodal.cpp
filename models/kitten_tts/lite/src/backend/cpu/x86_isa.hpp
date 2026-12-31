#pragma once
// Run-time instruction-set level on x86_64.
//
// The release packages are built for AVX2 + FMA. On CPUs with AVX-512 (F/BW/VL/DQ) and VNNI (Zen 4 and later, Ice
// Lake and later, Cascade Lake, Sapphire Rapids) the GEMM kernels run from a second copy built for those sets:
//   int8  ops/gemm.cpp       (backend/cpu/isa/gemm_int8_x86_avx512.cpp): without VNNI a signed x signed int8 dot
//                            product is done by widening to int16 and vpmaddwd, about 4x more instructions than vpdpbusd
//   fp32  ops/fp32_gemm.cpp  (backend/cpu/isa/fp32_gemm_x86_avx512.cpp): 16 floats per register instead of 8
// Their names are suffixed _avx512 (the AVX2 copies _avx2) and the plain names call the one for this CPU. Everything
// else in the engine stays the AVX2 build.
//
// The two copies pack weights differently (8 output channels per block on AVX2, 16 on AVX-512), so the level is one per
// process. KITTEN_X86_ISA=avx2 forces the AVX2 level (for tests); the variable never raises the level above what the
// CPU reports.
//
// Compiled only in the x86_64 dispatch build (CMake ENABLE_X86_ISA_DISPATCH, which defines
// KT_X86_ISA_DISPATCH_BUILD). Builds compiled for AVX-512 themselves (-march=native) keep one kernel set.
#if defined(KT_X86_ISA_DISPATCH_BUILD) && defined(__x86_64__) && !defined(__AVX512BW__) && !defined(KT_ISA_SUFFIX)
#define KT_X86_ISA_DISPATCH 1
#endif

enum KtX86Isa { KT_X86_AVX2 = 0, KT_X86_AVX512_VNNI = 1 };

// The CPU (and the OS) support AVX-512 F/BW/VL/DQ and VNNI. Cached.
bool kt_x86_avx512_vnni_hw();
// Level this process runs: weights are packed for it and its kernels read them.
int kt_x86_level();
const char* kt_x86_isa_name(int isa);
