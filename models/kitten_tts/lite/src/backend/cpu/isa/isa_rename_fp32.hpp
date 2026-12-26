// Prelude of a per-level copy of ops/fp32_gemm.cpp (see backend/cpu/x86_isa.hpp). As isa_rename.hpp does for
// ops/gemm.cpp: the headers are included first, then the public names get the level suffix, so that the declarations in
// ops_neon.hpp (included by fp32_gemm.cpp after this) and its definitions carry the suffix.
// Not include-guarded on purpose: each isa/*.cpp includes it once.
#include "engine/dev_env.hpp"
#include "engine/free_hint.hpp"
#include "../ops/work_split.hpp"
#include "../ops/profile_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#ifndef KT_ISA_SUFFIX
#error "define KT_ISA_SUFFIX before including isa_rename_fp32.hpp"
#endif
#if !defined(__x86_64__)
#error "backend/cpu/isa/fp32_gemm_x86_*.cpp are x86_64 per-level copies; do not build them for other targets"
#endif
#define KT_ISA_CAT2(a, b) a##_##b
#define KT_ISA_CAT(a, b) KT_ISA_CAT2(a, b)
#define pack_weights_f32 KT_ISA_CAT(pack_weights_f32, KT_ISA_SUFFIX)
#define free_packed_f32 KT_ISA_CAT(free_packed_f32, KT_ISA_SUFFIX)
#define packed_f32_elems KT_ISA_CAT(packed_f32_elems, KT_ISA_SUFFIX)
#define pack_merged_weights_f32 KT_ISA_CAT(pack_merged_weights_f32, KT_ISA_SUFFIX)
#define kitten_accel_sgemm_active KT_ISA_CAT(kitten_accel_sgemm_active, KT_ISA_SUFFIX)
#define sgemm_f32 KT_ISA_CAT(sgemm_f32, KT_ISA_SUFFIX)
#define gemm_fp32_vec KT_ISA_CAT(gemm_fp32_vec, KT_ISA_SUFFIX)
#define conv1d_kfused_sgemm_f32 KT_ISA_CAT(conv1d_kfused_sgemm_f32, KT_ISA_SUFFIX)
