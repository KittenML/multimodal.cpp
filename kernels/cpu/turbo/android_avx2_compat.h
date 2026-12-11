#pragma once
#if defined(__aarch64__)  // Android and macOS arm64: AVX2 bodies via SIMDe, hot tiles native NEON
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#include <simde/x86/f16c.h>
#include <arm_neon.h>

// Preserve the fused subtract used by the original FP32 epilogues.
static inline simde__m256 mm_android_fnmadd(simde__m256 a, simde__m256 b, simde__m256 c) {
    auto av = simde__m256_to_private(a), bv = simde__m256_to_private(b), cv = simde__m256_to_private(c);
    simde__m256_private result;
    for (size_t i = 0; i < 2; ++i) {
        auto low = simde__m128_to_private(av.m128[i]);
        auto high = simde__m128_to_private(bv.m128[i]);
        auto accum = simde__m128_to_private(cv.m128[i]);
        accum.neon_f32 = vfmsq_f32(accum.neon_f32, low.neon_f32, high.neon_f32);
        result.m128[i] = simde__m128_from_private(accum);
    }
    return simde__m256_from_private(result);
}
#undef _mm256_fnmadd_ps
#define _mm256_fnmadd_ps(a, b, c) mm_android_fnmadd(a, b, c)
#ifndef _MM_FROUND_NO_EXC
#define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
#endif
#undef _mm_pause
#define _mm_pause() __asm__ __volatile__("yield")
#else
#include <immintrin.h>
#endif
