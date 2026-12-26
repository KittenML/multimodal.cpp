// kernels/cpu/kyutai/avx2_neon.h: the AVX2/SSE intrinsics that the Kyutai CPU engine uses, on NEON, so that the engine
// and its kernels compile unchanged for arm64. A 256-bit vector is two 128-bit halves in the same lane order. Every
// function keeps the x86 operation per lane (fused multiply-add, min/max returning the second operand on NaN, rounding
// to nearest even), and the fixed accumulation order of the kernels is therefore the same on both architectures.
#pragma once
#if !defined(__aarch64__)
#error "avx2_neon.h is the arm64 stand-in for <immintrin.h>"
#endif
#include <arm_neon.h>

#include <cstdint>

struct __m256 {
  float32x4_t lo, hi;
};
struct __m256i {
  int32x4_t lo, hi;
};
typedef float32x4_t __m128;
typedef uint8x16_t __m128i;

#define _CMP_GT_OQ 30
#define _MM_FROUND_TO_NEAREST_INT 0x00
#define _MM_FROUND_NO_EXC 0x08

static inline __m256 _mm256_setzero_ps() { return {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)}; }
static inline __m256 _mm256_set1_ps(float v) { return {vdupq_n_f32(v), vdupq_n_f32(v)}; }
static inline __m256 _mm256_loadu_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
static inline void _mm256_storeu_ps(float* p, __m256 v) { vst1q_f32(p, v.lo); vst1q_f32(p + 4, v.hi); }
static inline __m256 _mm256_add_ps(__m256 a, __m256 b) { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_sub_ps(__m256 a, __m256 b) { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_mul_ps(__m256 a, __m256 b) { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
  return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}
static inline __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
  return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)};
}
static inline __m256 _mm256_min_ps(__m256 a, __m256 b) {
  return {vbslq_f32(vcltq_f32(a.lo, b.lo), a.lo, b.lo), vbslq_f32(vcltq_f32(a.hi, b.hi), a.hi, b.hi)};
}
static inline __m256 _mm256_max_ps(__m256 a, __m256 b) {
  return {vbslq_f32(vcgtq_f32(a.lo, b.lo), a.lo, b.lo), vbslq_f32(vcgtq_f32(a.hi, b.hi), a.hi, b.hi)};
}
static inline __m256 _mm256_round_ps(__m256 a, int) { return {vrndnq_f32(a.lo), vrndnq_f32(a.hi)}; }  // nearest only

// Comparisons give all-ones lanes; blendv and movemask read the sign bit, as on x86.
static inline __m256 _mm256_cmp_ps(__m256 a, __m256 b, int) {  // _CMP_GT_OQ only
  return {vreinterpretq_f32_u32(vcgtq_f32(a.lo, b.lo)), vreinterpretq_f32_u32(vcgtq_f32(a.hi, b.hi))};
}
static inline __m256 _mm256_blendv_ps(__m256 a, __m256 b, __m256 mask) {
  return {vbslq_f32(vcltzq_s32(vreinterpretq_s32_f32(mask.lo)), b.lo, a.lo),
          vbslq_f32(vcltzq_s32(vreinterpretq_s32_f32(mask.hi)), b.hi, a.hi)};
}
static inline int _mm256_movemask_ps(__m256 a) {
  const int32x4_t shift = {0, 1, 2, 3};
  const uint32x4_t lo = vshlq_u32(vshrq_n_u32(vreinterpretq_u32_f32(a.lo), 31), shift);
  const uint32x4_t hi = vshlq_u32(vshrq_n_u32(vreinterpretq_u32_f32(a.hi), 31), shift);
  return static_cast<int>(vaddvq_u32(lo) | (vaddvq_u32(hi) << 4));
}

static inline __m256i _mm256_set1_epi32(int v) { return {vdupq_n_s32(v), vdupq_n_s32(v)}; }
static inline __m256i _mm256_add_epi32(__m256i a, __m256i b) { return {vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi)}; }
static inline __m256i _mm256_sub_epi32(__m256i a, __m256i b) { return {vsubq_s32(a.lo, b.lo), vsubq_s32(a.hi, b.hi)}; }
static inline __m256i _mm256_and_si256(__m256i a, __m256i b) { return {vandq_s32(a.lo, b.lo), vandq_s32(a.hi, b.hi)}; }
static inline __m256i _mm256_slli_epi32(__m256i a, int n) {
  const int32x4_t s = vdupq_n_s32(n);
  return {vshlq_s32(a.lo, s), vshlq_s32(a.hi, s)};
}
static inline __m256i _mm256_srli_epi32(__m256i a, int n) {
  const int32x4_t s = vdupq_n_s32(-n);
  return {vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(a.lo), s)),
          vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(a.hi), s))};
}
static inline __m256i _mm256_cvtps_epi32(__m256 a) { return {vcvtnq_s32_f32(a.lo), vcvtnq_s32_f32(a.hi)}; }
static inline __m256 _mm256_cvtepi32_ps(__m256i a) { return {vcvtq_f32_s32(a.lo), vcvtq_f32_s32(a.hi)}; }
static inline __m256 _mm256_castsi256_ps(__m256i a) {
  return {vreinterpretq_f32_s32(a.lo), vreinterpretq_f32_s32(a.hi)};
}
// The low 8 lanes of a 128-bit integer vector, widened to 32 bits.
static inline __m256i _mm256_cvtepu16_epi32(__m128i a) {
  const uint16x8_t h = vreinterpretq_u16_u8(a);
  return {vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h))), vreinterpretq_s32_u32(vmovl_high_u16(h))};
}
static inline __m256i _mm256_cvtepi8_epi32(__m128i a) {
  const int16x8_t h = vmovl_s8(vget_low_s8(vreinterpretq_s8_u8(a)));
  return {vmovl_s16(vget_low_s16(h)), vmovl_high_s16(h)};
}
static inline __m256i _mm256_cvtepu8_epi32(__m128i a) {
  const uint16x8_t h = vmovl_u8(vget_low_u8(a));
  return {vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h))), vreinterpretq_s32_u32(vmovl_high_u16(h))};
}

static inline __m128i _mm_loadu_si128(const __m128i* p) { return vld1q_u8(reinterpret_cast<const uint8_t*>(p)); }
static inline __m128i _mm_loadl_epi64(const __m128i* p) {
  return vcombine_u8(vld1_u8(reinterpret_cast<const uint8_t*>(p)), vdup_n_u8(0));
}

static inline __m128 _mm256_castps256_ps128(__m256 a) { return a.lo; }
static inline __m128 _mm256_extractf128_ps(__m256 a, int half) { return half ? a.hi : a.lo; }
static inline __m128 _mm_add_ps(__m128 a, __m128 b) { return vaddq_f32(a, b); }
static inline __m128 _mm_add_ss(__m128 a, __m128 b) {
  return vsetq_lane_f32(vgetq_lane_f32(a, 0) + vgetq_lane_f32(b, 0), a, 0);
}
static inline __m128 _mm_movehl_ps(__m128 a, __m128 b) { return vcombine_f32(vget_high_f32(b), vget_high_f32(a)); }
static inline __m128 _mm_shuffle_ps(__m128 a, __m128 b, int imm) {
  const float r[4] = {a[imm & 3], a[(imm >> 2) & 3], b[(imm >> 4) & 3], b[(imm >> 6) & 3]};
  return vld1q_f32(r);
}
static inline float _mm_cvtss_f32(__m128 a) { return vgetq_lane_f32(a, 0); }

static inline void _mm_pause() { __asm__ __volatile__("isb"); }  // as Rust's spin hint on arm64
