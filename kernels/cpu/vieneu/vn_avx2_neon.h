// kernels/cpu/vieneu/vn_avx2_neon.h: the 8-lane AVX subset that vieneu-cpu's native MOSS codec
// (models/vieneu/cpu/codec/moss_codec.cpp) uses, implemented on NEON as two float32x4_t halves, plus vn::exp256 and
// vn::hsum256 with the same operation order as the x86 versions in vn_kernels.h. Lets the codec source compile
// unchanged for arm64 (one include switch), so x86 and arm64 run one codec implementation.
// Every lane operation maps 1:1: _mm256_fmadd_ps(a, b, c) = fused a*b + c = vfmaq_f32(c, a, b);
// _mm256_fnmadd_ps(a, b, c) = fused c - a*b = vfmsq_f32(c, a, b); floor = vrndmq; cvtt = vcvtq_s32_f32 (toward 0).
#pragma once
#if !defined(__aarch64__)
#error "vn_avx2_neon.h is the arm64 stand-in for <immintrin.h>"
#endif
#include <arm_neon.h>

#include <cmath>

typedef struct vn_m256 {
  float32x4_t lo, hi;
} __m256;

static inline __m256 _mm256_setzero_ps() { return {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)}; }
static inline __m256 _mm256_set1_ps(float v) { return {vdupq_n_f32(v), vdupq_n_f32(v)}; }
static inline __m256 _mm256_broadcast_ss(const float* p) { return _mm256_set1_ps(*p); }
static inline __m256 _mm256_loadu_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
static inline void _mm256_storeu_ps(float* p, __m256 v) { vst1q_f32(p, v.lo); vst1q_f32(p + 4, v.hi); }
static inline __m256 _mm256_add_ps(__m256 a, __m256 b) { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_sub_ps(__m256 a, __m256 b) { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_mul_ps(__m256 a, __m256 b) { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_div_ps(__m256 a, __m256 b) { return {vdivq_f32(a.lo, b.lo), vdivq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_min_ps(__m256 a, __m256 b) { return {vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_max_ps(__m256 a, __m256 b) { return {vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
  return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}
static inline __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
  return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)};
}
static inline __m256 _mm256_floor_ps(__m256 a) { return {vrndmq_f32(a.lo), vrndmq_f32(a.hi)}; }

namespace vn {

// = vn_kernels.h exp256 (Cephes polynomial, ln2 range reduction), same op order
static inline __m256 exp256(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f), lo = _mm256_set1_ps(-88.3762626647949f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
  fx = _mm256_floor_ps(fx);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
  const int32x4_t b = vdupq_n_s32(127);
  const int32x4_t elo = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx.lo), b), 23);
  const int32x4_t ehi = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx.hi), b), 23);
  return _mm256_mul_ps(y, __m256{vreinterpretq_f32_s32(elo), vreinterpretq_f32_s32(ehi)});
}

// = vn_kernels.h hsum256: (lo + hi) lane-wise, then (t0 + t2) + (t1 + t3)
static inline float hsum256(__m256 v) {
  const float32x4_t t = vaddq_f32(v.lo, v.hi);
  const float a = vgetq_lane_f32(t, 0) + vgetq_lane_f32(t, 2);
  const float b = vgetq_lane_f32(t, 1) + vgetq_lane_f32(t, 3);
  return a + b;
}

}  // namespace vn
