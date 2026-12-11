// AVX2 vector math for FP32 epilogues (X tier).
//
// Scalar libm calls dominated the first C++ estimator: ~310M exp (attention
// softmax), ~48M erf (GELU) and ~6M mish per meanflow step, at ~10-30 ns each.
// PyTorch's CPU kernels use vectorized math (Sleef); so do we:
//  - exp256: Cephes-style range reduction x = n*ln2 + r, degree-6 polynomial,
//    max error ~1-2 ulp on [-87.3, 88.7] (inputs clamped to that range).
//  - erf256: Abramowitz-Stegun 7.1.26 with the same constants and FMA order as
//    PyTorch's Vectorized<float>::erf (vec256_float.h), abs error < 1.5e-7, so
//    GELU(erf) tracks torch's AVX2 kernel closely.
//  - mish256: x*tanh(softplus(x)) rewritten with one exp: n = e^x,
//    tanh(log(1+n)) = (n^2+2n)/(n^2+2n+2); for x > 20 returns x (as softplus
//    thresholding does).
#pragma once

#include "android_avx2_compat.h"

namespace vck::cpu::turbo {

inline __m256 exp256(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f);
  const __m256 lo = _mm256_set1_ps(-87.3365478515625f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  // r = x - fx*ln2 (two-constant Cody-Waite split)
  const __m256 c1 = _mm256_set1_ps(0.693359375f);
  const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
  __m256 r = _mm256_fnmadd_ps(fx, c1, x);
  r = _mm256_fnmadd_ps(fx, c2, r);
  __m256 y = _mm256_set1_ps(1.9875691500e-4f);
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
  const __m256 r2 = _mm256_mul_ps(r, r);
  y = _mm256_fmadd_ps(y, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  // scale by 2^n
  __m256i n = _mm256_cvtps_epi32(fx);
  n = _mm256_add_epi32(n, _mm256_set1_epi32(127));
  n = _mm256_slli_epi32(n, 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(n));
}

// Same constants/order as PyTorch Vectorized<float>::erf (AVX2), with exp256 for exp(-x^2).
inline __m256 erf256(__m256 v) {
  const __m256 neg_zero = _mm256_set1_ps(-0.f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 p = _mm256_set1_ps(0.3275911f);
  const __m256 p1 = _mm256_set1_ps(0.254829592f);
  const __m256 p2 = _mm256_set1_ps(-0.284496736f);
  const __m256 p3 = _mm256_set1_ps(1.421413741f);
  const __m256 p4 = _mm256_set1_ps(-1.453152027f);
  const __m256 p5 = _mm256_set1_ps(1.061405429f);
  const __m256 sign = _mm256_and_ps(neg_zero, v);
  const __m256 a = _mm256_xor_ps(sign, v);
  const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p, a, one));
  __m256 r = _mm256_fmadd_ps(p5, t, p4);
  r = _mm256_fmadd_ps(r, t, p3);
  r = _mm256_fmadd_ps(r, t, p2);
  r = _mm256_fmadd_ps(r, t, p1);
  const __m256 e = exp256(_mm256_xor_ps(neg_zero, _mm256_mul_ps(v, v)));
  const __m256 tmp = _mm256_mul_ps(_mm256_xor_ps(neg_zero, e), t);
  return _mm256_xor_ps(sign, _mm256_fmadd_ps(tmp, r, one));
}

// 0.5 * x * (1 + erf(x / sqrt(2)))
inline __m256 gelu_erf256(__m256 x) {
  const __m256 k = _mm256_set1_ps(0.70710678118654752440f);
  const __m256 e = erf256(_mm256_mul_ps(x, k));
  return _mm256_mul_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

inline __m256 mish256(__m256 x) {
  const __m256 n = exp256(x);
  const __m256 nn = _mm256_fmadd_ps(n, n, _mm256_add_ps(n, n));             // n^2 + 2n
  const __m256 m = _mm256_div_ps(nn, _mm256_add_ps(nn, _mm256_set1_ps(2.0f)));
  const __m256 y = _mm256_mul_ps(x, m);
  return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, _mm256_set1_ps(20.0f), _CMP_GT_OQ));
}


// sin(x), Cephes sinf-style: range-reduce by pi/4 (3-constant Cody-Waite),
// polynomial on [-pi/4, pi/4]; ~1-2 ulp for |x| < 8192 (HiFT Snake args are
// small: |alpha * x| stays well below that).
inline __m256 sin256(__m256 x) {
  const __m256 sign_mask = _mm256_set1_ps(-0.f);
  __m256 sign = _mm256_and_ps(x, sign_mask);
  x = _mm256_andnot_ps(sign_mask, x);  // |x|
  const __m256 fopi = _mm256_set1_ps(1.27323954473516f);  // 4/pi
  __m256 y = _mm256_mul_ps(x, fopi);
  __m256i j = _mm256_cvttps_epi32(y);
  j = _mm256_add_epi32(j, _mm256_set1_epi32(1));
  j = _mm256_and_si256(j, _mm256_set1_epi32(~1));
  y = _mm256_cvtepi32_ps(j);
  // swap sign if j & 4
  const __m256i swap = _mm256_slli_epi32(_mm256_and_si256(j, _mm256_set1_epi32(4)), 29);
  sign = _mm256_xor_ps(sign, _mm256_castsi256_ps(swap));
  // polynomial selector: j & 2 -> cos poly
  const __m256 polymask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(j, _mm256_set1_epi32(2)), _mm256_set1_epi32(2)));
  x = _mm256_fmadd_ps(y, _mm256_set1_ps(-0.78515625f), x);
  x = _mm256_fmadd_ps(y, _mm256_set1_ps(-2.4187564849853515625e-4f), x);
  x = _mm256_fmadd_ps(y, _mm256_set1_ps(-3.77489497744594108e-8f), x);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 c = _mm256_set1_ps(2.443315711809948e-5f);
  c = _mm256_fmadd_ps(c, z, _mm256_set1_ps(-1.388731625493765e-3f));
  c = _mm256_fmadd_ps(c, z, _mm256_set1_ps(4.166664568298827e-2f));
  c = _mm256_mul_ps(_mm256_mul_ps(c, z), z);
  c = _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), z, c);
  c = _mm256_add_ps(c, _mm256_set1_ps(1.0f));
  __m256 s = _mm256_set1_ps(-1.9515295891e-4f);
  s = _mm256_fmadd_ps(s, z, _mm256_set1_ps(8.3321608736e-3f));
  s = _mm256_fmadd_ps(s, z, _mm256_set1_ps(-1.6666654611e-1f));
  s = _mm256_mul_ps(s, z);
  s = _mm256_fmadd_ps(s, x, x);
  const __m256 r = _mm256_blendv_ps(s, c, polymask);
  return _mm256_xor_ps(r, sign);
}

}  // namespace vck::cpu::turbo
