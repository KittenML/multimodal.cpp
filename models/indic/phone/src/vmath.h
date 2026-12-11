// Vectorised elementwise math for the native Indic encoder, bit-identical to the scalar portable functions
// (vc/numerics/portable_math.h): the NEON path performs the same IEEE operations in the same order (vfmaq =
// single-rounding fma, vdivq = correctly rounded division, exact bit construction of 2^k), so ARM and x86 give
// the same bits. Non-ARM builds use the scalar functions directly.
#pragma once
#include <cmath>
#include <cstdint>

#include "vc/numerics/portable_math.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace indic_phone::vm {

#if defined(__aarch64__)
inline float32x4_t exp4(float32x4_t x) {
  const float32x4_t magic = vdupq_n_f32(12582912.0f);
  const float32x4_t t = vfmaq_f32(magic, x, vdupq_n_f32(1.44269502f));  // fma(x, log2e, magic)
  const float32x4_t kf = vsubq_f32(t, magic);
  float32x4_t r = vfmaq_f32(x, kf, vdupq_n_f32(-0.693359375f));
  r = vfmaq_f32(r, kf, vdupq_n_f32(2.12194440e-4f));
  const float32x4_t z = vmulq_f32(r, r);
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
  p = vfmaq_f32(r, p, z);
  p = vaddq_f32(p, vdupq_n_f32(1.0f));
  const int32x4_t k = vcvtq_s32_f32(kf);
  const int32x4_t kc = vminq_s32(vmaxq_s32(k, vdupq_n_s32(-126)), vdupq_n_s32(127));
  const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(kc, vdupq_n_s32(127)), 23));
  float32x4_t res = vmulq_f32(p, scale);
  // k == 128: p * 2 * 2^127 (same two roundings as the scalar path)
  const float32x4_t big = vmulq_f32(vmulq_f32(p, vdupq_n_f32(2.0f)), vreinterpretq_f32_u32(vdupq_n_u32(uint32_t(254) << 23)));
  res = vbslq_f32(vcgtq_s32(k, vdupq_n_s32(127)), big, res);
  res = vbslq_f32(vcgtq_f32(x, vdupq_n_f32(88.7228317f)), vdupq_n_f32(INFINITY), res);
  res = vbslq_f32(vcltq_f32(x, vdupq_n_f32(-87.3365402f)), vdupq_n_f32(0.0f), res);
  res = vbslq_f32(vceqq_f32(x, x), res, x);  // NaN passes through
  return res;
}
inline float32x4_t sigmoid4(float32x4_t x) {
  return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), exp4(vnegq_f32(x))));
}
#endif

// x[i] = x[i] * sigmoid(x[i])
inline void swish(float* x, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v = vld1q_f32(x + i);
    vst1q_f32(x + i, vmulq_f32(v, sigmoid4(v)));
  }
#endif
  for (; i < n; ++i) x[i] = x[i] * vc::numerics::sigmoid_f32(x[i]);
}
// out[i] = a[i] * sigmoid(b[i])
inline void glu(const float* a, const float* b, float* out, int64_t n) {
  int64_t i = 0;
#if defined(__aarch64__)
  for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), sigmoid4(vld1q_f32(b + i))));
#endif
  for (; i < n; ++i) out[i] = a[i] * vc::numerics::sigmoid_f32(b[i]);
}
// s[j] = exp(s[j] - m)
inline void exp_sub(float* s, int64_t n, float m) {
  int64_t i = 0;
#if defined(__aarch64__)
  const float32x4_t mv = vdupq_n_f32(m);
  for (; i + 4 <= n; i += 4) vst1q_f32(s + i, exp4(vsubq_f32(vld1q_f32(s + i), mv)));
#endif
  for (; i < n; ++i) s[i] = vc::numerics::exp_f32(s[i] - m);
}

}  // namespace indic_phone::vm
