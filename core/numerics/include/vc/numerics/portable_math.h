// Multimodal.cpp numerics kit: portable fp32 exp / sigmoid / tanh.
//
// Built only from IEEE-754 operations that every target rounds identically (+, *, fma, /, exact
// bit manipulation), so x86-64 (glibc), AArch64 (bionic, Apple libm) and a GPU twin written with
// __fmaf_rn give the SAME bits. libm expf/tanhf differ between C libraries, which would break
// cross-device byte equality of recurrent stages (LSTM gates feed 850 dependent steps in Kokoro).
// Accuracy (polynomials from Cephes expf/tanhf, Horner with fma): about 1-2 ulp; tests measure it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace vc::numerics {

inline float bits_to_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// e^x. Overflow -> +inf, underflow -> 0 (subnormal results are flushed to 0: |x| > 87.33 only).
inline float exp_f32(float x) {
  if (!(x == x)) return x;               // NaN
  if (x > 88.7228317f) return INFINITY;
  if (x < -87.3365402f) return 0.0f;
  // k = round_to_nearest_even(x / ln2) via the 1.5 * 2^23 magic constant (exact for |x/ln2| < 2^22).
  const float t = std::fma(x, 1.44269502f, 12582912.0f);
  const float kf = t - 12582912.0f;
  // r = x - k*ln2 with a two-part (Cody-Waite) ln2; ln2_hi has trailing zero bits so k*ln2_hi is exact.
  float r = std::fma(kf, -0.693359375f, x);
  r = std::fma(kf, 2.12194440e-4f, r);
  const float z = r * r;
  float p = 1.9875691500e-4f;
  p = std::fma(p, r, 1.3981999507e-3f);
  p = std::fma(p, r, 8.3334519073e-3f);
  p = std::fma(p, r, 4.1665795894e-2f);
  p = std::fma(p, r, 1.6666665459e-1f);
  p = std::fma(p, r, 5.0000001201e-1f);
  p = std::fma(p, z, r);
  p = p + 1.0f;
  const int k = int(kf);                 // in [-126, 128]
  if (k > 127) return p * 2.0f * bits_to_float(uint32_t(127 + 127) << 23);
  return p * bits_to_float(uint32_t(k + 127) << 23);
}

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + exp_f32(-x)); }

inline float tanh_f32(float x) {
  const float ax = std::fabs(x);
  float y;
  if (ax < 0.625f) {
    const float z = x * x;
    float p = -5.70498872745e-3f;
    p = std::fma(p, z, 2.06390887954e-2f);
    p = std::fma(p, z, -5.37397155531e-2f);
    p = std::fma(p, z, 1.33314422036e-1f);
    p = std::fma(p, z, -3.33332819422e-1f);
    y = std::fma(p * z, x, x);
    return y;
  }
  if (ax > 9.0f) return x > 0 ? 1.0f : -1.0f;  // 1 - 2/(e^18+1) rounds to 1 in fp32
  const float e = exp_f32(2.0f * ax);
  y = 1.0f - 2.0f / (e + 1.0f);
  return x > 0 ? y : -y;
}

}  // namespace vc::numerics
