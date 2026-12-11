// AVX2+FMA pieces of the LSTM recurrence.
//  * lstm_group_avx2: 64 gate rows of one 16-unit group, rows in lanes (8 ymm accumulators = 8
//    independent FMA chains). The packed weights are ONE sequential stream of 256 B per k, which the
//    L2/L3 prefetchers follow (the first layout used 8 interleaved 32 B streams and ran L3-bound at
//    ~32 GB/s per core: bi-LSTM t280 1 thread 23.9 ms vs ORT 16.8).
//  * lstm_cell8_avx2: sigmoid/tanh/cell for 8 units with exactly the scalar op sequence of
//    vc/numerics/portable_math.h (both branches computed, then blended), so bits equal cell8.
#include <cmath>
#include <cstdint>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace vc::cpu::detail {

void lstm_group_avx2(const float* w, const float* h, int H, float* out) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
  for (int k = 0; k < H; ++k) {
    const __m256 hk = _mm256_broadcast_ss(h + k);
    const float* wk = w + 64 * k;
    a0 = _mm256_fmadd_ps(_mm256_load_ps(wk + 0), hk, a0);
    a1 = _mm256_fmadd_ps(_mm256_load_ps(wk + 8), hk, a1);
    a2 = _mm256_fmadd_ps(_mm256_load_ps(wk + 16), hk, a2);
    a3 = _mm256_fmadd_ps(_mm256_load_ps(wk + 24), hk, a3);
    a4 = _mm256_fmadd_ps(_mm256_load_ps(wk + 32), hk, a4);
    a5 = _mm256_fmadd_ps(_mm256_load_ps(wk + 40), hk, a5);
    a6 = _mm256_fmadd_ps(_mm256_load_ps(wk + 48), hk, a6);
    a7 = _mm256_fmadd_ps(_mm256_load_ps(wk + 56), hk, a7);
  }
  _mm256_store_ps(out + 0, a0); _mm256_store_ps(out + 8, a1); _mm256_store_ps(out + 16, a2);
  _mm256_store_ps(out + 24, a3); _mm256_store_ps(out + 32, a4); _mm256_store_ps(out + 40, a5);
  _mm256_store_ps(out + 48, a6); _mm256_store_ps(out + 56, a7);
}

namespace {
inline __m256 c8(float v) { return _mm256_set1_ps(v); }

// == vc::numerics::exp_f32, lane-wise.
inline __m256 exp8(__m256 x) {
  const __m256 t = _mm256_fmadd_ps(x, c8(1.44269502f), c8(12582912.0f));
  const __m256 kf = _mm256_sub_ps(t, c8(12582912.0f));
  __m256 r = _mm256_fmadd_ps(kf, c8(-0.693359375f), x);
  r = _mm256_fmadd_ps(kf, c8(2.12194440e-4f), r);
  const __m256 z = _mm256_mul_ps(r, r);
  __m256 p = c8(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, c8(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, c8(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, c8(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, c8(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, c8(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, z, r);
  p = _mm256_add_ps(p, c8(1.0f));
  const __m256i k = _mm256_cvttps_epi32(kf);
  const __m256i kc = _mm256_min_epi32(k, _mm256_set1_epi32(127));
  const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(kc, _mm256_set1_epi32(127)), 23));
  const __m256 normal = _mm256_mul_ps(p, scale);
  const __m256 big = _mm256_mul_ps(_mm256_mul_ps(p, c8(2.0f)), _mm256_castsi256_ps(_mm256_set1_epi32(254 << 23)));
  __m256 res = _mm256_blendv_ps(normal, big, _mm256_castsi256_ps(_mm256_cmpgt_epi32(k, _mm256_set1_epi32(127))));
  res = _mm256_blendv_ps(res, c8(0.0f), _mm256_cmp_ps(x, c8(-87.3365402f), _CMP_LT_OQ));
  res = _mm256_blendv_ps(res, c8(INFINITY), _mm256_cmp_ps(x, c8(88.7228317f), _CMP_GT_OQ));
  res = _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
  return res;
}

inline __m256 sigmoid8(__m256 x) {
  const __m256 neg = _mm256_sub_ps(_mm256_setzero_ps(), x);  // -x is exact; same as scalar unary minus
  return _mm256_div_ps(c8(1.0f), _mm256_add_ps(c8(1.0f), exp8(neg)));
}

// == vc::numerics::tanh_f32, lane-wise.
inline __m256 tanh8(__m256 x) {
  const __m256 sign_mask = c8(-0.0f);
  const __m256 ax = _mm256_andnot_ps(sign_mask, x);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 p = c8(-5.70498872745e-3f);
  p = _mm256_fmadd_ps(p, z, c8(2.06390887954e-2f));
  p = _mm256_fmadd_ps(p, z, c8(-5.37397155531e-2f));
  p = _mm256_fmadd_ps(p, z, c8(1.33314422036e-1f));
  p = _mm256_fmadd_ps(p, z, c8(-3.33332819422e-1f));
  const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
  const __m256 e = exp8(_mm256_mul_ps(c8(2.0f), ax));
  const __m256 y = _mm256_sub_ps(c8(1.0f), _mm256_div_ps(c8(2.0f), _mm256_add_ps(e, c8(1.0f))));
  const __m256 pos = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
  const __m256 big = _mm256_blendv_ps(_mm256_xor_ps(y, sign_mask), y, pos);
  const __m256 huge = _mm256_blendv_ps(c8(-1.0f), c8(1.0f), pos);
  __m256 res = _mm256_blendv_ps(big, huge, _mm256_cmp_ps(ax, c8(9.0f), _CMP_GT_OQ));
  res = _mm256_blendv_ps(res, small, _mm256_cmp_ps(ax, c8(0.625f), _CMP_LT_OQ));
  return res;
}
}  // namespace

void lstm_cell8_avx2(const float* gi, const float* gf, const float* gg, const float* go, float* c, float* h) {
  const __m256 i = sigmoid8(_mm256_loadu_ps(gi));
  const __m256 f = sigmoid8(_mm256_loadu_ps(gf));
  const __m256 g = tanh8(_mm256_loadu_ps(gg));
  const __m256 o = sigmoid8(_mm256_loadu_ps(go));
  const __m256 cn = _mm256_add_ps(_mm256_mul_ps(f, _mm256_loadu_ps(c)), _mm256_mul_ps(i, g));
  _mm256_storeu_ps(c, cn);
  _mm256_storeu_ps(h, _mm256_mul_ps(o, tanh8(cn)));
}

}  // namespace vc::cpu::detail
#else
#include <cstdlib>
namespace vc::cpu::detail {
void lstm_group_avx2(const float*, const float*, int, float*) { std::abort(); }
void lstm_cell8_avx2(const float*, const float*, const float*, const float*, float*, float*) { std::abort(); }
}  // namespace vc::cpu::detail
#endif
