// 16 lanes in two AVX2 registers for cpu_kernels.inl.
#include "cpu_kernels.h"

#include <immintrin.h>
#include <string.h>

namespace mm_gigaam {
namespace {

struct V {
  __m256 lo, hi;
};
constexpr int kTileRows = 6, kTilePanels = 1;

inline V zero() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; }
inline V spread(float x) { return {_mm256_set1_ps(x), _mm256_set1_ps(x)}; }
inline V load(const float* x) { return {_mm256_loadu_ps(x), _mm256_loadu_ps(x + 8)}; }
inline void store(float* x, V v) {
  _mm256_storeu_ps(x, v.lo);
  _mm256_storeu_ps(x + 8, v.hi);
}
inline V plus(V a, V b) { return {_mm256_add_ps(a.lo, b.lo), _mm256_add_ps(a.hi, b.hi)}; }
inline V minus(V a, V b) { return {_mm256_sub_ps(a.lo, b.lo), _mm256_sub_ps(a.hi, b.hi)}; }
inline V multiply(V a, V b) { return {_mm256_mul_ps(a.lo, b.lo), _mm256_mul_ps(a.hi, b.hi)}; }
inline V divide(V a, V b) { return {_mm256_div_ps(a.lo, b.lo), _mm256_div_ps(a.hi, b.hi)}; }
inline V multiply_add(V a, V b, V c) { return {_mm256_fmadd_ps(a.lo, b.lo, c.lo), _mm256_fmadd_ps(a.hi, b.hi, c.hi)}; }
inline V minimum(V a, V b) { return {_mm256_min_ps(a.lo, b.lo), _mm256_min_ps(a.hi, b.hi)}; }
inline V maximum(V a, V b) { return {_mm256_max_ps(a.lo, b.lo), _mm256_max_ps(a.hi, b.hi)}; }
inline __m256 nearest(__m256 a) { return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline V nearest(V a) { return {nearest(a.lo), nearest(a.hi)}; }
inline __m256 times_two_to(__m256 a, __m256 n) {
  const __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(a, _mm256_castsi256_ps(power));
}
inline V times_two_to(V a, V n) { return {times_two_to(a.lo, n.lo), times_two_to(a.hi, n.hi)}; }
inline float total(V a) {
  const __m256 x = _mm256_add_ps(a.lo, a.hi);
  __m128 y = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
  y = _mm_add_ps(y, _mm_movehl_ps(y, y));
  return _mm_cvtss_f32(_mm_add_ss(y, _mm_shuffle_ps(y, y, 1)));
}
inline float largest(V a) {
  const __m256 x = _mm256_max_ps(a.lo, a.hi);
  __m128 y = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
  y = _mm_max_ps(y, _mm_movehl_ps(y, y));
  return _mm_cvtss_f32(_mm_max_ss(y, _mm_shuffle_ps(y, y, 1)));
}
inline float square_root(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))); }
inline const __m128i* at(const uint8_t* x) { return reinterpret_cast<const __m128i*>(x); }
inline V load_f16(const uint8_t* x) { return {_mm256_cvtph_ps(_mm_loadu_si128(at(x))), _mm256_cvtph_ps(_mm_loadu_si128(at(x + 16)))}; }
inline V load_i8(const uint8_t* x) {
  return {_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(at(x)))),
          _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(at(x + 8))))};
}
inline void load_bf16_pairs(const uint8_t* x, float* even, float* odd) {
  for (int half = 0; half < 2; ++half) {
    const __m256i pairs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + half * 32));
    _mm256_storeu_ps(even + half * 8, _mm256_castsi256_ps(_mm256_slli_epi32(pairs, 16)));
    _mm256_storeu_ps(odd + half * 8, _mm256_castsi256_ps(_mm256_and_si256(pairs, _mm256_set1_epi32(static_cast<int>(0xffff0000u)))));
  }
}

}  // namespace
}  // namespace mm_gigaam

#include "cpu_kernels.inl"

extern const Kernels kAvx2;
const Kernels kAvx2 = kKernels;

}  // namespace mm_gigaam
