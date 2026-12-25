// 16 lanes of AVX-512 for cpu_kernels.inl.
#include <immintrin.h>
#include <string.h>

namespace mm_gigaam {
namespace {

using V = __m512;
constexpr int kTileRows = 12, kTilePanels = 2;

inline V zero() { return _mm512_setzero_ps(); }
inline V spread(float x) { return _mm512_set1_ps(x); }
inline V load(const float* x) { return _mm512_loadu_ps(x); }
inline void store(float* x, V v) { _mm512_storeu_ps(x, v); }
inline V plus(V a, V b) { return _mm512_add_ps(a, b); }
inline V minus(V a, V b) { return _mm512_sub_ps(a, b); }
inline V multiply(V a, V b) { return _mm512_mul_ps(a, b); }
inline V divide(V a, V b) { return _mm512_div_ps(a, b); }
inline V multiply_add(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
inline V minimum(V a, V b) { return _mm512_min_ps(a, b); }
inline V maximum(V a, V b) { return _mm512_max_ps(a, b); }
inline V nearest(V a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline V times_two_to(V a, V n) { return _mm512_scalef_ps(a, n); }
inline float total(V a) { return _mm512_reduce_add_ps(a); }
inline float largest(V a) { return _mm512_reduce_max_ps(a); }
inline float square_root(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))); }
inline V load_f16(const uint8_t* x) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))); }
inline V load_i8(const uint8_t* x) {
  return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x))));
}
inline void load_bf16_pairs(const uint8_t* x, float* even, float* odd) {
  const __m512i pairs = _mm512_loadu_si512(x);
  store(even, _mm512_castsi512_ps(_mm512_slli_epi32(pairs, 16)));
  store(odd, _mm512_castsi512_ps(_mm512_and_si512(pairs, _mm512_set1_epi32(static_cast<int>(0xffff0000u)))));
}

}  // namespace
}  // namespace mm_gigaam
