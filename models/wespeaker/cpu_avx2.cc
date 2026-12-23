#include "cpu.h"

#include <immintrin.h>

#include <algorithm>
#include <type_traits>
#include <utility>

namespace mm_wespeaker {
namespace {

struct V {
  __m256 lo, hi;
};
constexpr int kTile = 6;  // 12 accumulator registers of the 16

inline V zero() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; }
inline V set(float x) { return {_mm256_set1_ps(x), _mm256_set1_ps(x)}; }
inline V load(const float* p) { return {_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8)}; }
inline V broadcast(const float* p) {
  const __m256 x = _mm256_broadcast_ss(p);
  return {x, x};
}
inline void store(float* p, V v) {
  _mm256_storeu_ps(p, v.lo);
  _mm256_storeu_ps(p + 8, v.hi);
}
inline V add(V a, V b) { return {_mm256_add_ps(a.lo, b.lo), _mm256_add_ps(a.hi, b.hi)}; }
inline V sub(V a, V b) { return {_mm256_sub_ps(a.lo, b.lo), _mm256_sub_ps(a.hi, b.hi)}; }
inline V mul(V a, V b) { return {_mm256_mul_ps(a.lo, b.lo), _mm256_mul_ps(a.hi, b.hi)}; }
inline V fma(V a, V b, V c) { return {_mm256_fmadd_ps(a.lo, b.lo, c.lo), _mm256_fmadd_ps(a.hi, b.hi, c.hi)}; }
inline V positive(V a) {
  return {_mm256_max_ps(a.lo, _mm256_setzero_ps()), _mm256_max_ps(a.hi, _mm256_setzero_ps())};
}
inline V root(V a) { return {_mm256_sqrt_ps(a.lo), _mm256_sqrt_ps(a.hi)}; }

#include "cpu_kernels.inl"

}  // namespace

const Kernels& avx2_kernels() {
  static const Kernels kernels{conv, winograd, kTile, statistics, kStep};
  return kernels;
}

}  // namespace mm_wespeaker
