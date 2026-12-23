#include "cpu.h"

#include <immintrin.h>

#include <algorithm>
#include <type_traits>
#include <utility>

namespace mm_wespeaker {
namespace {

using V = __m512;
constexpr int kTile = 24;  // 24 accumulators of the 32 registers

inline V zero() { return _mm512_setzero_ps(); }
inline V set(float x) { return _mm512_set1_ps(x); }
inline V load(const float* p) { return _mm512_loadu_ps(p); }
inline V broadcast(const float* p) { return _mm512_set1_ps(*p); }
inline void store(float* p, V v) { _mm512_storeu_ps(p, v); }
inline V add(V a, V b) { return _mm512_add_ps(a, b); }
inline V sub(V a, V b) { return _mm512_sub_ps(a, b); }
inline V mul(V a, V b) { return _mm512_mul_ps(a, b); }
inline V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
inline V positive(V a) { return _mm512_max_ps(a, _mm512_setzero_ps()); }
inline V root(V a) { return _mm512_sqrt_ps(a); }

#include "cpu_kernels.inl"

}  // namespace

const Kernels& avx512_kernels() {
  static const Kernels kernels{conv, winograd, kTile, statistics, kStep};
  return kernels;
}

}  // namespace mm_wespeaker
