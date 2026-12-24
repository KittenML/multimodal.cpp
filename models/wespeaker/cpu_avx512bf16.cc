// The AVX-512 kernels with winograd()'s products in BF16 (VDPBF16PS): inputs and weights are transformed in F32, then
// rounded to BF16; each instruction multiplies two input channels into 16 F32 accumulators. The transforms, the
// direct convolutions and the statistics stay F32.
#include "cpu.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#define MM_WESPEAKER_BF16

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

using Stored = uint16_t;  // BF16
constexpr int kStep = 2;
inline void keep(Stored* p, V v) {
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), std::bit_cast<__m256i>(_mm512_cvtneps_pbh(v)));
}
// `x` points at two adjacent input channels; `weights` holds 32 BF16 values, those two channels' for each lane.
inline V dot(V acc, const Stored* x, V weights) {
  int32_t pair;
  std::memcpy(&pair, x, sizeof pair);
  return _mm512_dpbf16_ps(acc, std::bit_cast<__m512bh>(_mm512_set1_epi32(pair)), std::bit_cast<__m512bh>(weights));
}

#include "cpu_kernels.inl"

}  // namespace

const Kernels& avx512bf16_kernels() {
  static const Kernels kernels{conv, winograd, kTile, statistics, kStep};
  return kernels;
}

}  // namespace mm_wespeaker
