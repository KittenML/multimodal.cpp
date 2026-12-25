// out[M][N] = x[M][K] . W^T + bias (+ residual) for a BF16 W on x86 with AVX-512 BF16. ggml multiplies these with the
// same VDPBF16PS (llamafile's tinyBLAS), but keeps a register per output value and adds up its 16 lanes at the end. Here
// W is repacked once into panels of 32 columns, [K/2][32][2]: one instruction adds a pair of products to 16 outputs,
// nothing is summed across lanes, and bias and residual are added as the result is stored, not in further passes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define MM_BF16_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
#endif

namespace mm_diar {

struct Bf16B {
  int K = 0, N = 0, pairs = 0, panels = 0;
  std::unique_ptr<uint16_t[], void (*)(void*)> data{nullptr, std::free};
  const float* bias = nullptr;  // per output column, or null
};

inline bool bf16_gemm_runs() {
#ifdef MM_BF16_TARGET
  return __builtin_cpu_supports("avx512bf16");
#else
  return false;
#endif
}

#ifdef MM_BF16_TARGET
inline Bf16B pack_bf16(const uint16_t* w, int K, int N, const float* bias) {
  Bf16B b;
  b.K = K;
  b.N = N;
  b.pairs = (K + 1) / 2;
  b.panels = (N + 31) / 32;
  b.bias = bias;
  const size_t bytes = static_cast<size_t>(b.panels) * b.pairs * 64 * sizeof(uint16_t);  // a multiple of 64
  b.data.reset(static_cast<uint16_t*>(std::aligned_alloc(64, bytes)));
  if (!b.data) throw std::bad_alloc();
  std::memset(b.data.get(), 0, bytes);
  // Two values that follow each other along K stay together in the panel: move them as one, 64 values apart.
  for (int n = 0; n < N; ++n) {
    const uint16_t* in = w + static_cast<size_t>(n) * K;
    uint16_t* out = b.data.get() + static_cast<size_t>(n / 32) * b.pairs * 64 + (n % 32) * 2;
    for (int k = 0; k + 1 < K; k += 2, out += 64) std::memcpy(out, in + k, 2 * sizeof(uint16_t));
    if (K % 2) *out = in[K - 1];
  }
  return b;
}

// MR rows of x against one 32-column panel: 2 * MR accumulators and the panel's two registers.
template <int MR>
MM_BF16_TARGET inline void bf16_tile(const uint16_t* a, size_t lda, const uint16_t* bp, int pairs, float* c, size_t ldc,
                                     int cols, const float* bias, const float* res) {
  __m512 acc[MR][2];
#pragma GCC unroll 12
  for (int r = 0; r < MR; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  for (int k = 0; k < pairs; ++k, bp += 64) {
    const __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_load_si512(bp));
    const __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_load_si512(bp + 32));
#pragma GCC unroll 12
    for (int r = 0; r < MR; ++r) {
      int32_t pair;
      std::memcpy(&pair, a + r * lda + 2 * k, sizeof(pair));
      const __m512bh x = reinterpret_cast<__m512bh>(_mm512_set1_epi32(pair));
      acc[r][0] = _mm512_dpbf16_ps(acc[r][0], x, b0);
      acc[r][1] = _mm512_dpbf16_ps(acc[r][1], x, b1);
    }
  }
  for (int half = 0; half < 2; ++half) {
    const int n = std::clamp(cols - 16 * half, 0, 16);
    const __mmask16 m = static_cast<__mmask16>((1u << n) - 1);
    if (!m) break;
    const __m512 add = bias ? _mm512_maskz_loadu_ps(m, bias + 16 * half) : _mm512_setzero_ps();
#pragma GCC unroll 12
    for (int r = 0; r < MR; ++r) {
      __m512 v = acc[r][half];
      if (bias) v = _mm512_add_ps(v, add);
      if (res) v = _mm512_add_ps(_mm512_maskz_loadu_ps(m, res + r * ldc + 16 * half), v);
      _mm512_mask_storeu_ps(c + r * ldc + 16 * half, m, v);
    }
  }
}

// Participant `rank` of `nrank`: a range of rows when there are enough of them, of panels otherwise.
MM_BF16_TARGET inline void gemm_bf16(const float* x, const Bf16B& b, float* c, int M, const float* res, int rank,
                                     int nrank) {
  constexpr int kRows = 12;
  int m0 = 0, m1 = M, p0 = 0, p1 = b.panels;
  if (M >= kRows * nrank || b.panels < nrank) {
    m0 = static_cast<int>(static_cast<int64_t>(M) * rank / nrank);
    m1 = static_cast<int>(static_cast<int64_t>(M) * (rank + 1) / nrank);
  } else {
    p0 = b.panels * rank / nrank;
    p1 = b.panels * (rank + 1) / nrank;
  }
  if (m0 == m1 || p0 == p1) return;
  static thread_local std::vector<uint16_t> a;  // this share's rows in BF16
  const size_t lda = static_cast<size_t>(b.K + 15) / 16 * 16, ldc = b.N;
  a.resize((m1 - m0) * lda);
  for (int m = m0; m < m1; ++m) {
    for (int k = 0; k < b.K; k += 16) {
      const __mmask16 valid = static_cast<__mmask16>((1u << std::min(16, b.K - k)) - 1);
      const __m256bh half = _mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(valid, x + static_cast<size_t>(m) * b.K + k));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(a.data() + (m - m0) * lda + k), reinterpret_cast<__m256i>(half));
    }
  }
  for (int p = p0; p < p1; ++p) {
    const uint16_t* bp = b.data.get() + static_cast<size_t>(p) * b.pairs * 64;
    const int cols = std::min(32, b.N - 32 * p);
    const float* bias = b.bias ? b.bias + 32 * p : nullptr;
    for (int m = m0; m < m1; m += kRows) {
      const uint16_t* ap = a.data() + (m - m0) * lda;
      float* cp = c + m * ldc + 32 * p;
      const float* rp = res ? res + m * ldc + 32 * p : nullptr;
      const auto run = [&](auto tile) { tile(ap, lda, bp, b.pairs, cp, ldc, cols, bias, rp); };
      switch (std::min(kRows, m1 - m)) {
        case 12: run(bf16_tile<12>); break;
        case 11: run(bf16_tile<11>); break;
        case 10: run(bf16_tile<10>); break;
        case 9: run(bf16_tile<9>); break;
        case 8: run(bf16_tile<8>); break;
        case 7: run(bf16_tile<7>); break;
        case 6: run(bf16_tile<6>); break;
        case 5: run(bf16_tile<5>); break;
        case 4: run(bf16_tile<4>); break;
        case 3: run(bf16_tile<3>); break;
        case 2: run(bf16_tile<2>); break;
        default: run(bf16_tile<1>); break;
      }
    }
  }
}
#endif

}  // namespace mm_diar
