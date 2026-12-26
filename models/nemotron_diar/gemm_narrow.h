// out[M][N] = x[M][K] . W^T + bias (+ residual) on x86 with AVX2, for a W kept in the file's type: F16, BF16 or Q8_0.
// The tile is the 6 x 16 one of the F32 weights' kernel (vc::cpu) with one more step, widening 16 values of W to F32 as
// they are loaded; x stays F32. In ggml's mul_mat, x is first rounded for BF16 weights and quantized for Q8_0 ones
// (F16 ones read it as F32), and for all three types the bias and the residual are further graph nodes, each of which
// the threads wait for.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define MM_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#endif

namespace mm_diar {

// ggml's F16, BF16 and Q8_0.
enum class Narrow { kF16, kBf16, kQ8 };

// W repacked into panels of 16 columns, [K][16] values each, in the file's type, so it takes the bytes it did there.
struct NarrowB {
  Narrow type = Narrow::kF16;
  int K = 0, N = 0, panels = 0;
  std::vector<uint8_t> data;
  std::vector<uint16_t> scales;  // Q8_0: the F16 scale of each block of 32 values, [K / 32][16] per panel
  const float* bias = nullptr;   // per output column, or null
};

inline bool narrow_gemm_runs() {
#ifdef MM_AVX2_TARGET
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
  return false;
#endif
}

#ifdef MM_AVX2_TARGET
// w is a ggml matrix of N rows of K values. A Q8_0 row is K / 32 blocks of 34 bytes: an F16 scale, then 32 int8.
inline NarrowB pack_narrow(Narrow type, const void* w, int K, int N, const float* bias) {
  NarrowB b;
  b.type = type;
  b.K = K;
  b.N = N;
  b.panels = (N + 15) / 16;
  b.bias = bias;
  const bool q8 = type == Narrow::kQ8;
  const size_t size = q8 ? 1 : 2, panel_values = static_cast<size_t>(K) * 16;
  const size_t row_bytes = q8 ? static_cast<size_t>(K / 32) * 34 : static_cast<size_t>(K) * 2;
  b.data.resize(b.panels * panel_values * size);
  if (q8) b.scales.resize(b.panels * panel_values / 32);
  const uint8_t* in = static_cast<const uint8_t*>(w);
  for (int n = 0; n < N; ++n, in += row_bytes) {
    const size_t panel = n / 16, column = n % 16;
    uint8_t* out = b.data.data() + (panel * panel_values + column) * size;
    if (!q8) {
      for (int k = 0; k < K; ++k) std::memcpy(out + k * 16 * size, in + k * size, size);
      continue;
    }
    for (int block = 0; block < K / 32; ++block) {
      const uint8_t* q = in + block * 34;
      std::memcpy(&b.scales[panel * panel_values / 32 + block * 16 + column], q, sizeof(uint16_t));
      for (int i = 0; i < 32; ++i) out[(block * 32 + i) * 16] = q[2 + i];
    }
  }
  return b;
}

// The next 16 values of a panel, as F32. Q8_0 values are still without their scale.
template <Narrow kType>
MM_AVX2_TARGET inline void widen16(const uint8_t* p, __m256& low, __m256& high) {
  const auto load = [](const uint8_t* at) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(at)); };
  if constexpr (kType == Narrow::kQ8) {
    low = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
    high = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8))));
  } else if constexpr (kType == Narrow::kF16) {
    low = _mm256_cvtph_ps(load(p));
    high = _mm256_cvtph_ps(load(p + 16));
  } else {  // a BF16 value is the upper half of an F32
    low = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(load(p)), 16));
    high = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(load(p + 16)), 16));
  }
}

// MR rows of x against one 16-column panel: 2 * MR running sums. Q8_0 sums one block of 32 values at a time and adds it,
// times the block's scale, to the total.
template <Narrow kType, int MR>
MM_AVX2_TARGET inline void narrow_tile(const float* a, size_t lda, const uint8_t* bp, const uint16_t* scales, int K,
                                       float* c, size_t ldc, int cols, const float* bias, const float* res) {
  constexpr bool kQ8 = kType == Narrow::kQ8;
  const int block = kQ8 ? 32 : K;
  __m256 sum[MR][2], total[MR][2];
#pragma GCC unroll 6
  for (int r = 0; r < MR; ++r) sum[r][0] = sum[r][1] = total[r][0] = total[r][1] = _mm256_setzero_ps();
  for (int k0 = 0; k0 < K; k0 += block) {
    for (int k = k0; k < k0 + block; ++k, bp += kQ8 ? 16 : 32) {
      __m256 b0, b1;
      widen16<kType>(bp, b0, b1);
#pragma GCC unroll 6
      for (int r = 0; r < MR; ++r) {
        const __m256 x = _mm256_broadcast_ss(a + r * lda + k);
        sum[r][0] = _mm256_fmadd_ps(x, b0, sum[r][0]);
        sum[r][1] = _mm256_fmadd_ps(x, b1, sum[r][1]);
      }
    }
    if constexpr (kQ8) {
      const __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scales)));
      const __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scales + 8)));
      scales += 16;
#pragma GCC unroll 6
      for (int r = 0; r < MR; ++r) {
        total[r][0] = _mm256_fmadd_ps(sum[r][0], d0, total[r][0]);
        total[r][1] = _mm256_fmadd_ps(sum[r][1], d1, total[r][1]);
        sum[r][0] = sum[r][1] = _mm256_setzero_ps();
      }
    }
  }
  // Copied out with constant indices: with `half` indexing `sum`, GCC keeps the running sums in memory.
  __m256 done[MR][2];
#pragma GCC unroll 6
  for (int r = 0; r < MR; ++r) {
    done[r][0] = kQ8 ? total[r][0] : sum[r][0];
    done[r][1] = kQ8 ? total[r][1] : sum[r][1];
  }
  for (int half = 0; half < 2; ++half) {
    const int n = std::clamp(cols - 8 * half, 0, 8);
    if (!n) break;
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    const __m256 add = bias ? _mm256_maskload_ps(bias + 8 * half, mask) : _mm256_setzero_ps();
#pragma GCC unroll 6
    for (int r = 0; r < MR; ++r) {
      __m256 v = done[r][half];
      if (bias) v = _mm256_add_ps(v, add);
      if (res) v = _mm256_add_ps(_mm256_maskload_ps(res + r * ldc + 8 * half, mask), v);
      float* out = c + r * ldc + 8 * half;
      if (n == 8) {
        _mm256_storeu_ps(out, v);
      } else {
        _mm256_maskstore_ps(out, mask, v);
      }
    }
  }
}

// Participant `rank` of `nrank`: a range of rows when there are enough of them, of panels otherwise.
template <Narrow kType>
MM_AVX2_TARGET inline void gemm_narrow_as(const float* x, const NarrowB& b, float* c, int M, const float* res, int rank,
                                          int nrank) {
  constexpr int kRows = 6;
  int m0 = 0, m1 = M, p0 = 0, p1 = b.panels;
  if (M >= kRows * nrank || b.panels < nrank) {
    m0 = static_cast<int>(static_cast<int64_t>(M) * rank / nrank);
    m1 = static_cast<int>(static_cast<int64_t>(M) * (rank + 1) / nrank);
  } else {
    p0 = b.panels * rank / nrank;
    p1 = b.panels * (rank + 1) / nrank;
  }
  const size_t ldc = b.N, panel_values = static_cast<size_t>(b.K) * 16;
  for (int p = p0; p < p1; ++p) {
    const uint8_t* bp = b.data.data() + p * panel_values * (kType == Narrow::kQ8 ? 1 : 2);
    const uint16_t* sp = kType == Narrow::kQ8 ? b.scales.data() + p * panel_values / 32 : nullptr;
    const int cols = std::min(16, b.N - 16 * p);
    const float* bias = b.bias ? b.bias + 16 * p : nullptr;
    for (int m = m0; m < m1; m += kRows) {
      const float* ap = x + static_cast<size_t>(m) * b.K;
      float* cp = c + m * ldc + 16 * p;
      const float* rp = res ? res + m * ldc + 16 * p : nullptr;
      const auto run = [&](auto tile) { tile(ap, b.K, bp, sp, b.K, cp, ldc, cols, bias, rp); };
      switch (std::min(kRows, m1 - m)) {
        case 6: run(narrow_tile<kType, 6>); break;
        case 5: run(narrow_tile<kType, 5>); break;
        case 4: run(narrow_tile<kType, 4>); break;
        case 3: run(narrow_tile<kType, 3>); break;
        case 2: run(narrow_tile<kType, 2>); break;
        default: run(narrow_tile<kType, 1>); break;
      }
    }
  }
}

inline void gemm_narrow(const float* x, const NarrowB& b, float* c, int M, const float* res, int rank, int nrank) {
  switch (b.type) {
    case Narrow::kF16: return gemm_narrow_as<Narrow::kF16>(x, b, c, M, res, rank, nrank);
    case Narrow::kBf16: return gemm_narrow_as<Narrow::kBf16>(x, b, c, M, res, rank, nrank);
    case Narrow::kQ8: return gemm_narrow_as<Narrow::kQ8>(x, b, c, M, res, rank, nrank);
  }
}
#endif

}  // namespace mm_diar
