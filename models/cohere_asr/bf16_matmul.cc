#include "bf16_matmul.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) && defined(__linux__) && \
    ((defined(__clang__) && __clang_major__ >= 14) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12))
#define MM_COHERE_AMX 1
#include <asm/prctl.h>
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mm_cohere_asr {
namespace {

#if defined(__aarch64__)

// Each thread widens a group of weight rows to F32 once and keeps them in a panel of about this
// size, small enough to stay in a core's L2 cache while every column of x streams past it.
constexpr int64_t kPanelBytes = 192 * 1024;
constexpr int64_t kTile = 4;

// BF16 is the top half of an F32, so widening is a 16-bit left shift into each 32-bit lane.
inline float32x4_t widen(uint16x4_t bits) { return vreinterpretq_f32_u32(vshll_n_u16(bits, 16)); }

// Four consecutive weights of a row as F32, read from a widened panel or straight from BF16.
inline float32x4_t load4(const float* row, int64_t i) { return vld1q_f32(row + i); }
inline float32x4_t load4(const uint16_t* row, int64_t i) { return widen(vld1_u16(row + i)); }

// R weight rows against C columns of x. Each sum holds four lanes of partial dot products along k,
// which keeps 16 independent FMA chains in flight for the 4 x 4 tile.
template <int R, int C, typename Weight>
void tile(const Weight* rows, const float* cols, int64_t k, int64_t col_stride, float* out, int64_t out_stride) {
  float32x4_t sum[R][C];
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
    for (int c = 0; c < C; ++c) sum[r][c] = vdupq_n_f32(0.f);
  }
  for (int64_t i = 0; i < k; i += 4) {
    float32x4_t w[R];
    float32x4_t x[C];
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) w[r] = load4(rows + r * k, i);
#pragma GCC unroll 4
    for (int c = 0; c < C; ++c) x[c] = vld1q_f32(cols + c * col_stride + i);
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
      for (int c = 0; c < C; ++c) sum[r][c] = vfmaq_f32(sum[r][c], w[r], x[c]);
    }
  }
#pragma GCC unroll 4
  for (int c = 0; c < C; ++c) {
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) out[c * out_stride + r] = vaddvq_f32(sum[r][c]);
  }
}

template <int R, typename Weight>
void tile_rows(int columns, const Weight* rows, const float* cols, int64_t k, int64_t col_stride, float* out,
               int64_t out_stride) {
  switch (columns) {
    case 4: return tile<R, 4>(rows, cols, k, col_stride, out, out_stride);
    case 3: return tile<R, 3>(rows, cols, k, col_stride, out, out_stride);
    case 2: return tile<R, 2>(rows, cols, k, col_stride, out, out_stride);
    default: return tile<R, 1>(rows, cols, k, col_stride, out, out_stride);
  }
}

// Up to four rows of weights, starting at rows, against one block of up to four columns of x.
template <typename Weight>
void tile_any(int64_t row_count, int columns, const Weight* rows, const float* cols, int64_t k, int64_t col_stride,
              float* out, int64_t out_stride) {
  switch (std::min(kTile, row_count)) {
    case 4: return tile_rows<4>(columns, rows, cols, k, col_stride, out, out_stride);
    case 3: return tile_rows<3>(columns, rows, cols, k, col_stride, out, out_stride);
    case 2: return tile_rows<2>(columns, rows, cols, k, col_stride, out, out_stride);
    default: return tile_rows<1>(columns, rows, cols, k, col_stride, out, out_stride);
  }
}

void multiply(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor* weight = dst->src[0];
  const ggml_tensor* x = dst->src[1];
  const int64_t k = weight->ne[0];
  const int64_t m = weight->ne[1];
  const int64_t n = x->ne[1];
  // Split the output rows evenly across threads, in whole tiles.
  const int64_t tiles = (m + kTile - 1) / kTile;
  const int64_t begin = std::min(m, tiles * ith / nth * kTile);
  const int64_t end = std::min(m, tiles * (ith + 1) / nth * kTile);
  const auto* bits = static_cast<const uint16_t*>(weight->data);
  const auto* cols = static_cast<const float*>(x->data);
  const int64_t col_stride = static_cast<int64_t>(x->nb[1] / sizeof(float));
  auto* out = static_cast<float*>(dst->data);
  const int64_t out_stride = static_cast<int64_t>(dst->nb[1] / sizeof(float));
  if (n <= kTile) {
    // One block of columns, as in decoding: each weight is used once, so a widened panel would only
    // add traffic. Widen in registers straight from the BF16 rows instead.
    for (int64_t r = begin; r < end; r += kTile) {
      tile_any(end - r, static_cast<int>(n), bits + r * k, cols, k, col_stride, out + r, out_stride);
    }
    return;
  }
  const int64_t group = std::clamp<int64_t>(kPanelBytes / (k * 4) / kTile * kTile, kTile, 64);
  thread_local std::vector<float> panel;
  panel.resize(static_cast<size_t>(group * k));
  for (int64_t first = begin; first < end; first += group) {
    const int64_t rows = std::min(group, end - first);
    const uint16_t* source = bits + first * k;
    for (int64_t i = 0; i < rows * k; i += 8) {
      const uint16x8_t packed = vld1q_u16(source + i);
      vst1q_f32(panel.data() + i, widen(vget_low_u16(packed)));
      vst1q_f32(panel.data() + i + 4, widen(vget_high_u16(packed)));
    }
    for (int64_t c = 0; c < n; c += kTile) {
      const int columns = static_cast<int>(std::min(kTile, n - c));
      for (int64_t r = 0; r < rows; r += kTile) {
        tile_any(rows - r, columns, panel.data() + r * k, cols + c * col_stride, k, col_stride,
                 out + c * out_stride + first + r, out_stride);
      }
    }
  }
}

#endif

#if defined(MM_COHERE_AMX)

// Intel AMX holds eight tile registers of up to 16 rows of 64 bytes. One instruction multiplies a tile of 16 rows of
// 32 BF16 values by a tile of 16 rows of 16 BF16 pairs and adds the 16 x 16 F32 result to a third tile, 16 times the
// work of an AVX-512 BF16 instruction. A weight matrix is row-major, so 16 of its rows and 32 depths load as a left
// tile straight from the pack. The right tile must hold, in each row, one pair of depths for 16 columns of x, so x
// is repacked once per product into that order. The result tile then holds 16 weight rows by 16 columns of x and is
// transposed on the way out, since ggml stores each column of the result contiguously.
#define MM_COHERE_AMX_TARGET __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,amx-tile,amx-bf16")))

constexpr int64_t kTileRows = 16;   // weight rows, columns of x, or depth pairs in one tile
constexpr int64_t kTileDepth = 32;  // BF16 values in one 64-byte tile row
// With fewer columns, as in decoding, the product reads each weight about once whatever the kernel, and ggml's
// vector path needs no repacking of x.
constexpr int64_t kMinColumns = 16;
constexpr int64_t kQ8Values = 32;
constexpr int64_t kQ8Vectors = kQ8Values / sizeof(int32_t);
#define MM_COHERE_AMX_INT8_TARGET __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,f16c,amx-tile,amx-int8")))

// The 64-byte operand of LDTILECFG: palette 1, then the bytes per row and the rows of each of the 16 tiles.
struct alignas(64) TileConfig {
  uint8_t palette = 1;
  uint8_t start_row = 0;
  uint8_t reserved[14] = {};
  uint16_t row_bytes[16] = {};
  uint8_t rows[16] = {};
};
static_assert(sizeof(TileConfig) == 64);

struct Q8Block {
  ggml_fp16_t scale;
  int8_t values[kQ8Values];
};
static_assert(sizeof(Q8Block) == 34);

bool cpu_has_amx_bf16() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c >> 27 & 1)) return false;  // OSXSAVE: XGETBV is available
  unsigned low = 0, high = 0;
  __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
  // The OS saves the SSE, AVX and AVX-512 registers (XCR0 bits 1, 2 and 5-7) and the tile registers (17 and 18).
  if ((low & 0x600e6) != 0x600e6) return false;
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
  const bool avx512 = (b >> 16 & 1) && (b >> 17 & 1) && (b >> 30 & 1) && (b >> 31 & 1);  // F, DQ, BW, VL
  const bool tiles = (d >> 22 & 1) && (d >> 24 & 1);                                      // AMX-BF16, AMX-TILE
  if (!avx512 || !tiles || !__get_cpuid_count(7, 1, &a, &b, &c, &d) || !(a >> 5 & 1)) return false;  // AVX512-BF16
  // Linux gives a process the 8 KB of tile register state only once the process asks for it.
#ifndef ARCH_REQ_XCOMP_PERM
  constexpr long ARCH_REQ_XCOMP_PERM = 0x1023;
#endif
  constexpr long kTileData = 18;
  return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, kTileData) == 0;
}

bool amx_ready() {
  static const bool ready = cpu_has_amx_bf16();
  return ready;
}

bool amx_int8_ready() {
  static const bool ready = [] {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return amx_ready() && __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C) &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d & (1u << 25));
  }();
  return ready;
}

// Lane permutations for transpose(): round r swaps the off-diagonal halves of every 2s x 2s block, s = 8 >> r.
struct SwapLanes {
  alignas(64) int32_t first[4][16];
  alignas(64) int32_t second[4][16];
};

constexpr SwapLanes make_swap_lanes() {
  SwapLanes lanes{};
  for (int round = 0; round < 4; ++round) {
    const int s = 8 >> round;
    for (int lane = 0; lane < 16; ++lane) {
      // Indexes 16 to 31 pick lanes of the second register of the pair.
      lanes.first[round][lane] = lane & s ? 16 + lane - s : lane;
      lanes.second[round][lane] = lane & s ? 16 + lane : lane + s;
    }
  }
  return lanes;
}

constexpr SwapLanes kSwapLanes = make_swap_lanes();

// Transposes 16 registers of 16 32-bit lanes in place: lane j of register i ends up in lane i of register j.
MM_COHERE_AMX_TARGET inline void transpose(__m512i (&rows)[16]) {
  for (int round = 0; round < 4; ++round) {
    const int s = 8 >> round;
    const __m512i first = _mm512_load_si512(kSwapLanes.first[round]);
    const __m512i second = _mm512_load_si512(kSwapLanes.second[round]);
    for (int i = 0; i < 16; ++i) {
      if (i & s) continue;
      const __m512i top = rows[i];
      const __m512i bottom = rows[i + s];
      rows[i] = _mm512_permutex2var_epi32(top, first, bottom);
      rows[i + s] = _mm512_permutex2var_epi32(top, second, bottom);
    }
  }
}

// Repacks x [k, n], F32 or BF16, into right tiles: for each group of 16 columns, k / 2 rows that each hold one pair
// of depths for the 16 columns. F32 values are rounded to BF16 to nearest even, as ggml_mul_mat rounds x for a BF16
// weight. Columns past n are zero.
MM_COHERE_AMX_TARGET void pack_columns(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor* x = dst->src[0];
  const int64_t k = x->ne[0];
  const int64_t n = x->ne[1];
  const int64_t steps = k / kTileDepth;
  const int64_t units = dst->ne[2] * steps;
  const auto* source = static_cast<const char*>(x->data);
  auto* packed = static_cast<int32_t*>(dst->data);
  for (int64_t unit = units * ith / nth; unit < units * (ith + 1) / nth; ++unit) {
    const int64_t group = unit / steps;
    const int64_t step = unit % steps;
    // Each register holds 32 depths of one column, as 16 pairs.
    __m512i rows[16];
    for (int64_t c = 0; c < kTileRows; ++c) {
      const int64_t column = group * kTileRows + c;
      if (column >= n) {
        rows[c] = _mm512_setzero_si512();
      } else if (x->type == GGML_TYPE_F32) {
        const auto* values = reinterpret_cast<const float*>(source + column * x->nb[1]) + step * kTileDepth;
        rows[c] = (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(values + 16), _mm512_loadu_ps(values));
      } else {
        rows[c] = _mm512_loadu_si512(reinterpret_cast<const ggml_bf16_t*>(source + column * x->nb[1]) +
                                     step * kTileDepth);
      }
    }
    transpose(rows);
    int32_t* tile = packed + (group * (k / 2) + step * kTileRows) * kTileRows;
    for (int pair = 0; pair < 16; ++pair) _mm512_storeu_si512(tile + pair * kTileRows, rows[pair]);
  }
}

// Writes one result tile, [16 weight rows][16 columns], into ggml's column-major result.
MM_COHERE_AMX_TARGET inline void store_tile(const float (&tile)[16][16], float* out, int64_t out_stride,
                                            int64_t columns) {
  __m512i rows[16];
  for (int r = 0; r < 16; ++r) rows[r] = _mm512_load_si512(tile[r]);
  transpose(rows);
  for (int64_t c = 0; c < columns; ++c) _mm512_storeu_si512(out + c * out_stride, rows[c]);
}

// Tiles 0-3 hold results, 4-5 weight rows and 6-7 packed columns. Two row tiles by two column tiles reuse every
// loaded tile twice. The template drops the second row or column tile at the edges.
template <bool kTwoRowTiles, bool kTwoColumnTiles>
MM_COHERE_AMX_TARGET void product_tiles(const ggml_bf16_t* weights, int64_t k, const int32_t* columns,
                                        float (&result)[4][16][16]) {
  const int64_t weight_stride = k * static_cast<int64_t>(sizeof(ggml_bf16_t));
  const int64_t group_stride = k / 2 * kTileRows;  // int32 values between two groups of packed columns
  _tile_zero(0);
  _tile_zero(1);
  _tile_zero(2);
  _tile_zero(3);
  for (int64_t depth = 0; depth < k; depth += kTileDepth) {
    const int32_t* right = columns + depth / 2 * kTileRows;
    _tile_loadd(4, weights + depth, weight_stride);
    _tile_loadd(6, right, 64);
    _tile_dpbf16ps(0, 4, 6);
    if constexpr (kTwoColumnTiles) {
      _tile_loadd(7, right + group_stride, 64);
      _tile_dpbf16ps(1, 4, 7);
    }
    if constexpr (kTwoRowTiles) {
      _tile_loadd(5, weights + kTileRows * k + depth, weight_stride);
      _tile_dpbf16ps(2, 5, 6);
      if constexpr (kTwoColumnTiles) _tile_dpbf16ps(3, 5, 7);
    }
  }
  _tile_stored(0, result[0], 64);
  if constexpr (kTwoColumnTiles) _tile_stored(1, result[1], 64);
  if constexpr (kTwoRowTiles) _tile_stored(2, result[2], 64);
  if constexpr (kTwoRowTiles && kTwoColumnTiles) _tile_stored(3, result[3], 64);
}

MM_COHERE_AMX_TARGET void multiply_tiles(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor* weight = dst->src[0];
  const ggml_tensor* packed = dst->src[1];
  const int64_t k = weight->ne[0];
  const int64_t m = weight->ne[1];
  const int64_t n = dst->ne[1];
  const int64_t groups = packed->ne[2];
  const int64_t out_stride = static_cast<int64_t>(dst->nb[1] / sizeof(float));
  // Threads split the weight rows in blocks of 32; the last block holds 16 when m is an odd number of tiles.
  const int64_t blocks = (m + 2 * kTileRows - 1) / (2 * kTileRows);
  const int64_t first = blocks * ith / nth;
  const int64_t last = blocks * (ith + 1) / nth;
  if (first == last) return;
  TileConfig config;
  for (int t = 0; t < 8; ++t) {
    config.rows[t] = kTileRows;
    config.row_bytes[t] = 64;
  }
  _tile_loadconfig(&config);
  alignas(64) float result[4][16][16];
  const auto* bits = static_cast<const ggml_bf16_t*>(weight->data);
  const auto* columns = static_cast<const int32_t*>(packed->data);
  auto* out = static_cast<float*>(dst->data);
  for (int64_t block = first; block < last; ++block) {
    const int64_t row = block * 2 * kTileRows;
    const bool two_rows = row + 2 * kTileRows <= m;
    const ggml_bf16_t* rows = bits + row * k;
    // Every group of packed columns streams past the block's rows, which stay in the core's L2 cache.
    for (int64_t group = 0; group < groups; group += 2) {
      const bool two_columns = group + 1 < groups;
      const int32_t* source = columns + group * (k / 2) * kTileRows;
      if (two_rows && two_columns) product_tiles<true, true>(rows, k, source, result);
      else if (two_rows) product_tiles<true, false>(rows, k, source, result);
      else if (two_columns) product_tiles<false, true>(rows, k, source, result);
      else product_tiles<false, false>(rows, k, source, result);
      const int64_t column = group * kTileRows;
      const int64_t count = std::min(kTileRows, n - column);
      float* base = out + column * out_stride + row;
      store_tile(result[0], base, out_stride, count);
      if (two_rows) store_tile(result[2], base + kTileRows, out_stride, count);
      if (two_columns) {
        const int64_t more = std::min(kTileRows, n - column - kTileRows);
        store_tile(result[1], base + kTileRows * out_stride, out_stride, more);
        if (two_rows) store_tile(result[3], base + kTileRows * out_stride + kTileRows, out_stride, more);
      }
    }
  }
  _tile_release();
}

// Keep one right tile and its sixteen block scales together. Each tile row holds four consecutive int8 values
// of each activation column. Missing columns read as zero in both the tile and its scale vector.
struct Q8Panel {
  int32_t values[kQ8Vectors][kTileRows];
  float scales[kTileRows];
};

MM_COHERE_AMX_INT8_TARGET void pack_q8_columns(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor* x = dst->src[0];
  const int64_t steps = x->ne[0] / kQ8Values;
  const int64_t units = dst->ne[2] * steps;
  const auto* bytes = static_cast<const char*>(x->data);
  auto* packed = static_cast<Q8Panel*>(dst->data);
  for (int64_t unit = units * ith / nth; unit < units * (ith + 1) / nth; ++unit) {
    const int64_t first = unit / steps * kTileRows;
    const int64_t step = unit % steps;
    auto& panel = packed[unit];
    __m512i rows[16];
    for (int64_t col = 0; col < kTileRows; ++col) {
      if (first + col >= x->ne[1]) {
        rows[col] = _mm512_setzero_si512();
        panel.scales[col] = 0.0f;
        continue;
      }
      const auto& block = reinterpret_cast<const Q8Block*>(bytes + (first + col) * x->nb[1])[step];
      rows[col] = _mm512_zextsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.values)));
      panel.scales[col] = _cvtsh_ss(block.scale);
    }
    transpose(rows);
    for (int r = 0; r < kQ8Vectors; ++r) _mm512_storeu_si512(panel.values[r], rows[r]);
  }
}

MM_COHERE_AMX_INT8_TARGET void multiply_q8_tiles(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor* weight = dst->src[0];
  const ggml_tensor* packed = dst->src[1];
  const int64_t steps = weight->ne[0] / kQ8Values;
  const int64_t blocks = weight->ne[1] / kTileRows;
  const int64_t first = blocks * ith / nth;
  const int64_t last = blocks * (ith + 1) / nth;
  if (first == last) return;
  TileConfig config;
  config.rows[0] = kTileRows;
  config.row_bytes[0] = 64;
  config.rows[1] = kTileRows;
  config.row_bytes[1] = kQ8Values;
  config.rows[2] = kQ8Vectors;
  config.row_bytes[2] = 64;
  _tile_loadconfig(&config);

  const auto* weights = static_cast<const Q8Block*>(weight->data);
  const auto* columns = static_cast<const Q8Panel*>(packed->data);
  const int64_t stride = static_cast<int64_t>(weight->nb[1]);
  const int64_t out_stride = static_cast<int64_t>(dst->nb[1] / sizeof(float));
  auto* out = static_cast<float*>(dst->data);
  for (int64_t block = first; block < last; ++block) {
    const int64_t row = block * kTileRows;
    for (int64_t group = 0; group < packed->ne[2]; ++group) {
      alignas(64) int32_t dots[kTileRows][kTileRows];
      __m512 sums[kTileRows];
      for (auto& sum : sums) sum = _mm512_setzero_ps();
      for (int64_t step = 0; step < steps; ++step) {
        const Q8Panel& panel = columns[group * steps + step];
        const Q8Block* left = weights + row * steps + step;
        _tile_zero(0);
        _tile_loadd(1, left->values, stride);
        _tile_loadd(2, panel.values, 64);
        _tile_dpbssd(0, 1, 2);
        _tile_stored(0, dots, 64);
        // Scales change every 32 products. Sum each scaled integer dot in F32.
        const __m512 x_scales = _mm512_loadu_ps(panel.scales);
#pragma GCC unroll 16
        for (int r = 0; r < kTileRows; ++r) {
          const __m512 w_scale = _mm512_set1_ps(_cvtsh_ss(left[r * steps].scale));
          const __m512 dot = _mm512_cvtepi32_ps(_mm512_load_si512(dots[r]));
          sums[r] = _mm512_fmadd_ps(dot, _mm512_mul_ps(x_scales, w_scale), sums[r]);
        }
      }
      __m512i rows[16];
      for (int r = 0; r < kTileRows; ++r) rows[r] = _mm512_castps_si512(sums[r]);
      transpose(rows);
      const int64_t col = group * kTileRows;
      const int64_t count = std::min(kTileRows, dst->ne[1] - col);
      for (int c = 0; c < count; ++c) _mm512_storeu_si512(out + (col + c) * out_stride + row, rows[c]);
    }
  }
  _tile_release();
}

#endif

}  // namespace

bool has_cpu_matmul_kernel() {
#if defined(__aarch64__)
  return true;
#elif defined(MM_COHERE_AMX)
  return amx_ready();
#else
  return false;
#endif
}

ggml_tensor* cpu_matmul(ggml_context* graph, ggml_tensor* weight, ggml_tensor* x) {
#if defined(__aarch64__)
  if (weight->type == GGML_TYPE_BF16 && ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
      weight->ne[0] % 8 == 0 && ggml_is_matrix(x) && x->ne[0] == weight->ne[0] &&
      (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16)) {
    // Round x to BF16 as ggml_mul_mat does for a BF16 weight, then hand the kernel exact F32 copies.
    if (x->type == GGML_TYPE_F32) x = ggml_cast(graph, x, GGML_TYPE_BF16);
    x = ggml_cast(graph, x, GGML_TYPE_F32);
    ggml_tensor* args[] = {weight, x};
    return ggml_custom_4d(graph, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, args, 2, multiply,
                          GGML_N_TASKS_MAX, nullptr);
  }
#elif defined(MM_COHERE_AMX)
  if (amx_ready() && ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
      weight->ne[0] % kTileDepth == 0 && weight->ne[1] % kTileRows == 0 && ggml_is_matrix(x) &&
      x->ne[0] == weight->ne[0] && x->ne[1] >= kMinColumns &&
      (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16) && x->nb[0] == ggml_type_size(x->type)) {
    const int64_t columns = x->ne[1];
    const int64_t groups = (columns + kTileRows - 1) / kTileRows;
    ggml_tensor* packed = nullptr;
    ggml_custom_op_t multiply = nullptr;
    if (weight->type == GGML_TYPE_BF16) {
      packed = ggml_custom_4d(graph, GGML_TYPE_I32, kTileRows, weight->ne[0] / 2, groups, 1, &x, 1, pack_columns,
                              GGML_N_TASKS_MAX, nullptr);
      multiply = multiply_tiles;
    } else if (weight->type == GGML_TYPE_Q8_0 && amx_int8_ready()) {
      x = ggml_cast(graph, x, GGML_TYPE_Q8_0);
      packed = ggml_custom_4d(graph, GGML_TYPE_I32, sizeof(Q8Panel) / sizeof(int32_t), weight->ne[0] / kQ8Values,
                              groups, 1, &x, 1, pack_q8_columns, GGML_N_TASKS_MAX, nullptr);
      multiply = multiply_q8_tiles;
    }
    if (packed) {
      ggml_tensor* args[] = {weight, packed};
      return ggml_custom_4d(graph, GGML_TYPE_F32, weight->ne[1], columns, 1, 1, args, 2, multiply,
                            GGML_N_TASKS_MAX, nullptr);
    }
  }
#endif
  return ggml_mul_mat(graph, weight, x);
}

}  // namespace mm_cohere_asr
