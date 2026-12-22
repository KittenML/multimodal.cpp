#include "cpu_gemm.h"

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string_view>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MM_CPU_GEMM 1
// The BF16 kernels: AMX tiles need Linux to grant their state, both need compilers that know the instructions.
#if defined(__linux__) && ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#define MM_CPU_GEMM_BF16 1
#endif
#endif

namespace vc::media {
namespace {
// Marks (in ggml_tensor::extra) weights that cpu_gemm_pack_weight has put in panel order.
constexpr char kPacked = 0;
}  // namespace

bool cpu_gemm_packed_weight(const ggml_tensor* weight) { return weight->extra == &kPacked; }

#ifdef MM_CPU_GEMM
namespace {

#define MM_AVX2 __attribute__((target("avx2,fma")))
#define MM_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#define MM_BF16 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16")))
#define MM_AMX __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,amx-tile,amx-bf16")))

constexpr int kPanel = 16;        // outputs per weight panel, rows per AMX tile
constexpr int kTileDepth = 32;    // depth per AMX tile
constexpr int kTileBytes = 1024;  // 16 rows of 64 bytes

struct Mode {
  CpuGemm kernel;
  bool rounded;  // activations rounded to BF16
  // Activations are read from BF16 tiles instead of the F32 input.
  bool tiles() const { return rounded || kernel == CpuGemm::amx; }
  int terms() const { return rounded ? 1 : 2; }
};

// A block of weight panels stays in L1 (AMX: L2) while a block of tokens is swept over it; the activations of one
// token block and depth block stay in L2.
struct Blocking {
  int rows;      // tokens per register tile
  int outputs;   // outputs per register tile: one or two panels
  int depth;     // depth per block
  int64_t tokens;
};

constexpr int kMaxTileDepth = 2048;

void* userdata_of(Mode mode) { return reinterpret_cast<void*>(uintptr_t(mode.kernel) | uintptr_t(mode.rounded) << 8); }
Mode mode_of(void* userdata) {
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  return {CpuGemm(bits & 0xff), (bits >> 8) != 0};
}

Blocking blocking(Mode mode) {
  if (mode.kernel == CpuGemm::amx) return {32, 32, kMaxTileDepth / mode.terms(), 256};
  if (mode.rounded) return {16, 32, 512, 512};
  if (mode.kernel == CpuGemm::avx512) return {8, 32, 256, 512};
  return {6, 16, 512, 192};
}

// Layout of a packed input: for each batch and depth block, groups of tokens; each group holds its depth in columns.
// Tiles: groups of 16 tokens and columns of 32, one 16x32 BF16 tile of rounded values and, unless the mode drops it, one of
// remainders. FMA kernels: groups of a register tile's tokens, and columns of 1, so that a kernel reads them in order.
// (Rows of a 4096-wide input are 16 KiB apart: all in the same cache sets, so unpacked ones never stay in L1 or L2.)
// Missing rows and columns are zero.
struct InputLayout {
  int64_t depth, tokens, batch;
  int block_depth, rows, column_depth, column_bytes;
  InputLayout(const ggml_tensor* input, Mode mode) : depth(input->ne[0]), tokens(input->ne[1]), batch(input->ne[2]) {
    const auto size = blocking(mode);
    block_depth = size.depth;
    rows = mode.tiles() ? kPanel : size.rows;
    column_depth = mode.tiles() ? kTileDepth : 1;
    column_bytes = mode.tiles() ? mode.terms() * kTileBytes : rows * int(sizeof(float));
  }
  int64_t columns() const { return (depth + column_depth - 1) / column_depth; }
  int64_t groups() const { return (tokens + rows - 1) / rows; }
  int64_t blocks() const { return (depth + block_depth - 1) / block_depth; }
  int64_t bytes() const { return batch * columns() * groups() * column_bytes; }
  int block_columns(int64_t block) const {
    return int(std::min<int64_t>(block_depth / column_depth, columns() - block * (block_depth / column_depth)));
  }
  int64_t offset(int64_t b, int64_t block, int64_t group) const {
    return ((b * columns() + block * (block_depth / column_depth)) * groups() + group * block_columns(block)) * column_bytes;
  }
};

// Activations of one block: element (r, k) of the register tile that starts at row n is data[n * tile + r * row + k * column].
struct Rows2D {
  const float* data;
  size_t row, column, tile;
};

// Transposes 8x8 32-bit elements.
MM_AVX2 inline void transpose8(__m256 r[8]) {
  const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
  const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
  const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
  const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
  const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
  r[0] = _mm256_permute2f128_ps(s0, s4, 0x20); r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
  r[2] = _mm256_permute2f128_ps(s2, s6, 0x20); r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
  r[4] = _mm256_permute2f128_ps(s0, s4, 0x31); r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  r[6] = _mm256_permute2f128_ps(s2, s6, 0x31); r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

MM_AVX2 inline __m256 load8(const float* x) { return _mm256_loadu_ps(x); }
MM_AVX2 inline __m256 load8(const ggml_bf16_t* x) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x))), 16));
}
inline float widen(float value) { return value; }
inline float widen(ggml_bf16_t value) { return ggml_bf16_to_fp32(value); }

// panel[k][j] = w[j][k] for `rows` (<= 16) weight rows and `depth` columns; BF16 widens exactly to F32. Missing rows
// are zero; the vector path covers full panels in steps of 8 columns and scalars cover the tails.
template <typename Weight>
MM_AVX2 void pack_panel(const Weight* w, size_t row_stride, int depth, int rows, float* panel) {
  int k = 0;
  if (rows == kPanel) {
    for (; k + 8 <= depth; k += 8) {
      for (int half = 0; half < 2; ++half) {
        __m256 r[8];
        for (int i = 0; i < 8; ++i) r[i] = load8(w + (half * 8 + i) * row_stride + k);
        transpose8(r);
        for (int i = 0; i < 8; ++i) _mm256_store_ps(panel + (k + i) * kPanel + half * 8, r[i]);
      }
    }
  }
  for (; k < depth; ++k)
    for (int j = 0; j < kPanel; ++j) panel[k * kPanel + j] = j < rows ? widen(w[j * row_stride + k]) : 0.0f;
}

// Accumulators are named, not an array: GCC spilled an array of __m256 to the stack on every k step.
#define MM_ROWS_6(X) X(0) X(1) X(2) X(3) X(4) X(5)
#define MM_ROWS_8(X) MM_ROWS_6(X) X(6) X(7)

// 1-6 rows x 16 outputs. Panels are F32, or BF16 when the weight was packed ahead.
template <int Rows, typename Panel>
MM_AVX2 void avx2_tile(const Rows2D& x, const Panel* panel, int depth, float* y, size_t y_stride, bool accumulate) {
  const float* xk = x.data;
  const size_t x_stride = x.row, x_step = x.column;
#define MM_DECLARE(r) __m256 low##r = _mm256_setzero_ps(), high##r = _mm256_setzero_ps();
#define MM_LOAD(r) if constexpr (Rows > r) if (accumulate) { \
    low##r = _mm256_loadu_ps(y + r * y_stride); high##r = _mm256_loadu_ps(y + r * y_stride + 8); }
#define MM_FMA(r) if constexpr (Rows > r) { const __m256 a = _mm256_broadcast_ss(xk + r * x_stride); \
    low##r = _mm256_fmadd_ps(a, b0, low##r); high##r = _mm256_fmadd_ps(a, b1, high##r); }
#define MM_STORE(r) if constexpr (Rows > r) { \
    _mm256_storeu_ps(y + r * y_stride, low##r); _mm256_storeu_ps(y + r * y_stride + 8, high##r); }
  MM_ROWS_6(MM_DECLARE)
  MM_ROWS_6(MM_LOAD)
  for (int k = 0; k < depth; ++k, xk += x_step) {
    __m256 b0, b1;
    if constexpr (sizeof(Panel) == 2) {
      // Zeros below each BF16 value make it F32. Pre-Ice Lake Intel has shifts on an FMA port, but shuffles on their own.
      const __m256i row = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(panel + k * kPanel));
      b0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(_mm256_setzero_si256(), row));
      b1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(_mm256_setzero_si256(), row));
    } else {
      b0 = _mm256_loadu_ps(panel + k * kPanel);
      b1 = _mm256_loadu_ps(panel + k * kPanel + 8);
    }
    MM_ROWS_6(MM_FMA)
  }
  MM_ROWS_6(MM_STORE)
#undef MM_DECLARE
#undef MM_LOAD
#undef MM_FMA
#undef MM_STORE
}

template <int Rows = 6, typename Panel>
void avx2_rows(int rows, const Rows2D& x, const Panel* panel, int depth, float* y, size_t y_stride, bool accumulate) {
  if (rows == Rows) return avx2_tile<Rows>(x, panel, depth, y, y_stride, accumulate);
  if constexpr (Rows > 1) avx2_rows<Rows - 1>(rows, x, panel, depth, y, y_stride, accumulate);
}

MM_AVX512 inline __m512 widen16(__m256i bf16) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16), 16));
}

// 1-8 rows x 32 outputs (two panels).
template <int Rows, typename Panel>
MM_AVX512 void avx512_tile(const Rows2D& x, const Panel* p0, const Panel* p1, int depth, float* y, size_t y_stride,
                           bool accumulate) {
  const float* xk = x.data;
  const size_t x_stride = x.row, x_step = x.column;
#define MM_DECLARE(r) __m512 low##r = _mm512_setzero_ps(), high##r = _mm512_setzero_ps();
#define MM_LOAD(r) if constexpr (Rows > r) if (accumulate) { \
    low##r = _mm512_loadu_ps(y + r * y_stride); high##r = _mm512_loadu_ps(y + r * y_stride + 16); }
#define MM_FMA(r) if constexpr (Rows > r) { const __m512 a = _mm512_set1_ps(xk[r * x_stride]); \
    low##r = _mm512_fmadd_ps(a, b0, low##r); high##r = _mm512_fmadd_ps(a, b1, high##r); }
#define MM_STORE(r) if constexpr (Rows > r) { \
    _mm512_storeu_ps(y + r * y_stride, low##r); _mm512_storeu_ps(y + r * y_stride + 16, high##r); }
  MM_ROWS_8(MM_DECLARE)
  MM_ROWS_8(MM_LOAD)
  if constexpr (sizeof(Panel) == 2) {  // BF16 pairs (w[k], w[k + 1]): the low halves are column k, the high ones k + 1
    const __m512i high_halves = _mm512_set1_epi32(int(0xffff0000u));
    for (int k = 0; k < depth; k += 2) {
      const __m512i pair0 = _mm512_loadu_si512(p0 + k * kPanel), pair1 = _mm512_loadu_si512(p1 + k * kPanel);
      {
        const __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(pair0, 16)), b1 = _mm512_castsi512_ps(_mm512_slli_epi32(pair1, 16));
        MM_ROWS_8(MM_FMA)
        xk += x_step;
      }
      const __m512 b0 = _mm512_castsi512_ps(_mm512_and_si512(pair0, high_halves)), b1 = _mm512_castsi512_ps(_mm512_and_si512(pair1, high_halves));
      MM_ROWS_8(MM_FMA)
      xk += x_step;
    }
  } else {
    for (int k = 0; k < depth; ++k, xk += x_step) {
      const __m512 b0 = _mm512_loadu_ps(p0 + k * kPanel), b1 = _mm512_loadu_ps(p1 + k * kPanel);
      MM_ROWS_8(MM_FMA)
    }
  }
  MM_ROWS_8(MM_STORE)
#undef MM_DECLARE
#undef MM_LOAD
#undef MM_FMA
#undef MM_STORE
}

template <int Rows = 8, typename Panel>
void avx512_rows(int rows, const Rows2D& x, const Panel* p0, const Panel* p1, int depth, float* y, size_t y_stride,
                 bool accumulate) {
  if (rows == Rows) return avx512_tile<Rows>(x, p0, p1, depth, y, y_stride, accumulate);
  if constexpr (Rows > 1) avx512_rows<Rows - 1>(rows, x, p0, p1, depth, y, y_stride, accumulate);
}

// Transposes 16x16 32-bit elements.
MM_AVX512 inline void transpose16(__m512i r[16]) {
  __m512i t[16];
  for (int i = 0; i < 16; i += 2) {
    t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
    t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
  }
  for (int i = 0; i < 16; i += 4) {
    r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
    r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
    r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
    r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
  }
  for (int i = 0; i < 16; i += 8) {
    for (int j = 0; j < 4; ++j) {
      t[i + j] = _mm512_shuffle_i32x4(r[i + j], r[i + j + 4], 0x88);
      t[i + j + 4] = _mm512_shuffle_i32x4(r[i + j], r[i + j + 4], 0xdd);
    }
  }
  for (int j = 0; j < 8; ++j) {
    r[j] = _mm512_shuffle_i32x4(t[j], t[j + 8], 0x88);
    r[j + 8] = _mm512_shuffle_i32x4(t[j], t[j + 8], 0xdd);
  }
}

MM_AVX512 inline __mmask32 first_columns(int64_t count) { return count >= 32 ? 0xffffffffu : (1u << count) - 1; }

// One BF16 weight panel in pairs, [k / 2][16 outputs][2]: what AMX tiles and VDPBF16PS read, and cheap to widen to F32.
MM_AVX512 void pack_pairs(const ggml_bf16_t* w, size_t stride, int outputs, int depth, char* pairs) {
  for (int k = 0; k < depth; k += kTileDepth) {
    __m512i rows[16];
    for (int i = 0; i < 16; ++i)
      rows[i] = i < outputs ? _mm512_maskz_loadu_epi16(first_columns(depth - k), w + i * stride + k) : _mm512_setzero_si512();
    transpose16(rows);
    for (int i = 0; i < 16; ++i) _mm512_storeu_si512(pairs + k * 32 + i * 64, rows[i]);
  }
}

#ifdef MM_CPU_GEMM_BF16
// 32 floats as BF16, and what that rounding dropped, again as BF16.
MM_BF16 inline void split(__m512 x0, __m512 x1, __m512i& rounded, __m512i& remainder) {
  rounded = (__m512i)_mm512_cvtne2ps_pbh(x1, x0);
  const __m512 r0 = widen16(_mm512_castsi512_si256(rounded)), r1 = widen16(_mm512_extracti64x4_epi64(rounded, 1));
  remainder = (__m512i)_mm512_cvtne2ps_pbh(_mm512_sub_ps(x1, r1), _mm512_sub_ps(x0, r0));
}
MM_BF16 inline void split(const float* x, __mmask32 mask, __m512i& rounded, __m512i& remainder) {
  split(_mm512_maskz_loadu_ps(__mmask16(mask), x), _mm512_maskz_loadu_ps(__mmask16(mask >> 16), x + 16), rounded, remainder);
}

// The activation tiles of `rows` x `depth` elements: for every 16 rows and 32 columns one tile of rounded values and, for
// two terms, one of remainders. Missing rows and columns are zero.
MM_BF16 void pack_activations(const Rows2D& x, int64_t rows, int depth, int terms, char* tiles) {
  const int columns = (depth + kTileDepth - 1) / kTileDepth;
  const size_t tile_bytes = size_t(terms) * kTileBytes;
  for (int64_t group = 0; group < rows; group += kPanel, tiles += columns * tile_bytes) {
    const int count = int(std::min<int64_t>(kPanel, rows - group));
    if (count < kPanel) std::memset(tiles, 0, columns * tile_bytes);
    for (int column = 0; column < columns; ++column) {
      const int k = column * kTileDepth;
      char* tile = tiles + column * tile_bytes;
      __m512i halves[2][16];
      if (x.column != 1) {  // rows are adjacent (x.row == 1): transpose 16 x 32 elements
        const auto lanes = __mmask16((1u << count) - 1);
        for (int i = 0; i < 32; ++i)
          halves[i / 16][i % 16] = k + i < depth ? _mm512_maskz_loadu_epi32(lanes, x.data + group + (k + i) * x.column)
                                                 : _mm512_setzero_si512();
        transpose16(halves[0]);
        transpose16(halves[1]);
      }
      for (int row = 0; row < count; ++row) {
        __m512i rounded, remainder;
        if (x.column == 1) split(x.data + (group + row) * x.row + k, first_columns(depth - k), rounded, remainder);
        else split(_mm512_castsi512_ps(halves[0][row]), _mm512_castsi512_ps(halves[1][row]), rounded, remainder);
        _mm512_storeu_si512(tile + row * 64, rounded);
        if (terms == 2) _mm512_storeu_si512(tile + kTileBytes + row * 64, remainder);
      }
    }
  }
}

// Half a tile of rounded activations (8 rows) x 32 outputs, one BF16 dot product per pair and output.
MM_BF16 void bf16_tile(const char* x, const char* const w[2], int columns, float* y, size_t y_stride, bool accumulate) {
#define MM_LOAD(r) __m512 low##r = accumulate ? _mm512_loadu_ps(y + r * y_stride) : _mm512_setzero_ps(); \
    __m512 high##r = accumulate ? _mm512_loadu_ps(y + r * y_stride + 16) : _mm512_setzero_ps();
#define MM_DOT(r) { int32_t pair; std::memcpy(&pair, x + r * 64 + k * 4, sizeof(pair)); \
    const auto a = (__m512bh)_mm512_set1_epi32(pair); \
    low##r = _mm512_dpbf16_ps(low##r, a, b0); high##r = _mm512_dpbf16_ps(high##r, a, b1); }
#define MM_STORE(r) _mm512_storeu_ps(y + r * y_stride, low##r); _mm512_storeu_ps(y + r * y_stride + 16, high##r);
  MM_ROWS_8(MM_LOAD)
  for (int column = 0; column < columns; ++column, x += kTileBytes) {
    for (int k = 0; k < 16; ++k) {
      const size_t offset = size_t(column) * kTileBytes + k * 64;
      const auto b0 = (__m512bh)_mm512_loadu_si512(w[0] + offset), b1 = (__m512bh)_mm512_loadu_si512(w[1] + offset);
      MM_ROWS_8(MM_DOT)
    }
  }
  MM_ROWS_8(MM_STORE)
#undef MM_LOAD
#undef MM_DOT
#undef MM_STORE
}

// One F32 weight panel as tiles of rounded values and tiles of remainders, in the pair order of pack_pairs.
MM_BF16 void pack_split_pairs(const float* w, size_t stride, int outputs, int depth, char* rounded, char* remainder) {
  for (int k = 0; k < depth; k += kTileDepth) {
    const auto mask = first_columns(depth - k);
    __m512i high[16], low[16];
    for (int i = 0; i < 16; ++i) {
      if (i < outputs) split(w + i * stride + k, mask, high[i], low[i]);
      else high[i] = low[i] = _mm512_setzero_si512();
    }
    transpose16(high);
    transpose16(low);
    for (int i = 0; i < 16; ++i) {
      _mm512_storeu_si512(rounded + k * 32 + i * 64, high[i]);
      _mm512_storeu_si512(remainder + k * 32 + i * 64, low[i]);
    }
  }
}

// 16 or 32 rows x 32 outputs: tiles 0-3 accumulate, 4-5 hold activations, 6-7 weights. The products are rounded x weight
// and, for two activation terms, remainder x weight, plus rounded x weight remainder for F32 weights; remainder x
// remainder is below 2^-17.
template <bool TwoGroups, int Terms, bool SplitWeights>
MM_AMX void amx_tile(const char* x0, const char* x1, const char* const w[2], const char* const r[2], int columns, float* y,
                     size_t y_stride, bool accumulate) {
#define MM_MULTIPLY() \
  _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); \
  if constexpr (TwoGroups) { _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
  const size_t bytes = y_stride * sizeof(float);
  auto* lower = y + kPanel * y_stride;
  if (accumulate) {
    _tile_loadd(0, y, bytes); _tile_loadd(1, y + 16, bytes);
    if constexpr (TwoGroups) { _tile_loadd(2, lower, bytes); _tile_loadd(3, lower + 16, bytes); }
  } else {
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
  }
  for (int column = 0; column < columns; ++column) {
    const size_t a = size_t(column) * Terms * kTileBytes, b = size_t(column) * kTileBytes;
    _tile_loadd(6, w[0] + b, 64); _tile_loadd(7, w[1] + b, 64);
    if constexpr (Terms == 2) {
      _tile_loadd(4, x0 + a + kTileBytes, 64);
      if constexpr (TwoGroups) _tile_loadd(5, x1 + a + kTileBytes, 64);
      MM_MULTIPLY()
    }
    _tile_loadd(4, x0 + a, 64);
    if constexpr (TwoGroups) _tile_loadd(5, x1 + a, 64);
    MM_MULTIPLY()
    if constexpr (SplitWeights) {
      _tile_loadd(6, r[0] + b, 64); _tile_loadd(7, r[1] + b, 64);
      MM_MULTIPLY()
    }
  }
  _tile_stored(0, y, bytes); _tile_stored(1, y + 16, bytes);
  if constexpr (TwoGroups) { _tile_stored(2, lower, bytes); _tile_stored(3, lower + 16, bytes); }
#undef MM_MULTIPLY
}

MM_AMX void configure_tiles() {
  alignas(64) struct {
    uint8_t palette = 1, start_row = 0, reserved[14]{};
    uint16_t row_bytes[16]{};
    uint8_t rows[16]{};
  } config;
  static_assert(sizeof(config) == 64);
  for (int i = 0; i < 8; ++i) { config.row_bytes[i] = 64; config.rows[i] = 16; }
  _tile_loadconfig(&config);
}

MM_AMX void release_tiles() { _tile_release(); }

// CPUID leaf 7: EDX bit 22 is AMX-BF16, bit 24 AMX-TILE (older compilers have no __builtin_cpu_supports name for them).
// Linux grants the 8 KiB tile state per process, on request (ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA).
bool amx_available() {
  constexpr unsigned kTileBits = 1u << 22 | 1u << 24;
  unsigned a = 0, b = 0, c = 0, d = 0;
  return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d & kTileBits) == kTileBits && syscall(SYS_arch_prctl, 0x1023, 18) == 0;
}
#endif

// Copies `rows` x `depth` elements of one group for the FMA kernels: [k][group_rows].
void pack_group(const float* x, size_t stride, int rows, int group_rows, int depth, float* group) {
  for (int k = 0; k < depth; ++k, group += group_rows)
    for (int row = 0; row < group_rows; ++row) group[row] = row < rows ? x[row * stride + k] : 0.0f;
}

void pack_input_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto mode = mode_of(userdata);
  const auto* input = output->src[0];
  const InputLayout layout(input, mode);
  const size_t stride = input->nb[1] / sizeof(float);
  const int64_t items = layout.batch * layout.blocks() * layout.groups();
  for (int64_t item = items * thread / threads; item < items * (thread + 1) / threads; ++item) {
    const int64_t group = item % layout.groups(), block = item / layout.groups() % layout.blocks();
    const int64_t b = item / layout.groups() / layout.blocks(), first = block * layout.block_depth;
    const auto* x = reinterpret_cast<const float*>(static_cast<const char*>(input->data) + b * input->nb[2]) +
                    group * layout.rows * stride + first;
    const int rows = int(std::min<int64_t>(layout.rows, layout.tokens - group * layout.rows));
    const int depth = int(std::min<int64_t>(layout.block_depth, layout.depth - first));
    char* target = static_cast<char*>(output->data) + layout.offset(b, block, group);
#ifdef MM_CPU_GEMM_BF16
    if (mode.tiles()) {
      pack_activations({x, stride, 1, 0}, rows, depth, mode.terms(), target);
      continue;
    }
#endif
    pack_group(x, stride, rows, layout.rows, depth, reinterpret_cast<float*>(target));
  }
}

// Thread-local scratch, aligned to a cache line, that grows to the largest block a thread has seen.
float* scratch(int slot, size_t count) {
  static constexpr std::align_val_t kAlignment{64};
  struct Free { void operator()(void* data) const { ::operator delete(data, kAlignment); } };
  static thread_local std::unique_ptr<void, Free> buffers[5];
  static thread_local size_t sizes[5]{};
  if (sizes[slot] < count) {
    buffers[slot].reset();
    buffers[slot].reset(::operator new(count * sizeof(float), kAlignment));
    sizes[slot] = count;
  }
  return static_cast<float*>(buffers[slot].get());
}

// The weight panels one thread packs for a product: two of 256 x 16 floats, or two of rounded and remainder tiles.
struct alignas(64) Panels {
  float floats[2][256 * kPanel];
  char tiles[2][2][kMaxTileDepth * 2 * kPanel];
};

// Weights of one product: output m has its depth values at data + m * stride, or whole panels in the kernel's order. For
// packed F32 weights the BF16 tiles of the remainders are at `remainder`, in the order of the rounded ones at `data`.
template <typename Weight>
struct Weights {
  const Weight* data;
  size_t stride;
  int64_t outputs;
  bool packed;
  const char* remainder = nullptr;
};

// One token block x one depth block starting at k0: y[row][m] (+)= sum_k x[row][k] * w[m][k0 + k], for the output tiles
// first..last. The activations are `tiles` in the modes that read tiles, else `x`.
template <typename Weight>
void gemm_block(Mode mode, const Weights<Weight>& weights, int64_t k0, int depth, const Rows2D& x, const char* tiles,
                int64_t rows, int64_t first, int64_t last, float* y, size_t y_stride) {
  auto& panels = *reinterpret_cast<Panels*>(scratch(4, sizeof(Panels) / sizeof(float)));
  constexpr int kEdge = 32;
  alignas(64) float edge[kEdge * kEdge];  // register tiles that overhang the output
  const auto size = blocking(mode);
  const bool accumulate = k0 > 0;
  for (int64_t c = first; c < last; ++c) {
    const int width = int(std::min<int64_t>(size.outputs, weights.outputs - c * size.outputs));
    const Weight* direct[2];  // panels packed ahead, see pack_rows
    const char *rounded[2], *remainder[2];
    for (int j = 0; j < size.outputs / kPanel; ++j) {
      const auto* w = weights.data + (c * size.outputs + j * kPanel) * weights.stride;
      const int count = std::clamp(width - j * kPanel, 0, kPanel);
      direct[j] = w + k0 * kPanel;
      if (weights.packed) {  // BF16 pairs take 2 bytes per value whatever the type of the weights
        const size_t offset = ((c * size.outputs + j * kPanel) * weights.stride + k0 * kPanel) * sizeof(ggml_bf16_t);
        rounded[j] = reinterpret_cast<const char*>(weights.data) + offset;
        remainder[j] = weights.remainder ? weights.remainder + offset : nullptr;
        continue;
      }
      rounded[j] = panels.tiles[j][0];
      remainder[j] = panels.tiles[j][1];
#ifdef MM_CPU_GEMM_BF16
      if (mode.tiles()) {
        if constexpr (sizeof(Weight) == 2) pack_pairs(w + k0, weights.stride, count, depth, panels.tiles[j][0]);
        else pack_split_pairs(w + k0, weights.stride, count, depth, panels.tiles[j][0], panels.tiles[j][1]);
        continue;
      }
#endif
      pack_panel(w + k0, weights.stride, depth, count, panels.floats[j]);
    }
    for (int64_t n = 0; n < rows; n += size.rows) {
      const int height = int(std::min<int64_t>(size.rows, rows - n));
      float* target = y + n * y_stride + c * size.outputs;
      const bool whole = width == size.outputs && (!mode.tiles() || height % kPanel == 0);
      float* out = whole ? target : edge;
      const size_t stride = whole ? y_stride : size_t(kEdge);
      if (!whole && accumulate)
        for (int r = 0; r < height; ++r) std::memcpy(edge + r * kEdge, target + r * y_stride, width * sizeof(float));
      const Rows2D xn{x.data + n * x.tile, x.row, x.column, x.tile};
      if (mode.tiles()) {
#ifdef MM_CPU_GEMM_BF16
        const int columns = (depth + kTileDepth - 1) / kTileDepth;
        const size_t group_bytes = size_t(columns) * mode.terms() * kTileBytes;
        const auto* x0 = tiles + n / kPanel * group_bytes;
        constexpr bool split = sizeof(Weight) == 4;
        if (mode.kernel != CpuGemm::amx)
          for (int half = 0; half < kPanel; half += 8) bf16_tile(x0 + half * 64, rounded, columns, out + half * stride, stride, accumulate);
        else if (mode.rounded)
          (height > kPanel ? amx_tile<true, 1, split> : amx_tile<false, 1, split>)(x0, x0 + group_bytes, rounded, remainder, columns, out, stride, accumulate);
        else
          (height > kPanel ? amx_tile<true, 2, split> : amx_tile<false, 2, split>)(x0, x0 + group_bytes, rounded, remainder, columns, out, stride, accumulate);
#endif
      } else if (mode.kernel == CpuGemm::avx512) {
        if (weights.packed) avx512_rows(height, xn, direct[0], direct[1], depth, out, stride, accumulate);
        else avx512_rows(height, xn, panels.floats[0], panels.floats[1], depth, out, stride, accumulate);
      } else {
        if (weights.packed) avx2_rows(height, xn, direct[0], depth, out, stride, accumulate);
        else avx2_rows(height, xn, panels.floats[0], depth, out, stride, accumulate);
      }
      if (!whole)
        for (int r = 0; r < height; ++r) std::memcpy(target + r * y_stride, edge + r * kEdge, width * sizeof(float));
    }
  }
}

// Tokens per block, near size.tokens. Every block streams all weights from memory, so a few left-over tokens are spread
// over the other blocks instead of getting their own.
int64_t token_step(const Blocking& size, int64_t tokens) {
  const int64_t blocks = std::max<int64_t>(1, (tokens + size.tokens / 2) / size.tokens);
  return ((tokens + blocks - 1) / blocks + size.rows - 1) / size.rows * size.rows;
}

template <typename Weight>
void gemm(ggml_tensor* output, Mode mode, int thread, int threads) {
  const auto* weight = output->src[0];
  const auto* source = output->src[1];
  const auto* input = source->src[0];
  const auto size = blocking(mode);
  const InputLayout layout(input, mode);
  const int64_t depth = input->ne[0], tokens = input->ne[1], batch = input->ne[2], outputs = weight->ne[1];
  const size_t y_stride = output->nb[1] / sizeof(float);
  // Work items are (batch, token block, output tile), output tiles innermost: each thread takes a contiguous range, so
  // it reuses one token block across its panels.
  const int64_t step = token_step(size, tokens), blocks = (tokens + step - 1) / step;
  const int64_t columns = (outputs + size.outputs - 1) / size.outputs;
  const int64_t items = batch * blocks * columns, first = items * thread / threads, last = items * (thread + 1) / threads;
  for (int64_t group = first / columns; group * columns < last; ++group) {
    const int64_t b = group / blocks, n0 = group % blocks * step, n1 = std::min(tokens, n0 + step);
    const Weights<Weight> weights{reinterpret_cast<const Weight*>(static_cast<const char*>(weight->data) + b * weight->nb[2]),
                                  weight->nb[1] / sizeof(Weight), outputs, cpu_gemm_packed_weight(weight)};
    auto* y = reinterpret_cast<float*>(static_cast<char*>(output->data) + b * output->nb[2]) + n0 * y_stride;
    // Depth blocks outside output tiles: one depth slice of the token block is reused across this thread's panels.
    for (int64_t k0 = 0; k0 < depth; k0 += size.depth) {
      const auto* packed = static_cast<const char*>(source->data) + layout.offset(b, k0 / size.depth, n0 / layout.rows);
      const int block_depth = int(std::min<int64_t>(size.depth, depth - k0));
      const Rows2D slivers{reinterpret_cast<const float*>(packed), 1, size_t(size.rows), size_t(block_depth)};
      gemm_block(mode, weights, k0, block_depth, slivers, packed, n1 - n0,
                 std::max(first, group * columns) - group * columns, std::min(last, (group + 1) * columns) - group * columns,
                 y, y_stride);
    }
  }
}

// AMX needs its tile configuration loaded while a thread runs tile products.
struct TileScope {
  explicit TileScope(CpuGemm kernel) : amx(kernel == CpuGemm::amx) {
#ifdef MM_CPU_GEMM_BF16
    if (amx) configure_tiles();
#endif
  }
  ~TileScope() {
#ifdef MM_CPU_GEMM_BF16
    if (amx) release_tiles();
#endif
  }
  const bool amx;
};

void gemm_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto mode = mode_of(userdata);
  const TileScope scope(mode.kernel);
  if (output->src[0]->type == GGML_TYPE_BF16) gemm<ggml_bf16_t>(output, mode, thread, threads);
  else gemm<float>(output, mode, thread, threads);
}

// gemm_block for activations that only this thread reads. Adjacent rows (x.row == 1) are copied into one sliver per
// register tile, so that the FMA kernels read them in order.
void gemm_rows(Mode mode, const Weights<float>& weights, int64_t k0, int depth, Rows2D x, int64_t rows, int64_t first,
               int64_t last, float* y, size_t y_stride) {
  const char* tiles = nullptr;
  if (!mode.tiles() && x.column != 1) {
    const int height = blocking(mode).rows;
    auto* slivers = scratch(0, (rows + height) * depth);
    for (int64_t n = 0; n < rows; n += height)
      for (int k = 0; k < depth; ++k)
        std::memcpy(slivers + n * depth + k * height, x.data + n + k * x.column, std::min<int64_t>(height, rows - n) * sizeof(float));
    x = {slivers, 1, size_t(height), size_t(depth)};
  }
#ifdef MM_CPU_GEMM_BF16
  if (mode.tiles()) {
    auto* packed = reinterpret_cast<char*>(scratch(0, (rows + kPanel - 1) / kPanel * kPanel * size_t(depth + kTileDepth)));
    pack_activations(x, rows, depth, mode.terms(), packed);
    tiles = packed;
  }
#endif
  gemm_block(mode, weights, k0, depth, x, tiles, rows, first, last, y, y_stride);
}

struct ConvolutionParams {
  uint32_t kernel : 8, stride : 8, padding : 8;
};

// Patches are gathered one cache block at a time, [k][pixel] in the kernel's depth order (channel, y, x), so no im2col
// buffer of (kernel area x channels) values per pixel is ever written to memory.
void convolution_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  ConvolutionParams params;
  const auto bits = uint32_t(reinterpret_cast<uintptr_t>(userdata));
  std::memcpy(&params, &bits, sizeof(params));
  const Mode mode{CpuGemm(params.kernel), false};
  const TileScope scope(mode.kernel);
  const auto *weight = output->src[0], *bias = output->src[1], *input = output->src[2];
  const int64_t kw = weight->ne[0], kh = weight->ne[1], channels = weight->ne[2], outputs = weight->ne[3];
  const int64_t width = input->ne[0], height = input->ne[1], out_width = output->ne[0], pixels = out_width * output->ne[1];
  const int64_t depth = kw * kh * channels, stride = params.stride, padding = params.padding;
  const auto size = blocking(mode);
  const auto* x = static_cast<const float*>(input->data);
  const auto* b = static_cast<const float*>(bias->data);
  auto* y = static_cast<float*>(output->data);
  const Weights<float> weights{static_cast<const float*>(weight->data), size_t(depth), outputs, false};
  // As in gemm(): small images with many channels are one pixel block, so threads also share out its output tiles.
  const int64_t blocks = (pixels + size.tokens - 1) / size.tokens, columns = (outputs + size.outputs - 1) / size.outputs;
  const int64_t items = blocks * columns, first = items * thread / threads, last = items * (thread + 1) / threads;
  for (int64_t block = first / columns; block * columns < last; ++block) {
    const int64_t n0 = block * size.tokens, count = std::min<int64_t>(size.tokens, pixels - n0);
    const int64_t c0 = std::max(first, block * columns) - block * columns, c1 = std::min(last, (block + 1) * columns) - block * columns;
    float* rows = scratch(1, size.tokens * outputs);
    for (int64_t k0 = 0; k0 < depth; k0 += size.depth) {
      const int block_depth = int(std::min<int64_t>(size.depth, depth - k0));
      float* patches = scratch(2, size.tokens * size.depth);
      for (int k = 0; k < block_depth; ++k) {
        const int64_t c = (k0 + k) / (kw * kh), dy = (k0 + k) / kw % kh - padding, dx = (k0 + k) % kw - padding;
        float* patch = patches + k * size.tokens;
        for (int64_t n = 0; n < count;) {  // runs of pixels in one output row
          const int64_t row = (n0 + n) / out_width, column = (n0 + n) % out_width;
          const int64_t run = std::min(out_width - column, count - n), sy = row * stride + dy;
          const float* source = x + (c * height + sy) * width;
          const bool inside = sy >= 0 && sy < height;
          if (inside && stride == 1) {
            const int64_t left = std::clamp<int64_t>(-(column + dx), 0, run), right = std::clamp<int64_t>(width - (column + dx), left, run);
            std::fill(patch + n, patch + n + left, 0.0f);
            std::memcpy(patch + n + left, source + column + dx + left, (right - left) * sizeof(float));
            std::fill(patch + n + right, patch + n + run, 0.0f);
          } else {
            for (int64_t i = 0; i < run; ++i) {
              const int64_t sx = (column + i) * stride + dx;
              patch[n + i] = inside && sx >= 0 && sx < width ? source[sx] : 0.0f;
            }
          }
          n += run;
        }
      }
      const Rows2D block_rows{patches, 1, size_t(size.tokens), 1};
      gemm_rows(mode, weights, k0, block_depth, block_rows, count, c0, c1, rows, size_t(outputs));
    }
    constexpr int64_t kBlock = 16;
    for (int64_t m0 = c0 * size.outputs; m0 < std::min(outputs, c1 * size.outputs); m0 += kBlock)
      for (int64_t n = 0; n < count; ++n)
        for (int64_t m = m0; m < std::min(outputs, m0 + kBlock); ++m) y[m * pixels + n0 + n] = rows[n * outputs + m] + b[m];
  }
}

// 16 weight rows in place: [row][k] -> [k][row] for AVX2, with rows 4-7 and 8-11 swapped so that unpacking within 128-bit
// lanes gives rows 0-7 and 8-15, or the pairs of pack_pairs.
void pack_rows(CpuGemm kernel, ggml_bf16_t* rows, int64_t depth, std::vector<ggml_bf16_t>& copy) {
  copy.assign(rows, rows + kPanel * depth);
  if (kernel != CpuGemm::avx2) return pack_pairs(copy.data(), depth, kPanel, int(depth), reinterpret_cast<char*>(rows));
  constexpr std::array<int, kPanel> kLaneOrder{0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15};
  constexpr int64_t kBlock = 16;
  for (int64_t k0 = 0; k0 < depth; k0 += kBlock)
    for (int row = 0; row < kPanel; ++row)
      for (int64_t k = k0; k < std::min(depth, k0 + kBlock); ++k) rows[k * kPanel + kLaneOrder[row]] = copy[row * depth + k];
}

}  // namespace
#endif

std::vector<CpuGemm> cpu_gemm_kernels() {
  std::vector<CpuGemm> kernels;
#ifdef MM_CPU_GEMM
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) kernels.push_back(CpuGemm::avx2);
  if (!kernels.empty() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl"))
    kernels.push_back(CpuGemm::avx512);
#ifdef MM_CPU_GEMM_BF16
  if (kernels.size() == 2 && __builtin_cpu_supports("avx512bf16") && amx_available())
    kernels.push_back(CpuGemm::amx);
#endif
#endif
  return kernels;
}

CpuGemm cpu_gemm_kernel() {
  static const CpuGemm kernel = [] {
    const auto kernels = cpu_gemm_kernels();
    const auto best = kernels.empty() ? CpuGemm::none : kernels.back();
    const char* value = std::getenv("MM_QWEN_IMAGE_CPU_GEMM");
    const std::string_view limit = value ? value : "";
    if (limit == "0") return CpuGemm::none;
    if (limit == "avx2") return std::min(best, CpuGemm::avx2);
    if (limit == "avx512") return std::min(best, CpuGemm::avx512);
    return best;
  }();
  return kernel;
}

bool cpu_gemm_reads(const ggml_tensor* weight) {
  // Views get their buffer only at allocation, so check the viewed tensor (a reshaped GPU VAE kernel has device data).
  // Weights without any buffer are host pointers into a mapped GGUF (streamed text layers on the CPU).
  const auto* source = weight->view_src ? weight->view_src : weight;
  return cpu_gemm_kernel() != CpuGemm::none && weight->data && (!source->buffer || ggml_backend_buffer_is_host(source->buffer));
}

bool cpu_gemm_rounds([[maybe_unused]] CpuGemm kernel) {
#ifdef MM_CPU_GEMM_BF16
  if (kernel == CpuGemm::amx) return true;
  // Intel runs one VDPBF16PS per cycle, half the rate of its FP32 FMA; AMD runs both at the same rate.
  return kernel == CpuGemm::avx512 && __builtin_cpu_supports("avx512bf16") && __builtin_cpu_is("amd");
#endif
  return false;
}

// A packed input is I8 [bytes per term, terms]; F32 values count as two terms of two bytes.
bool cpu_gemm_packed_input(const ggml_tensor* input) { return input->op == GGML_OP_CUSTOM && input->type == GGML_TYPE_I8; }

#ifdef MM_CPU_GEMM
ggml_tensor* cpu_gemm_pack_input(ggml_context* context, CpuGemm kernel, ggml_tensor* input, bool rounded) {
  const Mode mode{kernel, rounded && cpu_gemm_rounds(kernel)};
  return ggml_custom_4d(context, GGML_TYPE_I8, InputLayout(input, mode).bytes() / mode.terms(), mode.terms(), 1, 1, &input, 1,
                        pack_input_op, GGML_N_TASKS_MAX, userdata_of(mode));
}

void cpu_gemm_pack_weight(CpuGemm kernel, ggml_tensor* weight) {
  if (kernel == CpuGemm::none || weight->type != GGML_TYPE_BF16 || !ggml_is_contiguous(weight) || weight->extra ||
      weight->ne[0] % kTileDepth || weight->ne[1] % (2 * kPanel) || weight->ne[2] != 1 || weight->ne[3] != 1)
    return;
  const int64_t depth = weight->ne[0];
  auto* data = static_cast<ggml_bf16_t*>(weight->data);
  std::vector<ggml_bf16_t> copy;
  for (int64_t row = 0; row < weight->ne[1]; row += kPanel) pack_rows(kernel, data + row * depth, depth, copy);
  weight->extra = const_cast<char*>(&kPacked);
}

ggml_tensor* cpu_conv_2d(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input,
                         int stride, int padding) {
  const auto side = [&](int axis) { return (input->ne[axis] + 2 * padding - weight->ne[axis]) / stride + 1; };
  const ConvolutionParams params{uint32_t(kernel), uint32_t(stride), uint32_t(padding)};
  uint32_t bits = 0;
  std::memcpy(&bits, &params, sizeof(params));
  ggml_tensor* args[] = {weight, bias, input};
  return ggml_custom_4d(context, GGML_TYPE_F32, side(0), side(1), weight->ne[3], 1, args, 3, convolution_op,
                        GGML_N_TASKS_MAX, reinterpret_cast<void*>(uintptr_t(bits)));
}

ggml_tensor* cpu_gemm(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* input) {
  if (!cpu_gemm_packed_input(input)) input = cpu_gemm_pack_input(context, kernel, input);
  const auto* rows = input->src[0];
  ggml_tensor* args[] = {weight, input};
  return ggml_custom_4d(context, GGML_TYPE_F32, weight->ne[1], rows->ne[1], weight->ne[2], 1, args, 2, gemm_op,
                        GGML_N_TASKS_MAX, userdata_of({kernel, input->ne[1] == 1}));
}

#else  // no kernels, so cpu_gemm_kernel() is none and the operations are never used
ggml_tensor* cpu_gemm_pack_input(ggml_context*, CpuGemm, ggml_tensor*, bool) { return nullptr; }
void cpu_gemm_pack_weight(CpuGemm, ggml_tensor*) {}
ggml_tensor* cpu_conv_2d(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*, ggml_tensor*, int, int) { return nullptr; }
ggml_tensor* cpu_gemm(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*) { return nullptr; }
#endif

}  // namespace vc::media
