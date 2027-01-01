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
#include <type_traits>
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
#if defined(__aarch64__) && defined(__linux__)  // cpu_gemm_neon.cc
#include <asm/hwcap.h>
#include <sys/auxv.h>
#define MM_CPU_GEMM_ARM 1
#endif

namespace vc::media {
namespace {
// Marks (in ggml_tensor::extra) weights that cpu_gemm_pack_weight has put in panel order.
constexpr char kPacked = 0;
}  // namespace

bool cpu_gemm_packed_weight(const ggml_tensor* weight) {
  return (weight->view_src ? weight->view_src : weight)->extra == &kPacked;
}

ggml_tensor* cpu_packed_mul_mat(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  if (!cpu_gemm_packed_weight(weight)) return ggml_mul_mat(context, weight, input);
  const auto kernel = cpu_gemm_kernel();
  return cpu_gemm(context, kernel, weight, cpu_gemm_pack_input(context, kernel, input, true));
}

#ifdef MM_CPU_GEMM
namespace {

#define MM_AVX2 __attribute__((target("avx2,fma,f16c")))
#define MM_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#define MM_BF16 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16")))
#define MM_AMX __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,amx-tile,amx-bf16")))

constexpr int kPanel = 16;        // outputs per weight panel, rows per AMX tile
constexpr int kTileDepth = 32;    // depth per AMX tile
constexpr int kTileBytes = 1024;  // 16 rows of 64 bytes

struct Mode {
  CpuGemm kernel;
  bool rounded;         // activations rounded to BF16, and read as BF16
  bool bfloat = false;  // the same rounding, for kernels that read F32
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

// A product in BF16 arithmetic, with the kernel's own BF16 mode if it has one.
Mode bfloat_mode(CpuGemm kernel, bool bfloat) {
  const bool rounded = bfloat && cpu_gemm_rounds(kernel);
  return {kernel, rounded, bfloat && !rounded};
}

void* userdata_of(Mode mode) {
  return reinterpret_cast<void*>(uintptr_t(mode.kernel) | uintptr_t(mode.rounded) << 8 | uintptr_t(mode.bfloat) << 9);
}
Mode mode_of(void* userdata) {
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  return {CpuGemm(bits & 0xff), (bits >> 8 & 1) != 0, (bits >> 9 & 1) != 0};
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
  InputLayout(int64_t depth, int64_t tokens, int64_t batch, Mode mode) : depth(depth), tokens(tokens), batch(batch) {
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

// What a packed input tells about itself, after ggml's own parameters of a custom operation.
constexpr size_t kBfloatParam = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1, kTokensParam = kBfloatParam - 1;
int64_t tokens_of(const ggml_tensor* packed) { return packed->op_params[kTokensParam]; }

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
MM_AVX2 inline __m256 load8(const ggml_fp16_t* x) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x))); }
inline float widen(float value) { return value; }
inline float widen(ggml_bf16_t value) { return ggml_bf16_to_fp32(value); }
inline float widen(ggml_fp16_t value) { return ggml_fp16_to_fp32(value); }

// Rounds FP32 values to BF16 (to nearest, ties to even); they stay FP32.
MM_AVX2 inline __m256 round_bf16(__m256 x) {
  const __m256i bits = _mm256_castps_si256(x);
  const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
  const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7fff)), odd);
  return _mm256_castsi256_ps(_mm256_and_si256(sum, _mm256_set1_epi32(int(0xffff0000u))));
}
MM_AVX2 void round_values(float* x, int64_t count) {
  int64_t i = 0;
  for (; i + 8 <= count; i += 8) _mm256_storeu_ps(x + i, round_bf16(_mm256_loadu_ps(x + i)));
  for (; i < count; ++i) x[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(x[i]));
}

// Quantised weights are read as bytes; one cache block of them at a time becomes F32: `rows` rows, from column k0 on.
struct Q8Block {  // GGUF Q8_0 block: FP16 scale, 32 signed bytes
  uint16_t scale;
  int8_t values[32];
};
MM_AVX2 void expand_rows(ggml_type type, const uint8_t* w, size_t stride, int64_t k0, int rows, int depth, float* y) {
  w += ggml_row_size(type, k0);
  if (type != GGML_TYPE_Q8_0) {
    const auto to_float = ggml_get_type_traits(type)->to_float;
    for (int row = 0; row < rows; ++row) to_float(w + row * stride, y + row * depth, depth);
    return;
  }
  for (int row = 0; row < rows; ++row) {
    const auto* block = reinterpret_cast<const Q8Block*>(w + row * stride);
    for (int k = 0; k < depth; k += 32, ++block, y += 32) {
      const __m256 scale = _mm256_set1_ps(_cvtsh_ss(block->scale));
      for (int i = 0; i < 32; i += 8) {
        const __m256i q = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(block->values + i)));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale));
      }
    }
  }
}

// panel[k][j] = w[j][k] for `rows` (<= 16) weight rows and `depth` columns; BF16 and F16 widen exactly to F32. Missing rows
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
MM_BF16 inline void split(const ggml_fp16_t* x, __mmask32 mask, __m512i& rounded, __m512i& remainder) {
  const __m512i halves = _mm512_maskz_loadu_epi16(mask, x);
  split(_mm512_cvtph_ps(_mm512_castsi512_si256(halves)), _mm512_cvtph_ps(_mm512_extracti64x4_epi64(halves, 1)), rounded, remainder);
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

// One F32 weight panel rounded to BF16, in the pair order of pack_pairs.
MM_BF16 void pack_rounded_pairs(const float* w, size_t stride, int outputs, int depth, char* pairs) {
  for (int k = 0; k < depth; k += kTileDepth) {
    const auto mask = first_columns(depth - k);
    __m512i rows[16];
    for (int i = 0; i < 16; ++i) {
      const float* x = w + i * stride + k;
      rows[i] = i < outputs ? (__m512i)_mm512_cvtne2ps_pbh(_mm512_maskz_loadu_ps(__mmask16(mask >> 16), x + 16),
                                                           _mm512_maskz_loadu_ps(__mmask16(mask), x))
                            : _mm512_setzero_si512();
    }
    transpose16(rows);
    for (int i = 0; i < 16; ++i) _mm512_storeu_si512(pairs + k * 32 + i * 64, rows[i]);
  }
}

// One F32 or F16 weight panel as tiles of rounded values and tiles of remainders, in the pair order of pack_pairs.
template <typename Weight>
MM_BF16 void pack_split_pairs(const Weight* w, size_t stride, int outputs, int depth, char* rounded, char* remainder) {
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

// Stores `rows` x `depth` elements as one group and depth block of a packed input.
void store_group(Mode mode, const InputLayout& layout, const float* x, size_t stride, int rows, int depth, char* target) {
#ifdef MM_CPU_GEMM_BF16
  if (mode.tiles()) return pack_activations({x, stride, 1, 0}, rows, depth, mode.terms(), target);
#endif
  pack_group(x, stride, rows, layout.rows, depth, reinterpret_cast<float*>(target));
  if (mode.bfloat) round_values(reinterpret_cast<float*>(target), int64_t(layout.rows) * depth);
}

void pack_input_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto mode = mode_of(userdata);
  const auto* input = output->src[0];
  const InputLayout layout(input->ne[0], input->ne[1], input->ne[2], mode);
  const size_t stride = input->nb[1] / sizeof(float);
  const int64_t items = layout.batch * layout.blocks() * layout.groups();
  for (int64_t item = items * thread / threads; item < items * (thread + 1) / threads; ++item) {
    const int64_t group = item % layout.groups(), block = item / layout.groups() % layout.blocks();
    const int64_t b = item / layout.groups() / layout.blocks(), first = block * layout.block_depth;
    const auto* x = reinterpret_cast<const float*>(static_cast<const char*>(input->data) + b * input->nb[2]) +
                    group * layout.rows * stride + first;
    const int rows = int(std::min<int64_t>(layout.rows, layout.tokens - group * layout.rows));
    const int depth = int(std::min<int64_t>(layout.block_depth, layout.depth - first));
    store_group(mode, layout, x, stride, rows, depth, static_cast<char*>(output->data) + layout.offset(b, block, group));
  }
}

// Thread-local scratch, aligned to a cache line, that grows to the largest block a thread has seen.
float* scratch(int slot, size_t count) {
  static constexpr std::align_val_t kAlignment{64};
  struct Free { void operator()(void* data) const { ::operator delete(data, kAlignment); } };
  static thread_local std::unique_ptr<void, Free> buffers[6];
  static thread_local size_t sizes[6]{};
  if (sizes[slot] < count) {
    buffers[slot].reset();
    buffers[slot].reset(::operator new(count * sizeof(float), kAlignment));
    sizes[slot] = count;
  }
  return static_cast<float*>(buffers[slot].get());
}

struct PatchParams {
  uint32_t kernel : 8, rounded : 1, bfloat : 1, side : 6, stride : 8, padding : 8;
  Mode mode() const { return {CpuGemm(kernel), rounded != 0, bfloat != 0}; }
};

// The patch of a pixel lies in the image as side x side runs of `channels` values, so a group's rows are gathered by copying.
void pack_patches_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  PatchParams params;
  const auto bits = uint32_t(reinterpret_cast<uintptr_t>(userdata));
  std::memcpy(&params, &bits, sizeof(params));
  const auto mode = params.mode();
  const auto* image = output->src[0];
  const int64_t channels = image->ne[0], width = image->ne[1], height = image->ne[2], side = params.side, padding = params.padding;
  const int64_t out_width = (width + 2 * padding - side) / params.stride + 1;
  const InputLayout layout(channels * side * side, tokens_of(output), 1, mode);
  const int64_t items = layout.blocks() * layout.groups();
  for (int64_t item = items * thread / threads; item < items * (thread + 1) / threads; ++item) {
    const int64_t group = item % layout.groups(), block = item / layout.groups(), first = block * layout.block_depth;
    const int rows = int(std::min<int64_t>(layout.rows, layout.tokens - group * layout.rows));
    const int depth = int(std::min<int64_t>(layout.block_depth, layout.depth - first));
    float* patches = scratch(0, size_t(layout.rows) * layout.block_depth);
    for (int row = 0; row < rows; ++row) {
      const int64_t pixel = group * layout.rows + row;
      const int64_t left = pixel % out_width * params.stride - padding, top = pixel / out_width * params.stride - padding;
      for (int64_t k = first; k < first + depth;) {
        const int64_t x = left + k / channels % side, y = top + k / channels / side, c = k % channels;
        const int64_t run = std::min(channels - c, first + depth - k);
        float* target = patches + row * size_t(depth) + (k - first);
        if (x >= 0 && x < width && y >= 0 && y < height)
          std::memcpy(target, static_cast<const float*>(image->data) + (y * width + x) * channels + c, run * sizeof(float));
        else
          std::fill(target, target + run, 0.0f);
        k += run;
      }
    }
    store_group(mode, layout, patches, size_t(depth), rows, depth, static_cast<char*>(output->data) + layout.offset(0, block, group));
  }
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
  ggml_type type = GGML_TYPE_COUNT;  // of quantised weights, whose Weight is a byte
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
      if constexpr (std::is_same_v<Weight, uint8_t>) {
        float* values = scratch(5, size_t(kPanel) * kMaxTileDepth);
        const auto* rows_at = weights.data + (c * size.outputs + j * kPanel) * weights.stride;
        expand_rows(weights.type, rows_at, weights.stride, k0, count, depth, values);
#ifdef MM_CPU_GEMM_BF16
        if (mode.rounded) {
          pack_rounded_pairs(values, depth, count, depth, panels.tiles[j][0]);
          continue;
        }
        if (mode.tiles()) {
          pack_split_pairs(values, depth, count, depth, panels.tiles[j][0], panels.tiles[j][1]);
          continue;
        }
#endif
        if (mode.bfloat) round_values(values, int64_t(count) * depth);
        pack_panel(values, depth, depth, count, panels.floats[j]);
        continue;
      } else {
#ifdef MM_CPU_GEMM_BF16
      if (mode.tiles()) {
        if constexpr (std::is_same_v<Weight, ggml_bf16_t>) pack_pairs(w + k0, weights.stride, count, depth, panels.tiles[j][0]);
        else pack_split_pairs(w + k0, weights.stride, count, depth, panels.tiles[j][0], panels.tiles[j][1]);
        continue;
      }
#endif
      pack_panel(w + k0, weights.stride, depth, count, panels.floats[j]);
      }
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
        constexpr bool split = !std::is_same_v<Weight, ggml_bf16_t>;
        constexpr bool split_rounded = split && !std::is_same_v<Weight, uint8_t>;
        if (mode.kernel != CpuGemm::amx)
          for (int half = 0; half < kPanel; half += 8) bf16_tile(x0 + half * 64, rounded, columns, out + half * stride, stride, accumulate);
        else if (mode.rounded)
          (height > kPanel ? amx_tile<true, 1, split_rounded> : amx_tile<false, 1, split_rounded>)(
              x0, x0 + group_bytes, rounded, remainder, columns, out, stride, accumulate);
        else
          (height > kPanel ? amx_tile<true, 2, split> : amx_tile<false, 2, split>)(
              x0, x0 + group_bytes, rounded, remainder, columns, out, stride, accumulate);
#endif
      } else if (!weights.packed) {
        if (mode.kernel == CpuGemm::avx512) avx512_rows(height, xn, panels.floats[0], panels.floats[1], depth, out, stride, accumulate);
        else avx2_rows(height, xn, panels.floats[0], depth, out, stride, accumulate);
      } else if constexpr (!std::is_same_v<Weight, uint8_t>) {
        if (mode.kernel == CpuGemm::avx512) avx512_rows(height, xn, direct[0], direct[1], depth, out, stride, accumulate);
        else avx2_rows(height, xn, direct[0], depth, out, stride, accumulate);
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
  const auto size = blocking(mode);
  const int64_t depth = weight->ne[0], tokens = output->ne[1], batch = output->ne[2], outputs = weight->ne[1];
  const InputLayout layout(depth, tokens, batch, mode);
  const size_t y_stride = output->nb[1] / sizeof(float);
  // Work items are (batch, token block, output tile), output tiles innermost: each thread takes a contiguous range, so
  // it reuses one token block across its panels.
  const int64_t step = token_step(size, tokens), blocks = (tokens + step - 1) / step;
  const int64_t columns = (outputs + size.outputs - 1) / size.outputs;
  const int64_t items = batch * blocks * columns, first = items * thread / threads, last = items * (thread + 1) / threads;
  for (int64_t group = first / columns; group * columns < last; ++group) {
    const int64_t b = group / blocks, n0 = group % blocks * step, n1 = std::min(tokens, n0 + step);
    const Weights<Weight> weights{reinterpret_cast<const Weight*>(static_cast<const char*>(weight->data) + b * weight->nb[2]),
                                  weight->nb[1] / sizeof(Weight), outputs, cpu_gemm_packed_weight(weight), nullptr, weight->type};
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

// Calls `run` with a value of the C++ type that holds the elements of a weight.
template <typename Run>
void with_weight_type(ggml_type type, Run run) {
  if (type == GGML_TYPE_BF16) run(ggml_bf16_t{});
  else if (type == GGML_TYPE_F16) run(ggml_fp16_t{});
  else if (type == GGML_TYPE_F32) run(float{});
  else run(uint8_t{});
}

void gemm_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto mode = mode_of(userdata);
  const TileScope scope(mode.kernel);
  with_weight_type(output->src[0]->type, [&](auto element) { gemm<decltype(element)>(output, mode, thread, threads); });
}

// gemm_block for activations that only this thread reads. Adjacent rows (x.row == 1) are copied into one sliver per
// register tile, so that the FMA kernels read them in order.
template <typename Weight>
void gemm_rows(Mode mode, const Weights<Weight>& weights, int64_t k0, int depth, Rows2D x, int64_t rows, int64_t first,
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

// Cosine and sine of position * base^(-2i / width) for every pair of head elements, axis after axis.
void rotary_table_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  constexpr double kBase = 10000;
  const auto& axes = *static_cast<const CpuRotaryAxes*>(userdata);
  const int64_t rows = output->ne[1];
  for (int64_t n = rows * thread / threads; n < rows * (thread + 1) / threads; ++n) {
    auto* y = static_cast<float*>(output->data) + n * output->ne[0];
    for (size_t axis = 0; axis < axes.widths.size() && axes.widths[axis]; ++axis) {
      const int width = axes.widths[axis];
      const double position = static_cast<const int32_t*>(output->src[axis]->data)[n] * double(axes.scales[axis]);
      for (int i = 0; i < width; i += 2, y += 2) {
        const double angle = position * std::pow(kBase, -double(i) / width);
        y[0] = float(std::cos(angle));
        y[1] = float(std::sin(angle));
      }
    }
  }
}

// RMS norm of every head, times its learned scale, then the rotation of its element pairs.
MM_AVX2 void rotary_heads_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto rounding = CpuHeadRounding(reinterpret_cast<uintptr_t>(userdata));
  const bool bfloat = rounding != CpuHeadRounding::none, steps = rounding == CpuHeadRounding::steps;
  const auto *input = output->src[0], *scale = output->src[1], *table = output->src[2];
  const int64_t width = output->ne[0], heads = output->ne[1], rows = output->ne[2];
  const auto* w = static_cast<const float*>(scale->data);
  for (int64_t n = rows * thread / threads; n < rows * (thread + 1) / threads; ++n) {
    const auto* angles = static_cast<const float*>(table->data) + n * width;
    for (int64_t head = 0; head < heads; ++head) {
      const float* x = static_cast<const float*>(input->data) + (n * heads + head) * width;
      float* y = static_cast<float*>(output->data) + (n * heads + head) * width;
      if (bfloat) {
        for (int64_t i = 0; i < width; i += 8) _mm256_storeu_ps(y + i, round_bf16(_mm256_loadu_ps(x + i)));
        x = y;
      }
      __m256 squares = _mm256_setzero_ps();
      for (int64_t i = 0; i < width; i += 8) {
        const __m256 value = _mm256_loadu_ps(x + i);
        squares = _mm256_fmadd_ps(value, value, squares);
      }
      alignas(32) float lanes[8];
      _mm256_store_ps(lanes, squares);
      float sum = 0;
      for (const float lane : lanes) sum += lane;
      const __m256 inverse = _mm256_set1_ps(1.0f / std::sqrt(sum / float(width) + 1e-6f));
      for (int64_t i = 0; i < width; i += 8) {
        __m256 value = _mm256_mul_ps(_mm256_loadu_ps(x + i), inverse);
        if (steps) value = round_bf16(value);
        value = _mm256_mul_ps(value, _mm256_loadu_ps(w + i));
        if (steps) value = round_bf16(value);
        const __m256 angle = _mm256_loadu_ps(angles + i);
        const __m256 crossed = _mm256_mul_ps(_mm256_permute_ps(value, 0xB1), _mm256_movehdup_ps(angle));
        const __m256 rotated = _mm256_fmaddsub_ps(value, _mm256_moveldup_ps(angle), crossed);
        _mm256_storeu_ps(y + i, bfloat ? round_bf16(rotated) : rotated);
      }
    }
  }
}

// Flags of an attention operation, above the kernel in its userdata.
constexpr uintptr_t kAttentionPrefix = 1 << 8, kAttentionMask = 1 << 9, kAttentionBfloat = 1 << 10, kAttentionCausal = 1 << 11;
constexpr int kAttentionWindow = 16;  // the window's length is above this bit

struct ConvolutionParams {
  uint32_t kernel : 8, stride : 8, padding : 8;
};

// Patches are gathered one cache block at a time, [k][pixel] in the kernel's depth order (channel, y, x), so no im2col
// buffer of (kernel area x channels) values per pixel is ever written to memory.
template <typename Weight>
void convolution(ggml_tensor* output, const ConvolutionParams& params, int thread, int threads) {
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
  const Weights<Weight> weights{static_cast<const Weight*>(weight->data), size_t(depth), outputs, false};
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

void convolution_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  ConvolutionParams params;
  const auto bits = uint32_t(reinterpret_cast<uintptr_t>(userdata));
  std::memcpy(&params, &bits, sizeof(params));
  const auto type = output->src[0]->type;
  if (type == GGML_TYPE_BF16) convolution<ggml_bf16_t>(output, params, thread, threads);
  else if (type == GGML_TYPE_F16) convolution<ggml_fp16_t>(output, params, thread, threads);
  else convolution<float>(output, params, thread, threads);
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

// `count` is a multiple of 8.
MM_AVX2 void scale_row(float* row, int64_t count, float factor) {
  for (int64_t k = 0; k < count; k += 8) _mm256_storeu_ps(row + k, _mm256_mul_ps(_mm256_loadu_ps(row + k), _mm256_set1_ps(factor)));
}

// exp(x) for |x| <= 87: 2^n * exp(r) with |r| <= ln(2) / 2 and a Taylor polynomial of degree 7 for exp(r), which is exact
// to FP32 rounding there.
MM_AVX2 inline __m256 exponential(__m256 x) {
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 reduced = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145752f), x);  // ln(2) in two parts
  reduced = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860677e-6f), reduced);
  __m256 value = _mm256_set1_ps(1.0f / 5040);
  for (const float term : {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f})
    value = _mm256_fmadd_ps(value, reduced, _mm256_set1_ps(term));
  const __m256i exponent = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(value, _mm256_castsi256_ps(exponent));
}

// Scales and masks a row of `count` scores (a multiple of 8) and returns the highest.
MM_AVX2 float scale_scores(float* scores, int64_t count, float scale, const float* mask) {
  __m256 top = _mm256_set1_ps(-INFINITY);
  for (int64_t k = 0; k < count; k += 8) {
    __m256 x = _mm256_mul_ps(_mm256_loadu_ps(scores + k), _mm256_set1_ps(scale));
    if (mask) x = _mm256_add_ps(x, _mm256_loadu_ps(mask + k));
    _mm256_storeu_ps(scores + k, x);
    top = _mm256_max_ps(top, x);
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, top);
  return *std::max_element(lanes, lanes + 8);
}

// exp(score - highest) in place, rounded to BF16 if asked; returns the sum of the unrounded values.
MM_AVX2 float exponentials(float* scores, int64_t count, float highest, bool rounded) {
  const __m256 top = _mm256_set1_ps(highest), lowest = _mm256_set1_ps(-87.0f);
  __m256 sum = _mm256_setzero_ps();
  for (int64_t k = 0; k < count; k += 8) {
    const __m256 raw = _mm256_sub_ps(_mm256_loadu_ps(scores + k), top), x = _mm256_max_ps(raw, lowest);
    const __m256 value = _mm256_and_ps(exponential(x), _mm256_cmp_ps(raw, lowest, _CMP_GE_OQ));  // below e^-87, and masked scores
    _mm256_storeu_ps(scores + k, rounded ? round_bf16(value) : value);
    sum = _mm256_add_ps(sum, value);
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, sum);
  float total = 0;
  for (const float lane : lanes) total += lane;
  return total;
}

void soft_max(float* scores, int64_t count, float scale, const float* mask) {
  const float highest = scale_scores(scores, count, scale, mask);
  scale_row(scores, count, 1.0f / exponentials(scores, count, highest, false));
}

// The soft maximum as PyTorch's BF16 attention takes it on a CPU: in slices of keys, each as rounded exponentials against the
// highest score so far. factors[i] scales the sum of products over the slices before slice i, the last factor all of them.
constexpr int64_t kSoftMaxSlice = 512;

void rounded_soft_max(float* scores, int64_t count, float scale, const float* mask, float* factors) {
  float highest = -INFINITY, total = 0;
  for (int64_t k = 0; k < count; k += kSoftMaxSlice) {
    const int64_t slice = std::min(kSoftMaxSlice, count - k);
    const float top = std::max(highest, scale_scores(scores + k, slice, scale, mask ? mask + k : nullptr));
    const float factor = highest == top ? 1.0f : std::exp(highest - top);  // 0 for the first slice
    if (top == -INFINITY) std::fill(scores + k, scores + k + slice, 0.0f);
    else total = total * factor + exponentials(scores + k, slice, top, true);
    *factors++ = factor;
    highest = top;
  }
  *factors = 1.0f / total;
}

// Panels of a whole F32 weight matrix [outputs][depth] in the mode's order, for products that share them. `depth` is a
// multiple of 32, and `panels` has room for whole register tiles.
// BF16 panels are for the kernel's BF16 mode.
template <typename Panel>
Weights<Panel> pack_matrix([[maybe_unused]] Mode mode, const float* w, int64_t depth, int64_t outputs, float* panels) {
  const int64_t whole = (outputs + 2 * kPanel - 1) / (2 * kPanel) * (2 * kPanel);
  auto* remainder = reinterpret_cast<char*>(panels) + whole * depth * sizeof(ggml_bf16_t);
  for (int64_t m = 0; m < whole; m += kPanel) {
    const int count = int(std::clamp<int64_t>(outputs - m, 0, kPanel));
#ifdef MM_CPU_GEMM_BF16
    if constexpr (std::is_same_v<Panel, ggml_bf16_t>) {
      pack_rounded_pairs(w + m * depth, depth, count, int(depth), reinterpret_cast<char*>(panels) + m * depth * sizeof(ggml_bf16_t));
      continue;
    }
    if (mode.tiles()) {
      const size_t offset = m * depth * sizeof(ggml_bf16_t);
      pack_split_pairs(w + m * depth, depth, count, int(depth), reinterpret_cast<char*>(panels) + offset, remainder + offset);
      continue;
    }
#endif
    pack_panel(w + m * depth, depth, int(depth), count, panels + m * depth);
  }
  return {reinterpret_cast<const Panel*>(panels), size_t(depth), outputs, true, remainder};
}

// softmax(query x key^T) x value for one head and one block of queries at a time, so the scores never leave the cache.
// A thread packs the keys and values of a head and window once for all of its query blocks, and for the other heads that share them.
template <typename Panel>
void attention(ggml_tensor* output, Mode mode, uintptr_t bits, int thread, int threads) {
  const TileScope scope(mode.kernel);
  const auto *query = output->src[0], *key = output->src[1], *value = output->src[2];
  const bool prefixed = bits & kAttentionPrefix;
  const auto *prefix_keys = prefixed ? output->src[3] : nullptr, *prefix_values = prefixed ? output->src[4] : nullptr;
  const auto* mask = bits & kAttentionMask ? output->src[prefixed ? 5 : 3] : nullptr;
  const int64_t width = query->ne[0], heads = query->ne[1], share = heads / key->ne[1];
  const bool causal = bits & kAttentionCausal;
  const int64_t window = bits >> kAttentionWindow ? int64_t(bits >> kAttentionWindow) : query->ne[2];
  const int64_t windows = bits >> kAttentionWindow ? (query->ne[2] + window - 1) / window : 1;
  const int64_t prefix = prefixed ? prefix_keys->ne[1] : 0, most_keys = windows > 1 ? window : prefix + key->ne[2];
  const auto size = blocking(mode);
  const auto tiles = [&](int64_t outputs) { return (outputs + size.outputs - 1) / size.outputs; };
  constexpr int64_t kStep = 96;  // whole register tiles for every kernel (6, 8 and 32 rows)
  const int64_t step = causal ? kStep : std::clamp<int64_t>((256 << 10) / most_keys / kStep * kStep, kStep, 3 * kStep);
  const int64_t stride = (most_keys + 31) / 32 * 32, blocks = (window + step - 1) / step, items = windows * heads * blocks;
  const float scale = 1.0f / std::sqrt(float(width));
  const bool rounded = bits & kAttentionBfloat;
  const int64_t slices = (stride + kSoftMaxSlice - 1) / kSoftMaxSlice;
  const auto at = [](const ggml_tensor* tensor, int64_t i1, int64_t i2) {
    return reinterpret_cast<const float*>(static_cast<const char*>(tensor->data) + i1 * tensor->nb[1] + i2 * tensor->nb[2]);
  };
  float* packed_keys = scratch(2, 2 * (width + 32) * stride);
  float* packed_values = packed_keys + width * stride;
  Weights<Panel> key_panels{}, value_panels{};
  for (int64_t item = items * thread / threads, packed = -1; item < items * (thread + 1) / threads; ++item) {
    const int64_t head = item / blocks / windows, start = item / blocks % windows * window;  // of the window
    const int64_t n0 = start + item % blocks * step, end = std::min(start + window, query->ne[2]), count = std::min(step, end - n0);
    if (count <= 0) continue;  // a shorter last window
    const int64_t keys = windows > 1 ? end - start : most_keys;
    if (const int64_t group = start * heads + head / share; packed != group) {
      packed = group;
      float* rows = scratch(3, 2 * width * stride);  // the keys, then the values as [width][key]
      float* columns = rows + width * stride;
      std::fill(rows, rows + 2 * width * stride, 0.0f);
      for (int64_t k = 0; k < keys; ++k)
        std::memcpy(rows + k * width, k < prefix ? at(prefix_keys, k, head) : at(key, head / share, start + k - prefix), width * sizeof(float));
      for (int64_t d = 0; prefix && d < width; ++d) std::memcpy(columns + d * stride, at(prefix_values, d, head), prefix * sizeof(float));
      constexpr int64_t kBlock = 16;
      for (int64_t k0 = prefix; k0 < keys; k0 += kBlock)
        for (int64_t d = 0; d < width; ++d)
          for (int64_t k = k0; k < std::min(keys, k0 + kBlock); ++k) columns[d * stride + k] = at(value, head / share, start + k - prefix)[d];
      if (mode.bfloat) round_values(rows, 2 * width * stride);
      key_panels = pack_matrix<Panel>(mode, rows, width, keys, packed_keys);
      value_panels = pack_matrix<Panel>(mode, columns, stride, width, packed_values);
    }
    // What this block sees: with a causal mask nothing after its last query.
    const int64_t visible = causal ? prefix + n0 - start + count : keys, seen = (visible + 31) / 32 * 32;
    const int64_t seen_slices = (seen + kSoftMaxSlice - 1) / kSoftMaxSlice;
    float* scores = scratch(1, (step + 1) * stride + step * (slices + 1));
    float *mask_row = scores + step * stride, *factors = mask_row + stride;  // of rounded_soft_max, for every query
    const size_t q_stride = query->nb[2] / sizeof(float);
    gemm_rows(mode, key_panels, 0, int(width), {at(query, head, n0), q_stride, 1, q_stride}, count, 0, tiles(visible), scores, size_t(stride));
    for (int64_t n = 0; n < count; ++n) {
      std::fill(scores + n * stride + (causal ? prefix + n0 - start + n + 1 : keys), scores + n * stride + seen, -INFINITY);
      if (mask) {
        const auto* row = static_cast<const char*>(mask->data) + (n0 + n) * mask->nb[1];
        if (mask->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(row), mask_row, keys);
        else std::memcpy(mask_row, row, keys * sizeof(float));
        std::fill(mask_row + keys, mask_row + stride, 0.0f);
      }
      const auto* masked = mask ? mask_row : nullptr;
      if (rounded) rounded_soft_max(scores + n * stride, seen, scale, masked, factors + n * (slices + 1));
      else soft_max(scores + n * stride, seen, scale, masked);
    }
    float* y = static_cast<float*>(output->data) + n0 * width * heads + head * width;
    const auto rescale = [&](int64_t slice) {
      for (int64_t n = 0; n < count; ++n)
        if (const float factor = factors[n * (slices + 1) + slice]; factor != 1.0f) scale_row(y + n * width * heads, width, factor);
    };
    const int64_t depth = rounded ? std::min<int64_t>(size.depth, kSoftMaxSlice) : size.depth;
    for (int64_t k0 = 0; k0 < seen; k0 += depth) {
      if (rounded && k0 && k0 % kSoftMaxSlice == 0) rescale(k0 / kSoftMaxSlice);
      gemm_rows(mode, value_panels, k0, int(std::min(depth, seen - k0)), {scores + k0, size_t(stride), 1, size_t(stride)}, count, 0,
                tiles(width), y, size_t(width * heads));
    }
    if (rounded) rescale(seen_slices);
  }
}

void attention_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  const auto mode = bfloat_mode(CpuGemm(bits & 0xff), bits & kAttentionBfloat);
  if (mode.rounded) attention<ggml_bf16_t>(output, mode, bits, thread, threads);
  else attention<float>(output, mode, bits, thread, threads);
}

// Stores `rows` x `columns` values as the depths k.. of one token group of a packed input. `group` is where the depth block
// of k starts; tiles take whole columns of 32.
void store_columns(Mode mode, int group_rows, const float* values, size_t stride, int rows, int k, int columns, char* group) {
#ifdef MM_CPU_GEMM_BF16
  if (mode.tiles())
    return pack_activations({values, stride, 1, 0}, rows, columns, mode.terms(), group + k / kTileDepth * mode.terms() * kTileBytes);
#endif
  auto* target = reinterpret_cast<float*>(group) + k * group_rows;
  pack_group(values, stride, rows, group_rows, columns, target);
  if (mode.bfloat) round_values(target, int64_t(columns) * group_rows);
}

MM_AVX2 inline __m256 silu(__m256 x) {
  const __m256 sign = _mm256_set1_ps(-0.0f), limit = _mm256_set1_ps(87.0f);
  const __m256 negative = _mm256_max_ps(_mm256_min_ps(_mm256_xor_ps(x, sign), limit), _mm256_xor_ps(limit, sign));
  return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), exponential(negative)));
}

// y = silu(gate) * up, `count` a multiple of 8. The result is rounded where it is stored.
MM_AVX2 void gated_row(const float* gate, const float* up, int count, bool bfloat, float* y) {
  for (int i = 0; i < count; i += 8) {
    __m256 g = _mm256_loadu_ps(gate + i), u = _mm256_loadu_ps(up + i);
    if (bfloat) g = round_bf16(g), u = round_bf16(u);
    __m256 active = silu(g);
    if (bfloat) active = round_bf16(active);
    _mm256_storeu_ps(y + i, _mm256_mul_ps(active, u));
  }
}

// Two products of one packed input, silu(input x gate) * (input x up), stored as the packed input of the next product. A few
// output tiles are finished at a time, so the products themselves (four times the size of the result) stay in the cache.
template <typename Weight>
void gated_gemm(ggml_tensor* output, Mode mode, bool bfloat, int thread, int threads) {
  constexpr int64_t kTiles = 2;
  const ggml_tensor* factors[] = {output->src[0], output->src[1]};
  const auto* source = output->src[2];
  const int64_t depth = factors[0]->ne[0], outputs = factors[0]->ne[1], tokens = tokens_of(output);
  const auto size = blocking(mode);
  const InputLayout layout(depth, tokens, 1, mode), result(outputs, tokens, 1, mode);
  const int64_t step = token_step(size, tokens), blocks = (tokens + step - 1) / step, columns = outputs / size.outputs;
  const size_t stride = kTiles * size.outputs;
  float* products = scratch(1, 2 * step * stride);
  const int64_t last = blocks * columns * (thread + 1) / threads;
  for (int64_t item = blocks * columns * thread / threads, tiles; item < last; item += tiles) {
    const int64_t c = item % columns, n0 = item / columns * step, rows = std::min(step, tokens - n0);
    tiles = std::min({kTiles, last - item, columns - c});
    for (int half = 0; half < 2; ++half) {
      const auto* weight = factors[half];
      const Weights<Weight> weights{
          reinterpret_cast<const Weight*>(static_cast<const char*>(weight->data) + c * size.outputs * weight->nb[1]),
          weight->nb[1] / sizeof(Weight), tiles * size.outputs, cpu_gemm_packed_weight(weight), nullptr, weight->type};
      for (int64_t k0 = 0; k0 < depth; k0 += size.depth) {
        const auto* packed = static_cast<const char*>(source->data) + layout.offset(0, k0 / size.depth, n0 / layout.rows);
        const int block_depth = int(std::min<int64_t>(size.depth, depth - k0));
        const Rows2D slivers{reinterpret_cast<const float*>(packed), 1, size_t(size.rows), size_t(block_depth)};
        gemm_block(mode, weights, k0, block_depth, slivers, packed, rows, 0, tiles, products + half * step * stride, stride);
      }
    }
    alignas(64) float values[kPanel * 2 * kPanel];
    for (int64_t tile = 0; tile < tiles; ++tile) {
      const int64_t k = (c + tile) * size.outputs, block = k / result.block_depth;
      for (int64_t n = 0; n < rows; n += result.rows) {
        const int count = int(std::min<int64_t>(result.rows, rows - n));
        for (int row = 0; row < count; ++row) {
          const float* gate = products + (n + row) * stride + tile * size.outputs;
          gated_row(gate, gate + step * stride, size.outputs, bfloat, values + row * size.outputs);
        }
        store_columns(mode, result.rows, values, size.outputs, count, int(k % result.block_depth), size.outputs,
                      static_cast<char*>(output->data) + result.offset(0, block, (n0 + n) / result.rows));
      }
    }
  }
}

void gated_gemm_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  const bool bfloat = bits & kAttentionBfloat;
  const auto mode = bfloat_mode(CpuGemm(bits & 0xff), bfloat);
  const TileScope scope(mode.kernel);
  with_weight_type(output->src[0]->type, [&](auto element) { gated_gemm<decltype(element)>(output, mode, bfloat, thread, threads); });
}

// The modulation of a token: rows of `width` shift, scale and gate values, one row per timestep.
const float* modulation_row(const ggml_tensor* table, const ggml_tensor* rows, int64_t token) {
  const int32_t row = rows ? static_cast<const int32_t*>(rows->data)[token] : 0;
  return reinterpret_cast<const float*>(static_cast<const char*>(table->data) + row * table->nb[1]);
}

MM_AVX2 double sum_of(__m256 values) {
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, values);
  double sum = 0;
  for (const float lane : lanes) sum += lane;
  return sum;
}

// y = norm(x) * (1 + scale) + shift, where norm gives a row of `width` values (a multiple of 8) mean 0 and variance 1.
MM_AVX2 void modulated_row(const float* x, const float* shift, const float* scale, int64_t width, bool bfloat, float* y) {
  __m256 sum = _mm256_setzero_ps();
  for (int64_t i = 0; i < width; i += 8) sum = _mm256_add_ps(sum, _mm256_loadu_ps(x + i));
  const __m256 mean = _mm256_set1_ps(float(sum_of(sum) / double(width)));
  __m256 squares = _mm256_setzero_ps();
  for (int64_t i = 0; i < width; i += 8) {
    const __m256 centred = _mm256_sub_ps(_mm256_loadu_ps(x + i), mean);
    squares = _mm256_fmadd_ps(centred, centred, squares);
  }
  const __m256 inverse = _mm256_set1_ps(float(1.0 / std::sqrt(sum_of(squares) / double(width) + 1e-6)));
  const __m256 one = _mm256_set1_ps(1.0f);
  for (int64_t i = 0; i < width; i += 8) {
    __m256 value = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mean), inverse);
    __m256 gain = _mm256_add_ps(_mm256_loadu_ps(scale + i), one);
    if (bfloat) value = round_bf16(value), gain = round_bf16(gain);
    value = _mm256_mul_ps(value, gain);
    if (bfloat) value = round_bf16(value);
    _mm256_storeu_ps(y + i, _mm256_add_ps(value, _mm256_loadu_ps(shift + i)));  // rounded where it is stored
  }
}

void pack_modulated_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  const bool bfloat = bits & kAttentionBfloat;
  const auto mode = bfloat_mode(CpuGemm(bits & 0xff), bfloat);
  const auto *hidden = output->src[0], *table = output->src[1], *rows = output->src[2];
  const int64_t width = hidden->ne[0], tokens = hidden->ne[1];
  const InputLayout layout(width, tokens, 1, mode);
  float* values = scratch(1, layout.rows * width);
  for (int64_t group = layout.groups() * thread / threads; group < layout.groups() * (thread + 1) / threads; ++group) {
    const int64_t first = group * layout.rows;
    const int count = int(std::min<int64_t>(layout.rows, tokens - first));
    for (int row = 0; row < count; ++row) {
      const float* modulation = modulation_row(table, rows, first + row);
      const auto* x = reinterpret_cast<const float*>(static_cast<const char*>(hidden->data) + (first + row) * hidden->nb[1]);
      modulated_row(x, modulation, modulation + width, width, bfloat, values + row * width);
    }
    for (int64_t block = 0; block < layout.blocks(); ++block) {
      const int64_t k = block * layout.block_depth;
      store_columns(mode, layout.rows, values + k, width, count, 0, int(std::min<int64_t>(layout.block_depth, width - k)),
                    static_cast<char*>(output->data) + layout.offset(0, block, group));
    }
  }
}

// hidden + gate * (first + second)
MM_AVX2 void gated_sum_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const bool bfloat = userdata != nullptr;
  const auto *table = output->src[3], *rows = output->src[4];
  const int64_t width = output->ne[0], tokens = output->ne[1];
  const auto row_of = [](const ggml_tensor* tensor, int64_t n) {
    return reinterpret_cast<float*>(static_cast<char*>(tensor->data) + n * tensor->nb[1]);
  };
  for (int64_t n = tokens * thread / threads; n < tokens * (thread + 1) / threads; ++n) {
    const float *hidden = row_of(output->src[0], n), *first = row_of(output->src[1], n);
    const float* second = output->src[2] ? row_of(output->src[2], n) : nullptr;
    const float* gate = modulation_row(table, rows, n) + 2 * width;
    float* y = row_of(output, n);
    for (int64_t i = 0; i < width; i += 8) {
      const __m256 x = _mm256_loadu_ps(hidden + i), g = _mm256_loadu_ps(gate + i);
      __m256 update = _mm256_loadu_ps(first + i);
      if (bfloat) update = round_bf16(update);
      if (second) {
        const __m256 value = _mm256_loadu_ps(second + i);
        update = _mm256_add_ps(update, bfloat ? round_bf16(value) : value);
        if (bfloat) update = round_bf16(update);
      }
      update = _mm256_mul_ps(g, update);
      if (bfloat) update = round_bf16(update);
      const __m256 sum = _mm256_add_ps(x, update);
      _mm256_storeu_ps(y + i, bfloat ? round_bf16(sum) : sum);
    }
  }
}

// Selects the first `left` of eight lanes, all of them from eight on.
MM_AVX2 inline __m256i first_lanes(int64_t left) {
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(int(std::min<int64_t>(left, 8))), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// Root mean square norm of every pixel of [width, height, channels] over its channels, then the scale of every channel and, if
// asked, silu. The threads share out blocks of pixels that keep a channel's part in the cache.
MM_AVX2 void pixel_norm_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  constexpr int64_t kBlock = 1024;
  const int64_t pixels = output->ne[0] * output->ne[1], channels = output->ne[2], blocks = (pixels + kBlock - 1) / kBlock;
  const auto* scales = static_cast<const float*>(output->src[1]->data);
  const auto* source = static_cast<const float*>(output->src[0]->data);
  auto* target = static_cast<float*>(output->data);
  alignas(32) float inverse[kBlock];
  for (int64_t block = blocks * thread / threads; block < blocks * (thread + 1) / threads; ++block) {
    const int64_t first = block * kBlock, count = std::min(kBlock, pixels - first);
    std::fill(inverse, inverse + kBlock, 0.0f);
    for (int64_t channel = 0; channel < channels; ++channel) {
      const float* x = source + channel * pixels + first;
      for (int64_t i = 0; i < count; i += 8) {
        const __m256 value = _mm256_maskload_ps(x + i, first_lanes(count - i));
        _mm256_store_ps(inverse + i, _mm256_fmadd_ps(value, value, _mm256_load_ps(inverse + i)));
      }
    }
    for (int64_t i = 0; i < count; i += 8) {
      const __m256 mean = _mm256_div_ps(_mm256_load_ps(inverse + i), _mm256_set1_ps(float(channels)));
      _mm256_store_ps(inverse + i, _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(_mm256_add_ps(mean, _mm256_set1_ps(1e-24f)))));
    }
    for (int64_t channel = 0; channel < channels; ++channel) {
      const float* x = source + channel * pixels + first;
      float* y = target + channel * pixels + first;
      for (int64_t i = 0; i < count; i += 8) {
        const __m256i mask = first_lanes(count - i);
        const __m256 normalized = _mm256_mul_ps(_mm256_maskload_ps(x + i, mask), _mm256_load_ps(inverse + i));
        const __m256 result = _mm256_mul_ps(normalized, _mm256_set1_ps(scales[channel]));
        _mm256_maskstore_ps(y + i, mask, userdata ? silu(result) : result);
      }
    }
  }
}

// Group norm of [width, height, channels], then the scale and shift of every channel and, if asked, silu. The threads share
// out the groups.
MM_AVX2 void group_norm_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  constexpr int64_t kRun = 4096;  // values summed in FP32 before they join the FP64 sum
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  const int64_t groups = bits >> 1, pixels = output->ne[0] * output->ne[1], channels = output->ne[2] / groups;
  const auto* weight = static_cast<const float*>(output->src[1]->data);
  const auto* bias = static_cast<const float*>(output->src[2]->data);
  for (int64_t group = groups * thread / threads; group < groups * (thread + 1) / threads; ++group) {
    const float* x = static_cast<const float*>(output->src[0]->data) + group * channels * pixels;
    float* y = static_cast<float*>(output->data) + group * channels * pixels;
    const int64_t count = channels * pixels;
    double sum = 0, squares = 0;
    for (int64_t start = 0; start < count; start += kRun) {
      __m256 part = _mm256_setzero_ps();
      for (int64_t i = start; i < std::min(count, start + kRun); i += 8)
        part = _mm256_add_ps(part, _mm256_maskload_ps(x + i, first_lanes(count - i)));
      sum += sum_of(part);
    }
    const __m256 mean = _mm256_set1_ps(float(sum / double(count)));
    for (int64_t start = 0; start < count; start += kRun) {
      __m256 part = _mm256_setzero_ps();
      for (int64_t i = start; i < std::min(count, start + kRun); i += 8) {
        const __m256i mask = first_lanes(count - i);
        const __m256 centred = _mm256_and_ps(_mm256_sub_ps(_mm256_maskload_ps(x + i, mask), mean), _mm256_castsi256_ps(mask));
        part = _mm256_fmadd_ps(centred, centred, part);
      }
      squares += sum_of(part);
    }
    const __m256 inverse = _mm256_set1_ps(float(1.0 / std::sqrt(squares / double(count) + 1e-6)));
    for (int64_t channel = 0; channel < channels; ++channel, x += pixels, y += pixels) {
      const __m256 scale = _mm256_set1_ps(weight[group * channels + channel]), shift = _mm256_set1_ps(bias[group * channels + channel]);
      for (int64_t i = 0; i < pixels; i += 8) {
        const __m256i mask = first_lanes(pixels - i);
        const __m256 value = _mm256_mul_ps(_mm256_sub_ps(_mm256_maskload_ps(x + i, mask), mean), inverse);
        const __m256 result = _mm256_fmadd_ps(value, scale, shift);
        _mm256_maskstore_ps(y + i, mask, bits & 1 ? silu(result) : result);
      }
    }
  }
}

void* arithmetic_of(CpuGemm kernel, bool bfloat) {
  return reinterpret_cast<void*>(uintptr_t(kernel) | (bfloat ? kAttentionBfloat : 0));
}

// The I8 tensor of a packed input: [bytes per term, terms]. GGML's custom operation leaves the last parameter free: it tells
// a product that the values were rounded to BF16.
ggml_tensor* packed_tensor(ggml_context* context, int64_t depth, int64_t tokens, int64_t batch, Mode mode, ggml_tensor** args,
                           int count, ggml_custom_op_t operation, void* userdata) {
  auto* packed = ggml_custom_4d(context, GGML_TYPE_I8, InputLayout(depth, tokens, batch, mode).bytes() / mode.terms(), mode.terms(),
                                1, 1, args, count, operation, GGML_N_TASKS_MAX, userdata);
  packed->op_params[kBfloatParam] = mode.rounded || mode.bfloat;
  packed->op_params[kTokensParam] = int32_t(tokens);
  return packed;
}

}  // namespace
#endif

std::vector<CpuGemm> cpu_gemm_kernels() {
  std::vector<CpuGemm> kernels;
#ifdef MM_CPU_GEMM
  // Every CPU with AVX2 has F16C, which GCC 10 has no name for here.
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

CpuGemm cpu_transformer_kernel() {
#ifdef MM_CPU_GEMM_ARM
  const char* value = std::getenv("MM_QWEN_IMAGE_CPU_GEMM");
  return value && std::string_view(value) == "0" ? CpuGemm::none : CpuGemm::neon;
#else
  return cpu_gemm_kernel();
#endif
}

bool cpu_gemm_reads(const ggml_tensor* weight) {
  // Views get their buffer only at allocation, so check the viewed tensor (a reshaped GPU VAE kernel has device data).
  // Weights without any buffer are host pointers into a mapped GGUF (streamed text layers on the CPU).
  const auto* source = weight->view_src ? weight->view_src : weight;
  return cpu_gemm_kernel() != CpuGemm::none && weight->data && (!source->buffer || ggml_backend_buffer_is_host(source->buffer));
}

bool cpu_gemm_rounds([[maybe_unused]] CpuGemm kernel) {
#ifdef MM_CPU_GEMM_ARM
  if (kernel == CpuGemm::neon) return getauxval(AT_HWCAP2) & HWCAP2_BF16;  // BFMMLA
#endif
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
  const auto mode = bfloat_mode(kernel, rounded);
  return packed_tensor(context, input->ne[0], input->ne[1], input->ne[2], mode, &input, 1, pack_input_op, userdata_of(mode));
}

ggml_tensor* cpu_gemm_pack_patches(ggml_context* context, CpuGemm kernel, ggml_tensor* image, int side, int stride, int padding,
                                   bool rounded) {
  const auto mode = bfloat_mode(kernel, rounded);
  const auto count = [&](int64_t size) { return (size + 2 * padding - side) / stride + 1; };
  const PatchParams params{uint32_t(kernel), mode.rounded, mode.bfloat, uint32_t(side), uint32_t(stride), uint32_t(padding)};
  uint32_t bits = 0;
  std::memcpy(&bits, &params, sizeof(params));
  return packed_tensor(context, image->ne[0] * side * side, count(image->ne[1]) * count(image->ne[2]), 1, mode, &image, 1,
                       pack_patches_op, reinterpret_cast<void*>(uintptr_t(bits)));
}

ggml_tensor* cpu_gemm_pack_modulated(ggml_context* context, CpuGemm kernel, ggml_tensor* hidden, ggml_tensor* modulation,
                                     ggml_tensor* rows, bool rounded) {
  ggml_tensor* args[] = {hidden, modulation, rows};
  return packed_tensor(context, hidden->ne[0], hidden->ne[1], 1, bfloat_mode(kernel, rounded), args, rows ? 3 : 2, pack_modulated_op,
                       arithmetic_of(kernel, rounded));
}

ggml_tensor* cpu_gemm_gated(ggml_context* context, CpuGemm kernel, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* input,
                            bool rounded) {
  ggml_tensor* args[] = {gate, up, input};
  return packed_tensor(context, gate->ne[1], tokens_of(input), 1, bfloat_mode(kernel, rounded), args, 3, gated_gemm_op,
                       arithmetic_of(kernel, rounded));
}

ggml_tensor* cpu_gated_sum(ggml_context* context, ggml_tensor* hidden, ggml_tensor* first, ggml_tensor* second,
                           ggml_tensor* modulation, ggml_tensor* rows, bool rounded) {
  ggml_tensor* args[] = {hidden, first, second, modulation, rows};
  return ggml_custom_4d(context, GGML_TYPE_F32, hidden->ne[0], hidden->ne[1], 1, 1, args, rows ? 5 : 4, gated_sum_op,
                        GGML_N_TASKS_MAX, reinterpret_cast<void*>(uintptr_t(rounded)));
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

ggml_tensor* cpu_pixel_norm(ggml_context* context, ggml_tensor* input, ggml_tensor* weight, bool silu) {
  ggml_tensor* args[] = {input, weight};
  return ggml_custom_4d(context, GGML_TYPE_F32, input->ne[0], input->ne[1], input->ne[2], 1, args, 2, pixel_norm_op,
                        GGML_N_TASKS_MAX, reinterpret_cast<void*>(uintptr_t(silu)));
}

ggml_tensor* cpu_group_norm(ggml_context* context, ggml_tensor* input, int groups, ggml_tensor* weight, ggml_tensor* bias, bool silu) {
  ggml_tensor* args[] = {input, weight, bias};
  return ggml_custom_4d(context, GGML_TYPE_F32, input->ne[0], input->ne[1], input->ne[2], 1, args, 3, group_norm_op,
                        GGML_N_TASKS_MAX, reinterpret_cast<void*>(uintptr_t(groups) << 1 | uintptr_t(silu)));
}

ggml_tensor* cpu_gemm(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* input) {
  if (!cpu_gemm_packed_input(input)) input = cpu_gemm_pack_input(context, kernel, input);
  ggml_tensor* args[] = {weight, input};
  return ggml_custom_4d(context, GGML_TYPE_F32, weight->ne[1], tokens_of(input), weight->ne[2], 1, args, 2, gemm_op,
                        GGML_N_TASKS_MAX, userdata_of(bfloat_mode(kernel, input->op_params[kBfloatParam] != 0)));
}

ggml_tensor* cpu_rotary_table(ggml_context* context, std::span<ggml_tensor* const> positions, const CpuRotaryAxes& axes) {
  std::vector<ggml_tensor*> args(positions.begin(), positions.end());
  return ggml_custom_4d(context, GGML_TYPE_F32, 128, positions[0]->ne[0], 1, 1, args.data(), int(args.size()), rotary_table_op,
                        GGML_N_TASKS_MAX, const_cast<CpuRotaryAxes*>(&axes));
}

ggml_tensor* cpu_rotary_heads(ggml_context* context, ggml_tensor* input, ggml_tensor* scale, ggml_tensor* table,
                              CpuHeadRounding rounding) {
  ggml_tensor* args[] = {input, scale, table};
  return ggml_custom_4d(context, GGML_TYPE_F32, scale->ne[0], input->ne[0] / scale->ne[0], input->ne[1], 1, args, 3,
                        rotary_heads_op, GGML_N_TASKS_MAX, reinterpret_cast<void*>(uintptr_t(rounding)));
}

ggml_tensor* cpu_attention(ggml_context* context, CpuGemm kernel, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value,
                           ggml_tensor* prefix_keys, ggml_tensor* prefix_values, ggml_tensor* mask, bool rounded, CpuVisible visible) {
  std::vector<ggml_tensor*> args{query, key, value};
  if (prefix_keys) args.insert(args.end(), {prefix_keys, prefix_values});
  if (mask) args.push_back(mask);
  const auto bits = uintptr_t(kernel) | (prefix_keys ? kAttentionPrefix : 0) | (mask ? kAttentionMask : 0) |
                    (rounded ? kAttentionBfloat : 0) | (visible.causal ? kAttentionCausal : 0) | uintptr_t(visible.window) << kAttentionWindow;
  return ggml_custom_4d(context, GGML_TYPE_F32, query->ne[0] * query->ne[1], query->ne[2], 1, 1, args.data(), int(args.size()),
                        attention_op, GGML_N_TASKS_MAX, reinterpret_cast<void*>(bits));
}

#endif

#ifndef MM_CPU_GEMM  // the image operations are x86's alone; cpu_gemm_kernel() is none, so they are never used
void cpu_gemm_pack_weight(CpuGemm, ggml_tensor*) {}
ggml_tensor* cpu_conv_2d(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*, ggml_tensor*, int, int) { return nullptr; }
ggml_tensor* cpu_pixel_norm(ggml_context*, ggml_tensor*, ggml_tensor*, bool) { return nullptr; }
ggml_tensor* cpu_group_norm(ggml_context*, ggml_tensor*, int, ggml_tensor*, ggml_tensor*, bool) { return nullptr; }
ggml_tensor* cpu_rotary_table(ggml_context*, std::span<ggml_tensor* const>, const CpuRotaryAxes&) { return nullptr; }
ggml_tensor* cpu_rotary_heads(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*, CpuHeadRounding) { return nullptr; }
ggml_tensor* cpu_gemm_pack_modulated(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*, ggml_tensor*, bool) { return nullptr; }
ggml_tensor* cpu_gated_sum(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, bool) { return nullptr; }
#endif
#if !defined(MM_CPU_GEMM) && !defined(MM_CPU_GEMM_ARM)  // no kernels at all
ggml_tensor* cpu_gemm_pack_input(ggml_context*, CpuGemm, ggml_tensor*, bool) { return nullptr; }
ggml_tensor* cpu_gemm_pack_patches(ggml_context*, CpuGemm, ggml_tensor*, int, int, int, bool) { return nullptr; }
ggml_tensor* cpu_gemm(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*) { return nullptr; }
ggml_tensor* cpu_attention(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, bool, CpuVisible) {
  return nullptr;
}
ggml_tensor* cpu_gemm_gated(ggml_context*, CpuGemm, ggml_tensor*, ggml_tensor*, ggml_tensor*, bool) { return nullptr; }
#endif

}  // namespace vc::media
