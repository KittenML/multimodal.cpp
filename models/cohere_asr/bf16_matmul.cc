#include "bf16_matmul.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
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

}  // namespace

bool has_bf16_matmul_kernel() {
#if defined(__aarch64__)
  return true;
#else
  return false;
#endif
}

ggml_tensor* bf16_matmul(ggml_context* graph, ggml_tensor* weight, ggml_tensor* x) {
#if defined(__aarch64__)
  if (weight->type == GGML_TYPE_BF16 && ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
      weight->ne[0] % 8 == 0 && x->ne[3] == 1 && x->ne[0] == weight->ne[0] &&
      (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16)) {
    // Round x to BF16 as ggml_mul_mat does for a BF16 weight, then hand the kernel exact F32 copies.
    if (x->type == GGML_TYPE_F32) x = ggml_cast(graph, x, GGML_TYPE_BF16);
    x = ggml_cast(graph, x, GGML_TYPE_F32);
    // The kernel computes each column on its own, so the matrices of a 3D x run as the columns of one matrix.
    const int64_t columns = x->ne[1], matrices = x->ne[2];
    if (matrices > 1) x = ggml_reshape_2d(graph, x, x->ne[0], columns * matrices);
    ggml_tensor* args[] = {weight, x};
    auto* y = ggml_custom_4d(graph, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, args, 2, multiply,
                             GGML_N_TASKS_MAX, nullptr);
    return matrices > 1 ? ggml_reshape_3d(graph, y, weight->ne[1], columns, matrices) : y;
  }
#endif
  return ggml_mul_mat(graph, weight, x);
}

}  // namespace mm_cohere_asr
