#include "flux_image_3.h"

#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MM_FLUX_X86 1
#endif

namespace vc::media {

#ifdef MM_FLUX_X86
namespace {

struct Q8Block {  // GGUF Q8_0 block: FP16 scale, 32 signed bytes
  uint16_t scale;
  int8_t values[32];
};
static_assert(sizeof(Q8Block) == 34);

constexpr int kRows = 6;     // weight rows per register tile
constexpr int kTokens = 16;  // tokens per register tile (two 8-lane vectors)
constexpr int kDepth = 256;  // input channels per cache block: a 16-token x 256 activation tile (16 KB) stays in L1
constexpr int kGroup = 16;   // row tiles dequantized together: a 96 x 256 FP32 weight panel (96 KB) stays in L2

// Dequantize rows [row, row + count) x inputs [begin, begin + depth) into panel[r * kDepth + k]. Exact: an FP16 scale
// times an int8 fits FP32, the same product GGML's Q8_0 to_float computes.
__attribute__((target("avx2,fma,f16c"))) void dequantize(const char* weights, size_t stride, int64_t row, int count,
                                                         int64_t begin, int depth, float* panel) {
  for (int r = 0; r < count; ++r) {
    const auto* blocks = reinterpret_cast<const Q8Block*>(weights + (row + r) * stride) + begin / 32;
    for (int b = 0; b < depth / 32; ++b) {
      const __m256 scale = _mm256_set1_ps(_cvtsh_ss(blocks[b].scale));
      for (int j = 0; j < 32; j += 8) {
        const __m256i q = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blocks[b].values + j)));
        _mm256_storeu_ps(panel + r * kDepth + 32 * b + j, _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale));
      }
    }
  }
}

// acc[r * padded + t] += sum_k panel[r][k] * x[(begin + k) * tokens + t] for one 16-token tile, k in order (one FMA
// chain per output, so the result does not depend on the thread count). Rows and masking are compile-time, so the 12
// accumulators stay in registers; masked loads cover a partial last tile.
template <int kTileRows, bool kMasked>
__attribute__((target("avx2,fma,f16c"), always_inline)) inline void tile(const float* panel, const float* column, int64_t tokens,
                                                                          int depth, bool fresh, float* acc, int64_t padded,
                                                                          __m256i low, __m256i high) {
  __m256 c[kTileRows][2];
#pragma GCC unroll 6
  for (int r = 0; r < kTileRows; ++r) {
    c[r][0] = fresh ? _mm256_setzero_ps() : _mm256_loadu_ps(acc + r * padded);
    c[r][1] = fresh ? _mm256_setzero_ps() : _mm256_loadu_ps(acc + r * padded + 8);
  }
  for (int k = 0; k < depth; ++k, column += tokens) {
    const __m256 x0 = kMasked ? _mm256_maskload_ps(column, low) : _mm256_loadu_ps(column);
    const __m256 x1 = kMasked ? _mm256_maskload_ps(column + 8, high) : _mm256_loadu_ps(column + 8);
#pragma GCC unroll 6
    for (int r = 0; r < kTileRows; ++r) {
      const __m256 w = _mm256_broadcast_ss(panel + r * kDepth + k);
      c[r][0] = _mm256_fmadd_ps(w, x0, c[r][0]);
      c[r][1] = _mm256_fmadd_ps(w, x1, c[r][1]);
    }
  }
#pragma GCC unroll 6
  for (int r = 0; r < kTileRows; ++r) {
    _mm256_storeu_ps(acc + r * padded, c[r][0]);
    _mm256_storeu_ps(acc + r * padded + 8, c[r][1]);
  }
}

template <bool kMasked>
__attribute__((target("avx2,fma,f16c"))) void tile_rows(int rows, const float* panel, const float* column, int64_t tokens,
                                                        int depth, bool fresh, float* acc, int64_t padded, __m256i low,
                                                        __m256i high) {
  switch (rows) {
    case 6: return tile<6, kMasked>(panel, column, tokens, depth, fresh, acc, padded, low, high);
    case 5: return tile<5, kMasked>(panel, column, tokens, depth, fresh, acc, padded, low, high);
    case 4: return tile<4, kMasked>(panel, column, tokens, depth, fresh, acc, padded, low, high);
    case 3: return tile<3, kMasked>(panel, column, tokens, depth, fresh, acc, padded, low, high);
    case 2: return tile<2, kMasked>(panel, column, tokens, depth, fresh, acc, padded, low, high);
    default: return tile<1, kMasked>(panel, column, tokens, depth, fresh, acc, padded, low, high);
  }
}

// dst[t][n] = sum_k W[n][k] x[t][k]: W = src[0] (Q8_0, K x N), src[1] = x transposed (F32, T x K, tokens fastest).
// Each thread owns a contiguous range of weight rows, so every Q8_0 byte is read from memory once per call.
__attribute__((target("avx2,fma,f16c"))) void q8_matmul(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor* weight = dst->src[0];
  const ggml_tensor* x = dst->src[1];
  const int64_t inputs = weight->ne[0], outputs = weight->ne[1], tokens = x->ne[0];
  const int64_t tiles = (outputs + kRows - 1) / kRows;
  const int64_t first_tile = tiles * ith / nth, last_tile = tiles * (ith + 1) / nth;
  if (first_tile >= last_tile) return;
  const int64_t row0 = first_tile * kRows, row1 = std::min(outputs, last_tile * kRows);
  const int64_t padded = (tokens + kTokens - 1) / kTokens * kTokens;
  thread_local std::vector<float> acc, panel;
  acc.resize(size_t((row1 - row0 + kRows) * padded));
  panel.resize(kGroup * kRows * kDepth);
  const auto* weights = static_cast<const char*>(weight->data);
  const auto* activations = static_cast<const float*>(x->data);
  for (int64_t begin = 0; begin < inputs; begin += kDepth) {
    const int depth = int(std::min<int64_t>(kDepth, inputs - begin));
    for (int64_t group = row0; group < row1; group += kGroup * kRows) {
      const int64_t group_end = std::min(row1, group + kGroup * kRows);
      dequantize(weights, weight->nb[1], group, int(group_end - group), begin, depth, panel.data());
      for (int64_t first = 0; first < tokens; first += kTokens) {
        const int valid = int(std::min<int64_t>(kTokens, tokens - first));
        alignas(32) int32_t lanes[kTokens];
        for (int i = 0; i < kTokens; ++i) lanes[i] = i < valid ? -1 : 0;
        const __m256i low = _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes));
        const __m256i high = _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes + 8));
        // Prefetch the next 16-token activation tile (256 lines, 16 per row tile) while this one is computed: it
        // usually sits in another core complex's cache, written there by the transpose.
        const int64_t next_first = first + kTokens < tokens ? first + kTokens : 0;
        const float* next = activations + (next_first ? begin : begin + kDepth) * tokens + next_first;
        const int next_depth = next_first ? depth : int(std::max<int64_t>(0, std::min<int64_t>(kDepth, inputs - begin - kDepth)));
        for (int64_t row = group; row < group_end; row += kRows) {
          const int rows = int(std::min<int64_t>(kRows, group_end - row));
          for (int line = int(row - group) / kRows * 16, end = std::min(line + 16, next_depth); line < end; ++line)
            _mm_prefetch(reinterpret_cast<const char*>(next + line * tokens), _MM_HINT_T0);
          const float* column = activations + begin * tokens + first;
          float* out = acc.data() + (row - row0) * padded + first;
          if (valid == kTokens) tile_rows<false>(rows, panel.data() + (row - group) * kDepth, column, tokens, depth, begin == 0, out, padded, low, high);
          else tile_rows<true>(rows, panel.data() + (row - group) * kDepth, column, tokens, depth, begin == 0, out, padded, low, high);
        }
      }
    }
  }
  for (int64_t t = 0; t < tokens; ++t) {
    auto* out = reinterpret_cast<float*>(static_cast<char*>(dst->data) + t * dst->nb[1]);
    for (int64_t row = row0; row < row1; ++row) out[row] = acc[(row - row0) * padded + t];
  }
}

}  // namespace

bool flux_image_3_cpu_q8_matmuls(ggml_context* context, ggml_tensor* output) {
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) return false;
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  bool rewritten = false;
  std::vector<std::pair<ggml_tensor*, ggml_tensor*>> transposed;  // q, k and v share one transposed input
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    auto* weight = node->src[0];
    auto* x = node->src[1];
    if (node->op != GGML_OP_MUL_MAT || weight->op != GGML_OP_NONE || weight->type != GGML_TYPE_Q8_0 ||
        x->type != GGML_TYPE_F32 || ggml_nrows(weight) != weight->ne[1] || ggml_nrows(x) != x->ne[1] ||
        x->nb[0] != sizeof(float) || weight->ne[0] % 32 != 0)
      continue;
    auto found = std::find_if(transposed.begin(), transposed.end(), [&](const auto& entry) { return entry.first == x; });
    if (found == transposed.end()) found = transposed.insert(transposed.end(), {x, ggml_cont(context, ggml_transpose(context, x))});
    ggml_tensor* arguments[] = {weight, found->second};
    auto* custom = ggml_custom_4d(context, GGML_TYPE_F32, node->ne[0], node->ne[1], 1, 1, arguments, 2, q8_matmul,
                                  GGML_N_TASKS_MAX, nullptr);
    // Turn the MUL_MAT node itself into the custom op, so its consumers and views keep pointing at it.
    node->op = custom->op;
    std::memcpy(node->op_params, custom->op_params, sizeof(node->op_params));
    std::copy(std::begin(custom->src), std::end(custom->src), std::begin(node->src));
    rewritten = true;
  }
  return rewritten;
}

#else

bool flux_image_3_cpu_q8_matmuls(ggml_context*, ggml_tensor*) { return false; }

#endif

}  // namespace vc::media
