#include "qwen_image_21.h"

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MM_QWEN_IMAGE_AVX2_GEMM 1
#endif

namespace vc::media {
namespace {

constexpr int kHeadWidth = 128;
constexpr int kHeads = 32;
constexpr float kNormEpsilon = 1e-6f;

#ifdef MM_QWEN_IMAGE_AVX2_GEMM
// CPU projection GEMM, y[n][m] = sum_k x[n][k] * w[m][k], FP32 accumulation, F32 or BF16 weights.
// GGML's tinyBLAS F32 path has no cache blocking and 4x3 register tiles on AVX2, so the DiT projections are
// limited by L2/L3 bandwidth (0.3-0.9 TFLOP/s on 24 Zen 2 cores). Here each thread packs a 16-row x 256-deep
// weight panel (16 KiB, L1) and sweeps every token over it with 6x16 FMA tiles (12 accumulators).
constexpr int kPanel = 16;
constexpr int kTileRows = 6;
constexpr int kDepth = 256;
constexpr int64_t kRowBlock = 576;  // the 256x256 edit prefix step has ~560 rows: one block

__attribute__((target("avx2,fma"))) inline void transpose8(__m256 r[8]) {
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

// panel[k][j] = w[j][k] for `rows` (<= 16) weight rows and `depth` columns; BF16 widens exactly to F32. Missing rows
// are zero; the vector path covers full panels in steps of 8 columns and scalars cover the tails.
template <typename Weight>
__attribute__((target("avx2,fma"))) void pack_panel(const Weight* w, size_t row_stride, int depth, int rows, float* panel) {
  const auto widen = [](Weight value) {
    if constexpr (sizeof(Weight) == 4) return float(value);
    else return ggml_bf16_to_fp32(value);
  };
  int k = 0;
  if (rows == kPanel) {
    for (; k + 8 <= depth; k += 8) {
      for (int half = 0; half < 2; ++half) {
        __m256 r[8];
        for (int i = 0; i < 8; ++i) {
          const Weight* source = w + (half * 8 + i) * row_stride + k;
          if constexpr (sizeof(Weight) == 4) {
            r[i] = _mm256_loadu_ps(reinterpret_cast<const float*>(source));
          } else {
            const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(source));
            r[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
          }
        }
        transpose8(r);
        for (int i = 0; i < 8; ++i) _mm256_store_ps(panel + (k + i) * kPanel + half * 8, r[i]);
      }
    }
  }
  for (; k < depth; ++k)
    for (int j = 0; j < kPanel; ++j) panel[k * kPanel + j] = j < rows ? widen(w[j * row_stride + k]) : 0.0f;
}

// Accumulators are named, not an array: GCC spilled an array of __m256 to the stack on every k step.
#define MM_TILE_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5)
template <int Rows>
__attribute__((target("avx2,fma"))) void gemm_tile(const float* x, size_t x_stride, const float* panel, int depth,
                                                   float* y, size_t y_stride, bool accumulate) {
#define MM_DECLARE(r) __m256 low##r = _mm256_setzero_ps(), high##r = _mm256_setzero_ps();
#define MM_LOAD(r) if constexpr (Rows > r) if (accumulate) { \
    low##r = _mm256_loadu_ps(y + r * y_stride); high##r = _mm256_loadu_ps(y + r * y_stride + 8); }
#define MM_FMA(r) if constexpr (Rows > r) { const __m256 a = _mm256_broadcast_ss(x + r * x_stride + k); \
    low##r = _mm256_fmadd_ps(a, b0, low##r); high##r = _mm256_fmadd_ps(a, b1, high##r); }
#define MM_STORE(r) if constexpr (Rows > r) { \
    _mm256_storeu_ps(y + r * y_stride, low##r); _mm256_storeu_ps(y + r * y_stride + 8, high##r); }
  MM_TILE_ROWS(MM_DECLARE)
  MM_TILE_ROWS(MM_LOAD)
  for (int k = 0; k < depth; ++k) {
    const __m256 b0 = _mm256_load_ps(panel + k * kPanel), b1 = _mm256_load_ps(panel + k * kPanel + 8);
    MM_TILE_ROWS(MM_FMA)
  }
  MM_TILE_ROWS(MM_STORE)
#undef MM_DECLARE
#undef MM_LOAD
#undef MM_FMA
#undef MM_STORE
}
#undef MM_TILE_ROWS

template <typename Weight>
void gemm_rows(const ggml_tensor* weight, const ggml_tensor* input, ggml_tensor* output, int thread, int threads) {
  alignas(32) static thread_local float panel[kDepth * kPanel];
  alignas(32) static thread_local float tail[kRowBlock * kPanel];  // the last, partial panel's outputs
  const int64_t depth = weight->ne[0], outputs = weight->ne[1], tokens = input->ne[1], batch = weight->ne[2];
  const size_t w_stride = weight->nb[1] / sizeof(Weight), x_stride = input->nb[1] / sizeof(float);
  const size_t y_stride = output->nb[1] / sizeof(float);
  // Work items are (batch, row block, panel), panel innermost: each thread takes a contiguous range, so a thread
  // reuses one row block across its panels. Row blocks bound the activation slab for large inputs (VAE).
  const int64_t panels = (outputs + kPanel - 1) / kPanel, blocks = (tokens + kRowBlock - 1) / kRowBlock;
  const int64_t items = batch * blocks * panels;
  const int64_t first = items * thread / threads, last = items * (thread + 1) / threads;
  for (int64_t group = first / panels; group * panels < last; ++group) {
    const int64_t b = group / blocks, block = group % blocks;
    const auto* w = reinterpret_cast<const Weight*>(static_cast<const char*>(weight->data) + b * weight->nb[2]);
    const auto* x = reinterpret_cast<const float*>(static_cast<const char*>(input->data) + b * input->nb[2]);
    auto* y = reinterpret_cast<float*>(static_cast<char*>(output->data) + b * output->nb[2]);
    const int64_t p0 = std::max(first, group * panels) - group * panels;
    const int64_t p1 = std::min(last, (group + 1) * panels) - group * panels;
    const int64_t n0 = block * kRowBlock, n1 = std::min(tokens, n0 + kRowBlock);
    // Depth blocks outside panels: one 256-deep slice of the row block is reused across this thread's panels.
    for (int64_t k0 = 0; k0 < depth; k0 += kDepth) {
      const int block_depth = int(std::min<int64_t>(kDepth, depth - k0));
      for (int64_t p = p0; p < p1; ++p) {
        const int rows = int(std::min<int64_t>(kPanel, outputs - p * kPanel));
        pack_panel(w + p * kPanel * w_stride + k0, w_stride, block_depth, rows, panel);
        const float* xk = x + k0;
        // A partial panel accumulates in `tail` (16 wide, rows from n0) and is copied out after the last depth block.
        float* yp = rows == kPanel ? y + p * kPanel + n0 * y_stride : tail;
        const size_t stride = rows == kPanel ? y_stride : kPanel;
        int64_t n = n0;
        for (; n + kTileRows <= n1; n += kTileRows)
          gemm_tile<kTileRows>(xk + n * x_stride, x_stride, panel, block_depth, yp + (n - n0) * stride, stride, k0 > 0);
        const auto rest = n1 - n;
        const auto* xr = xk + n * x_stride;
        auto* yr = yp + (n - n0) * stride;
        if (rest == 5) gemm_tile<5>(xr, x_stride, panel, block_depth, yr, stride, k0 > 0);
        else if (rest == 4) gemm_tile<4>(xr, x_stride, panel, block_depth, yr, stride, k0 > 0);
        else if (rest == 3) gemm_tile<3>(xr, x_stride, panel, block_depth, yr, stride, k0 > 0);
        else if (rest == 2) gemm_tile<2>(xr, x_stride, panel, block_depth, yr, stride, k0 > 0);
        else if (rest == 1) gemm_tile<1>(xr, x_stride, panel, block_depth, yr, stride, k0 > 0);
        if (rows < kPanel && k0 + kDepth >= depth)
          for (int64_t row = n0; row < n1; ++row)
            std::copy_n(tail + (row - n0) * kPanel, rows, y + row * y_stride + p * kPanel);
      }
    }
  }
}

void gemm_op(ggml_tensor* output, int thread, int threads, void*) {
  const auto* weight = output->src[0];
  if (weight->type == GGML_TYPE_BF16) gemm_rows<ggml_bf16_t>(weight, output->src[1], output, thread, threads);
  else gemm_rows<float>(weight, output->src[1], output, thread, threads);
}

bool gemm_shapes(const ggml_tensor* weight, const ggml_tensor* input) {
  return (weight->type == GGML_TYPE_F32 || weight->type == GGML_TYPE_BF16) && input->type == GGML_TYPE_F32 &&
         weight->nb[0] == ggml_type_size(weight->type) && input->nb[0] == sizeof(float) && input->ne[0] == weight->ne[0] &&
         input->ne[2] == weight->ne[2] && weight->ne[3] == 1 && input->ne[3] == 1;
}

bool cpu_gemm(const ggml_tensor* weight, const ggml_tensor* input) {
  // Views get their buffer only at allocation, so check the viewed tensor (a reshaped GPU VAE kernel has device data).
  // Weights without any buffer are host pointers into a mapped GGUF (streamed text layers on the CPU).
  const auto* source = weight->view_src ? weight->view_src : weight;
  return qwen_image_21_cpu_gemm_available() && weight->data && (!source->buffer || ggml_backend_buffer_is_host(source->buffer)) &&
         gemm_shapes(weight, input);
}

ggml_tensor* gemm(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  ggml_tensor* args[] = {weight, input};
  return ggml_custom_4d(context, GGML_TYPE_F32, weight->ne[1], input->ne[1], weight->ne[2], 1, args, 2, gemm_op,
                        GGML_N_TASKS_MAX, nullptr);
}
#endif

// Weight projection: the cache-blocked AVX2 GEMM above for weights resident in host memory, GGML elsewhere.
ggml_tensor* linear(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
#ifdef MM_QWEN_IMAGE_AVX2_GEMM
  if (cpu_gemm(weight, input)) return gemm(context, weight, input);
#endif
  return ggml_mul_mat(context, weight, input);
}

// Attention products on the CPU (activations on both sides, so they have no data yet when the graph is built).
ggml_tensor* cpu_matmul(ggml_context* context, ggml_tensor* a, ggml_tensor* b) {
#ifdef MM_QWEN_IMAGE_AVX2_GEMM
  if (qwen_image_21_cpu_gemm_available() && gemm_shapes(a, b)) return gemm(context, a, b);
#endif
  return ggml_mul_mat(context, a, b);
}

ggml_tensor* adaptive_norm(ggml_context* context, ggml_tensor* hidden, ggml_tensor* scale) {
  auto* normalized = ggml_norm(context, hidden, kNormEpsilon);
  return ggml_mul(context, normalized, ggml_scale_bias(context, scale, 1.0f, 1.0f));
}

// Block inputs come from qwen_image_21_condition already as (1 + scale) and tanh(gate).
ggml_tensor* modulated_norm(ggml_context* context, ggml_tensor* hidden, ggml_tensor* scale_plus_one) {
  return ggml_mul(context, ggml_norm(context, hidden, kNormEpsilon), scale_plus_one);
}

ggml_tensor* gated_residual(ggml_context* context, ggml_tensor* hidden, ggml_tensor* projected, ggml_tensor* tanh_gate) {
  return ggml_add(context, hidden, ggml_mul(context, projected, tanh_gate));
}

ggml_tensor* gelu_tanh(ggml_context* context, ggml_tensor* value) {
  auto* square = ggml_sqr(context, value);
  auto* term = ggml_mul(context, value, ggml_scale_bias(context, square, 0.044715f, 1.0f));
  auto* activation = ggml_tanh(context, ggml_scale(context, term, 0.7978845608f));
  return ggml_mul(context, value, ggml_scale_bias(context, activation, 0.5f, 0.5f));
}

ggml_tensor* rotate_heads(ggml_context* context,
                          ggml_tensor* heads,
                          const std::array<ggml_tensor*, 3>& positions) {
  constexpr std::array<int, 3> widths{16, 56, 56};
  size_t offset = 0;
  ggml_tensor* rotated = nullptr;
  for (size_t axis = 0; axis < widths.size(); ++axis) {
    const int width = widths[axis];
    auto* selection = ggml_view_3d(context, heads, width, heads->ne[1], heads->ne[2], heads->nb[1], heads->nb[2], offset);
    auto* axis_heads = ggml_rope_ext(context, ggml_cont(context, selection), positions[axis], nullptr, width,
                                    GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    rotated = rotated ? ggml_concat(context, rotated, axis_heads, 0) : axis_heads;
    offset += ggml_element_size(heads) * width;
  }
  return rotated;
}

// GGML CUDA on sm_80+ runs an F32 matmul with at most 16 activation columns as TF32 tensor-core MMF, which
// loses precision for short prompts (an empty negative prompt leaves about six text tokens). Swapping the
// operands keeps those few-token projections on the FP32 path on every backend; longer inputs are unchanged.
// Quantized weights never take the TF32 MMF path, and widening them in the graph is a quant -> F32 CPY that
// Metal does not implement for k-quants, so they keep the plain quantized matmul.
ggml_tensor* project_text(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  if (input->ne[1] > 16 || ggml_is_quantized(weight->type)) return linear(context, weight, input);
#ifdef MM_QWEN_IMAGE_AVX2_GEMM
  if (cpu_gemm(weight, input)) return linear(context, weight, input);
#endif
  if (weight->type != GGML_TYPE_F32) weight = ggml_cast(context, weight, GGML_TYPE_F32);
  return ggml_cont(context, ggml_transpose(context, ggml_mul_mat(context, input, weight)));
}

}  // namespace

ggml_tensor* qwen_image_21_linear(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  return linear(context, weight, input);
}

bool qwen_image_21_cpu_gemm_available() {
#ifdef MM_QWEN_IMAGE_AVX2_GEMM
  static const bool available = [] {
    const auto* override = std::getenv("MM_QWEN_IMAGE_CPU_GEMM");
    return (!override || std::string_view(override) != "0") &&
           __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  return available;
#else
  return false;
#endif
}

QwenImage21Sequence qwen_image_21_sequence(std::span<const uint8_t> image_slots,
                                          std::span<const QwenImage21ImageShape> shapes) {
  if (shapes.empty()) throw std::invalid_argument("Qwen Image 2.1 requires a target image");
  const auto text_tokens = static_cast<int32_t>(std::count(image_slots.begin(), image_slots.end(), 0));
  if (text_tokens == 0) throw std::invalid_argument("Qwen Image 2.1 requires text embeddings");
  QwenImage21Sequence result;
  int32_t text = 0;
  int32_t offset = 0;
  size_t slot = 0;
  const auto append = [&](int32_t index, int32_t frame, int32_t height, int32_t width,
                          int32_t image, int32_t timestep_index) {
    if (frame >= 8192) throw std::invalid_argument("Qwen Image 2.1 position exceeds the trained RoPE range");
    result.joint_indices.push_back(index);
    result.positions[0].push_back(frame);
    result.positions[1].push_back(height);
    result.positions[2].push_back(width);
    result.image_ids.push_back(image);
    result.timestep_indices.push_back(timestep_index);
  };
  for (size_t image = 0; image < shapes.size(); ++image) {
    while (slot < image_slots.size() && image_slots[slot] == 0) {
      append(text++, offset, offset, offset, -1, 1);
      ++offset;
      ++slot;
    }
    const auto [height, width] = shapes[image];
    if (height <= 0 || width <= 0 || height > 2048 || width > 2048)
      throw std::invalid_argument("Qwen Image 2.1 latent shape exceeds the spatial RoPE range");
    const auto count = height * width;
    const auto end = slot + count / 4;
    const bool target = image + 1 == shapes.size();
    if (count % 4 != 0 || end > image_slots.size() || (target && end != image_slots.size()) ||
        std::find(image_slots.begin() + slot, image_slots.begin() + end, 0) != image_slots.begin() + end)
      throw std::invalid_argument("Qwen Image 2.1 image slots do not match the supplied latent shapes");
    for (int32_t h = 0; h < height; ++h) {
      for (int32_t w = 0; w < width; ++w) {
        append(text_tokens + result.image_tokens++, offset, h - (height - height / 2), w - (width - width / 2),
               static_cast<int32_t>(image), target ? 0 : 1);
      }
    }
    if (target) result.target_tokens = count;
    slot = end;
    offset += std::max(height, width);
  }
  return result;
}

std::vector<float> qwen_image_21_sigmas(int64_t target_tokens, int steps, std::span<const float> configured_sigmas) {
  if (target_tokens <= 0 || (configured_sigmas.empty() && steps <= 0))
    throw std::invalid_argument("Qwen Image 2.1 requires positive token and step counts");
  std::vector<float> schedule(configured_sigmas.begin(), configured_sigmas.end());
  if (schedule.empty()) {
    schedule.reserve(steps + 1);
    for (int step = 0; step < steps; ++step) schedule.push_back(float(steps - step) / steps);
  }
  const float mu = 0.5f + 0.4f * (target_tokens - 256) / (8192 - 256);
  const float shift = std::exp(mu);
  float previous = 1.0f;
  for (auto& sigma : schedule) {
    if (!std::isfinite(sigma) || sigma <= 0 || sigma > previous)
      throw std::invalid_argument("Qwen Image 2.1 sigmas must be positive and nonincreasing");
    previous = sigma;
    sigma = shift / (shift + (1.0f / sigma - 1.0f));
  }
  if (schedule.back() < 1.0f) {
    const float scale = 0.98f / (1.0f - schedule.back());
    for (auto& sigma : schedule) sigma = 1.0f - (1.0f - sigma) * scale;
  }
  schedule.push_back(0.0f);
  return schedule;
}

ggml_tensor* qwen_image_21_euler_step(ggml_context* context,
                                    ggml_tensor* latents,
                                    ggml_tensor* prediction,
                                    ggml_tensor* negative_prediction,
                                    float guidance,
                                    float sigma,
                                    float next_sigma) {
  if (negative_prediction && guidance > 1.0f) {
    auto* delta = ggml_sub(context, prediction, negative_prediction);
    prediction = ggml_add(context, negative_prediction, ggml_scale(context, delta, guidance));
  }
  return ggml_add(context, latents, ggml_scale(context, prediction, next_sigma - sigma));
}

ggml_tensor* qwen_image_21_project_input(ggml_context* context,
                                       ggml_tensor* text,
                                       ggml_tensor* image,
                                       ggml_tensor* joint_indices,
                                       const QwenImage21ProjectionWeights& weights) {
  auto* text_normalized = ggml_mul(context, ggml_rms_norm(context, text, kNormEpsilon),
                                   ggml_scale_bias(context, weights.text_norm, 1.0f, 1.0f));
  auto* text_features = gelu_tanh(context, project_text(context, weights.text_in, text_normalized));
  auto* text_tokens = project_text(context, weights.text_out, text_features);
  auto* image_tokens = linear(context, weights.image_in, image);
  return ggml_get_rows(context, ggml_concat(context, text_tokens, image_tokens, 1), joint_indices);
}

std::array<float, 256> qwen_image_21_timestep(float timestep) {
  std::array<float, 256> result{};
  constexpr int half = result.size() / 2;
  for (int channel = 0; channel < half; ++channel) {
    const float frequency = std::exp(-std::log(10000.0f) * float(channel) / float(half));
    const float angle = timestep * 1000.0f * frequency;
    result[channel] = std::cos(angle);
    result[channel + half] = std::sin(angle);
  }
  return result;
}

QwenImage21Conditioning qwen_image_21_condition(ggml_context* context,
                                               ggml_tensor* timesteps,
                                               ggml_tensor* timestep_indices,
                                               const QwenImage21ProjectionWeights& weights) {
  auto* features = ggml_silu(context, linear(context, weights.time_in, timesteps));
  auto* embedding = ggml_silu(context, linear(context, weights.time_out, features));
  auto* rows = ggml_get_rows(context, linear(context, weights.modulation, embedding), timestep_indices);
  const auto channels = embedding->ne[0];
  std::array<ggml_tensor*, 4> modulation{};
  for (size_t index = 0; index < modulation.size(); ++index) {
    auto* view = ggml_cont(context, ggml_view_2d(context, rows, channels, rows->ne[1], rows->nb[1], index * channels * rows->nb[0]));
    // Once per step instead of in every block: the 32 blocks share these rows (tanh was ~0.9 s of a 256-token CPU step).
    modulation[index] = index % 2 ? ggml_tanh(context, view) : ggml_scale_bias(context, view, 1.0f, 1.0f);
  }
  return {embedding, modulation};
}

ggml_tensor* qwen_image_21_project_output(ggml_context* context,
                                        ggml_tensor* hidden,
                                        ggml_tensor* embedding,
                                        ggml_tensor* timestep_indices,
                                        int64_t target_tokens,
                                        const QwenImage21ProjectionWeights& weights) {
  auto* scale = ggml_get_rows(context, linear(context, weights.final_scale, embedding), timestep_indices);
  const auto offset = hidden->ne[1] - target_tokens;
  auto* target = ggml_view_2d(context, hidden, hidden->ne[0], target_tokens, hidden->nb[1], offset * hidden->nb[1]);
  auto* target_scale = ggml_view_2d(context, scale, scale->ne[0], target_tokens, scale->nb[1], offset * scale->nb[1]);
  return linear(context, weights.output, adaptive_norm(context, target, target_scale));
}

ggml_tensor* qwen_image_21_attention(ggml_context* context,
                                   ggml_tensor* hidden,
                                   ggml_tensor* scale,
                                   ggml_tensor* gate,
                                   const std::array<ggml_tensor*, 3>& positions,
                                   ggml_tensor* mask,
                                   const QwenImage21AttentionWeights& weights,
                                   const QwenImage21PrefixKV* prefix,
                                   std::span<ggml_tensor*> capture,
                                   bool transpose_values,
                                   int64_t flash_queries) {
  const int64_t tokens = hidden->ne[1];
  auto* features = modulated_norm(context, hidden, scale);
  const auto project_heads = [&](ggml_tensor* transform, ggml_tensor* normalization) {
    auto* projected = ggml_reshape_3d(context, linear(context, transform, features), kHeadWidth, kHeads, tokens);
    auto* normalized = ggml_mul(context, ggml_rms_norm(context, projected, kNormEpsilon), normalization);
    return ggml_cont(context, ggml_permute(context, rotate_heads(context, normalized, positions), 0, 2, 1, 3));
  };
  auto* query = project_heads(weights.query, weights.query_norm);
  auto* key = project_heads(weights.key, weights.key_norm);
  auto* value = ggml_reshape_3d(context, linear(context, weights.value, features), kHeadWidth, kHeads, tokens);
  auto* values_by_token = ggml_cont(context, ggml_permute(context, value, 1, 2, 0, 3));
  if (prefix && capture.empty()) {
    // Later steps run only the target rows and attend to the cached prefix keys and values.
    key = ggml_concat(context, prefix->keys, key, 1);
    values_by_token = ggml_concat(context, prefix->values, values_by_token, 0);
  } else if (prefix) {
    // The first step runs the full sequence and stores the prefix keys and values for later steps.
    capture[0] = ggml_cpy(context, ggml_view_3d(context, key, kHeadWidth, prefix->keys->ne[1], kHeads,
                                                key->nb[1], key->nb[2], 0), prefix->keys);
    capture[1] = ggml_cpy(context, ggml_view_3d(context, values_by_token, prefix->values->ne[0], kHeadWidth, kHeads,
                                                values_by_token->nb[1], values_by_token->nb[2], 0), prefix->values);
  }
  const float attention_scale = 1.0f / std::sqrt(float(kHeadWidth));
  if (flash_queries > 0 && flash_queries <= tokens && !prefix && !transpose_values) {
    // Target rows see every key (all-zero mask rows), so they need no mask. Without one, GGML HIP runs the WMMA
    // flash-attention kernel on RDNA3 (with a mask and no grouped heads it falls back to the slower tile kernel) and
    // never materialises the [tokens, tokens, heads] F32 score matrix (2.2 GB for a 1024^2 image).
    const int64_t masked = tokens - flash_queries;
    auto* keys = ggml_cast(context, key, GGML_TYPE_F16);
    auto* values = ggml_cast(context, ggml_permute(context, value, 0, 2, 1, 3), GGML_TYPE_F16);
    auto* open_query = ggml_view_3d(context, query, kHeadWidth, flash_queries, kHeads, query->nb[1], query->nb[2],
                                    masked * query->nb[1]);
    auto* flash = ggml_flash_attn_ext(context, open_query, keys, values, nullptr, attention_scale, 0.0f, 0.0f);
    ggml_prec_set_acc(flash, GGML_PREC_F32);
    auto* combined = ggml_reshape_2d(context, flash, kHeadWidth * kHeads, flash_queries);  // result is [width, heads, rows]
    if (masked > 0) {
      // Text and reference rows: the masked F32 path on their first mask rows (contiguous [keys, masked] view).
      auto* masked_query = ggml_view_3d(context, query, kHeadWidth, masked, kHeads, query->nb[1], query->nb[2], 0);
      auto* masked_rows = ggml_view_2d(context, mask, mask->ne[0], masked, mask->nb[1], 0);
      auto* attention = ggml_soft_max_ext(context, ggml_mul_mat(context, key, masked_query), masked_rows,
                                          attention_scale, 0.0f);
      auto* attended = ggml_mul_mat(context, values_by_token, attention);
      auto* prefix_rows = ggml_reshape_2d(context, ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3)),
                                          kHeadWidth * kHeads, masked);
      combined = ggml_concat(context, prefix_rows, combined, 1);
    }
    auto* projected = linear(context, weights.output, combined);
    return gated_residual(context, hidden, projected, gate);
  }
  auto* scores = transpose_values ? cpu_matmul(context, key, query) : ggml_mul_mat(context, key, query);
  auto* attention = ggml_soft_max_ext(context, scores, mask, attention_scale, 0.0f);
  ggml_tensor* combined = nullptr;
  if (transpose_values) {
    // Queries become the GEMM rows, padded to 16 with zero rows that are dropped below.
    const int64_t queries = attention->ne[1];
    const int64_t padded = (queries + 15) / 16 * 16;
    if (padded != queries) attention = ggml_pad(context, attention, 0, int(padded - queries), 0, 0);
    auto* attended = cpu_matmul(context, attention, values_by_token);  // [padded queries, head width, heads]
    attended = ggml_view_3d(context, attended, queries, kHeadWidth, kHeads, attended->nb[1], attended->nb[2], 0);
    combined = ggml_cont(context, ggml_permute(context, attended, 2, 0, 1, 3));
  } else {
    auto* attended = ggml_mul_mat(context, values_by_token, attention);
    combined = ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3));
  }
  auto* projected = linear(context, weights.output, ggml_reshape_2d(context, combined, kHeadWidth * kHeads, tokens));
  return gated_residual(context, hidden, projected, gate);
}

ggml_tensor* qwen_image_21_feed_forward(ggml_context* context,
                                      ggml_tensor* hidden,
                                      ggml_tensor* scale,
                                      ggml_tensor* gate,
                                      const QwenImage21FeedForwardWeights& weights) {
  auto* features = modulated_norm(context, hidden, scale);
  auto* up = linear(context, weights.projection, features);
  auto* gated = linear(context, weights.gate_projection, features);
  auto* projected = linear(context, weights.output, ggml_swiglu_split(context, gated, up));
  return gated_residual(context, hidden, projected, gate);
}

ggml_tensor* qwen_image_21_transformer(ggml_context* context,
                                     ggml_tensor* text,
                                     ggml_tensor* image,
                                     ggml_tensor* joint_indices,
                                     ggml_tensor* timesteps,
                                     ggml_tensor* timestep_indices,
                                     const std::array<ggml_tensor*, 3>& positions,
                                     ggml_tensor* mask,
                                     int64_t target_tokens,
                                     const QwenImage21ProjectionWeights& projection,
                                     std::span<const QwenImage21BlockWeights> blocks,
                                     std::span<const QwenImage21PrefixKV> prefixes,
                                     std::span<ggml_tensor*> capture,
                                     bool transpose_values,
                                     bool flash_attention) {
  // Without text, the image holds only target rows (cached-prefix steps).
  auto* hidden = text ? qwen_image_21_project_input(context, text, image, joint_indices, projection)
                      : linear(context, projection.image_in, image);
  const auto conditioning = qwen_image_21_condition(context, timesteps, timestep_indices, projection);
  const auto& mod = conditioning.modulation;
  for (size_t i = 0; i < blocks.size(); ++i) {
    hidden = qwen_image_21_attention(context, hidden, mod[0], mod[1], positions, mask, blocks[i].attention,
                                     prefixes.empty() ? nullptr : &prefixes[i],
                                     capture.empty() ? capture : capture.subspan(i * 2, 2), transpose_values,
                                     flash_attention && prefixes.empty() ? target_tokens : 0);
    hidden = qwen_image_21_feed_forward(context, hidden, mod[2], mod[3], blocks[i].feed_forward);
  }
  return qwen_image_21_project_output(context, hidden, conditioning.embedding, timestep_indices, target_tokens, projection);
}

}  // namespace vc::media
