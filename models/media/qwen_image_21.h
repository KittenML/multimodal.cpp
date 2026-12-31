#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace vc::media {

// True when the CPU GEMM (cpu_gemm.h) runs the products of host-resident weights. It reads BF16 weights directly, so the
// CPU transformer then keeps its GGUF BF16 weights instead of expanding them to F32.
// Set MM_QWEN_IMAGE_CPU_GEMM=0 before launch to force ggml's CPU matmul.
bool qwen_image_21_cpu_gemm_available();

// weight [in, out] x input [in, tokens] -> [out, tokens] with FP32 accumulation: the CPU projection GEMM for
// host-resident F32/BF16 weights when available, ggml_mul_mat otherwise.
ggml_tensor* qwen_image_21_linear(ggml_context* context, ggml_tensor* weight, ggml_tensor* input);

struct QwenImage21ImageShape {
  int32_t height;
  int32_t width;
};

struct QwenImage21Sequence {
  std::vector<int32_t> joint_indices;
  std::vector<int32_t> timestep_indices;
  std::array<std::vector<int32_t>, 3> positions;
  std::vector<int32_t> image_ids;
  int32_t image_tokens = 0;
  int32_t target_tokens = 0;
};

// Each VLM image slot expands to four latent tokens. Shapes are in reference
// order with the target last. Text embeddings exclude the image slots.
QwenImage21Sequence qwen_image_21_sequence(std::span<const uint8_t> image_slots,
                                          std::span<const QwenImage21ImageShape> shapes);

// The Qwen Image 2.1 FlowMatch Euler schedule, including terminal zero. shift: move the sigmas with the picture size and
// stretch them to end at 0.02. The Turbo checkpoint's scheduler does neither, so its sigmas are used as given.
std::vector<float> qwen_image_21_sigmas(int64_t target_tokens, int steps,
                                     std::span<const float> configured_sigmas = {}, bool shift = true);

ggml_tensor* qwen_image_21_euler_step(ggml_context* context,
                                    ggml_tensor* latents,
                                    ggml_tensor* prediction,
                                    ggml_tensor* negative_prediction,
                                    float guidance,
                                    float sigma,
                                    float next_sigma);

struct QwenImage21ProjectionWeights {
  ggml_tensor* text_norm;
  ggml_tensor* text_in;
  ggml_tensor* text_out;
  ggml_tensor* image_in;
  ggml_tensor* time_in;
  ggml_tensor* time_out;
  ggml_tensor* modulation;
  ggml_tensor* final_scale;
  ggml_tensor* output;
};

// modulation holds, per token: attention (1 + scale), attention tanh(gate), feed-forward (1 + scale), feed-forward tanh(gate).
struct QwenImage21Conditioning {
  ggml_tensor* embedding;
  std::array<ggml_tensor*, 4> modulation;
};

// Joint indices select projected text rows followed by projected image rows. Without an image the text rows are the result.
ggml_tensor* qwen_image_21_project_input(ggml_context* context,
                                       ggml_tensor* text,
                                       ggml_tensor* image,
                                       ggml_tensor* joint_indices,
                                       const QwenImage21ProjectionWeights& weights);

// One 256-channel sinusoidal embedding for each timestep, including the zero
// timestep used by the text and reference-image tokens.
std::array<float, 256> qwen_image_21_timestep(float timestep);

// Without timestep indices every token shares the single timestep: the modulation is one broadcast row.
QwenImage21Conditioning qwen_image_21_condition(ggml_context* context,
                                               ggml_tensor* timesteps,
                                               ggml_tensor* timestep_indices,
                                               const QwenImage21ProjectionWeights& weights);

// Without timestep indices the hidden rows are the target rows of one timestep.
ggml_tensor* qwen_image_21_project_output(ggml_context* context,
                                        ggml_tensor* hidden,
                                        ggml_tensor* embedding,
                                        ggml_tensor* timestep_indices,
                                        int64_t target_tokens,
                                        const QwenImage21ProjectionWeights& weights);

struct QwenImage21AttentionWeights {
  ggml_tensor* query;
  ggml_tensor* key;
  ggml_tensor* value;
  ggml_tensor* output;
  ggml_tensor* query_norm;
  ggml_tensor* key_norm;
};

// Keys and values of the target-independent prefix (text and reference tokens), per block.
// keys: [head width, prefix tokens, heads]; values: [prefix tokens, head width, heads].
// With flash attention both are F16 [head width, heads, prefix tokens].
struct QwenImage21PrefixKV {
  ggml_tensor* keys;
  ggml_tensor* values;
};

// transpose_values (CPU only) has queries as GEMM rows (padded to 16) in the attention-value product.
// rotary_table (CPU GEMM only, from cpu_rotary_table) replaces the graph of small operations by the fused ones in
// cpu_gemm.h; transpose_values is then unused.
// round_inputs rounds the inputs of BF16 projections to BF16 where that is faster (cpu_gemm_rounds, ROCm).
// Positions hold integer frame, height, and width coordinates for each token.
// Scale and gate are the (1 + scale) and tanh(gate) rows from qwen_image_21_condition.
// The additive mask uses [key, query] dimensions and covers text and image blocks.
// flash (accelerators) runs ggml_flash_attn_ext with F16 keys and values and an F32 softmax: with a capture the rows are the
// whole masked prefix, with a prefix they are target rows, which see every key and need no mask (GGML HIP has its
// cooperative-matrix kernel only for that case). Not combined with transpose_values.
// max_score_bytes: without flash and transpose_values, the queries take turns in parts whose F32 scores fit it, with the
// same result. 0 takes them all at once: keys x queries x 32 heads, 8.8 GB for a 1024x1024 edit.
ggml_tensor* qwen_image_21_attention(ggml_context* context,
                                   ggml_tensor* hidden,
                                   ggml_tensor* scale,
                                   ggml_tensor* gate,
                                   const std::array<ggml_tensor*, 3>& positions,
                                   ggml_tensor* mask,
                                   const QwenImage21AttentionWeights& weights,
                                   const QwenImage21PrefixKV* prefix = nullptr,
                                   std::span<ggml_tensor*> capture = {},
                                   bool transpose_values = false,
                                   bool flash = false,
                                   bool round_inputs = false,
                                   ggml_tensor* rotary_table = nullptr,
                                   size_t max_score_bytes = 0);

struct QwenImage21FeedForwardWeights {
  ggml_tensor* projection;
  ggml_tensor* gate_projection;
  ggml_tensor* output;
};

// Hidden states are [channels, tokens]. Scale (1 + scale) and gate (tanh applied) can have one row or one per token.
ggml_tensor* qwen_image_21_feed_forward(ggml_context* context,
                                      ggml_tensor* hidden,
                                      ggml_tensor* scale,
                                      ggml_tensor* gate,
                                      const QwenImage21FeedForwardWeights& weights,
                                      bool round_inputs = false);

struct QwenImage21BlockWeights {
  QwenImage21AttentionWeights attention;
  QwenImage21FeedForwardWeights feed_forward;
};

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
                                     std::span<const QwenImage21PrefixKV> prefixes = {},
                                     std::span<ggml_tensor*> capture = {},
                                     bool transpose_values = false,
                                     bool round_inputs = false);

// The same model in the arithmetic of the published BF16 pipeline on a CPU: BF16 products with FP32 sums, and every result
// rounded to BF16 where PyTorch rounds it. For the CPU GEMM (cpu_gemm.h); timesteps are rounded by the caller.
ggml_tensor* qwen_image_21_bf16_transformer(ggml_context* context,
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
                                          std::span<const QwenImage21PrefixKV> prefixes = {},
                                          std::span<ggml_tensor*> capture = {});
// Asks for FP32 sums in a matmul and, with float_inputs, for inputs that are not rounded. The kernels of GGML CUDA for
// quantized weights take 8-bit inputs only and end the process when asked for more. So where the device does not run the
// matmul as asked, quantized weights get what it does run: GGML's own choice, or with half_inputs FP16 inputs (its ROCm
// kernels, tools/flux_q8f16_ggml.patch). Throws if it runs neither.
// With half_inputs (ROCm) an FP16 weight also takes FP16 inputs with FP32 sums, which its WMMA kernel runs.
void qwen_image_21_matmul_precision(ggml_tensor* matmul, bool float_inputs, bool half_inputs,
                                    const std::function<bool(const ggml_tensor*)>& runs);

// value rounded to BF16 and back
ggml_tensor* qwen_image_21_bf16(ggml_context* context, ggml_tensor* value);

}  // namespace vc::media
