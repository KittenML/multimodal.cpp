#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;

namespace vc::media {

struct FluxImage3BlockWeights {
  ggml_tensor* query;
  ggml_tensor* key;
  ggml_tensor* value;
  ggml_tensor* query_norm;
  ggml_tensor* key_norm;
  ggml_tensor* attention_out;
  ggml_tensor* mlp_in;
  ggml_tensor* mlp_out;
  // Fused layout: the rows of query, key, value and mlp_in in one matrix, used instead of those four. Query and key
  // rows (and their norms) are in half-split rotary order.
  ggml_tensor* fused_in;
};

// RoPE positions, one tensor per axis (adjacent pairs). With factors (flux_image_3_rope_factors), axes[0] holds the four
// axes back to back and all of them rotate in one op; the query and key weights are then in half-split order.
struct FluxImage3Positions {
  static constexpr int kAxisWidth = 32;
  std::array<ggml_tensor*, 4> axes{};
  ggml_tensor* factors = nullptr;
  // Metal keeps adjacent pairs and repeats the four positions for each head.
  ggml_tensor* interleaved = nullptr;
};

// Consecutive tokens that share one timestep, with their modulation vectors (gain = 1 + scale).
struct FluxImage3Segment {
  int64_t tokens;
  ggml_tensor* shift;
  ggml_tensor* gain;
};

// One packed block with tensor rows in token order. The optional mask keeps different samples separate.
ggml_tensor* flux_image_3_block(ggml_context* context,
                              ggml_tensor* hidden,
                              ggml_tensor* shift,
                              ggml_tensor* scale,
                              ggml_tensor* gate,
                              const FluxImage3Positions& positions,
                              ggml_tensor* mask,
                              const FluxImage3BlockWeights& weights,
                              bool bfloat_compute = false, float spatial_rope_scale = 1.0f);
using FluxImage3Product = ggml_tensor* (*)(ggml_context*, ggml_tensor*, ggml_tensor*);

// The same block over the fused weight layout: three matmuls instead of six, flash attention and one RoPE op per query and
// key. segments cover the tokens in order, gate is per token or one vector. Needs flux_image_3_fused_supported.
// slice_projection, for a card without room for the wide matmul and the MLP: they run over kFluxImage3ProjectionTokens
// tokens at a time. Attention still sees every token.
inline constexpr int64_t kFluxImage3ProjectionTokens = 12288;
ggml_tensor* flux_image_3_fused_block(ggml_context* context, ggml_tensor* hidden, std::span<const FluxImage3Segment> segments,
                                    ggml_tensor* gate, const FluxImage3Positions& positions,
                                    const FluxImage3BlockWeights& weights, FluxImage3Product product = nullptr,
                                    bool slice_projection = false);

struct FluxImage3Stream {
  ggml_tensor* tokens;
  ggml_tensor* timesteps;
  FluxImage3Positions positions;
  ggml_tensor* projection;  // null: tokens are already projected to the model width
  ggml_tensor* early_modulation;
  ggml_tensor* joint_modulation;
  std::span<const FluxImage3BlockWeights> early_blocks;
};

struct FluxImage3DenoiserWeights {
  ggml_tensor* time_in;
  ggml_tensor* time_out;
  ggml_tensor* reference_time_in;
  ggml_tensor* reference_time_out;
  ggml_tensor* final_modulation;
  ggml_tensor* final_projection;
  std::span<const FluxImage3BlockWeights> joint_blocks;
};

// Denoise one sample. Streams are target latents, ordered reference latents,
// and text context. The reference stream can be absent for text-to-image.
// Makes every MUL_MAT under output whose weight leaf is not F32 compute in FP32, so compact (Q8_0 or BF16) storage
// computes like F32 storage. Call before building the real graph. On macOS, supported SME projections expand only
// a panel at a time. Otherwise pass the real graph as ordered to put each cast right before its matmul.
// A matmul the blas backend accepts keeps its packed weight: with OpenBLAS linked (MM_FLUX_CBLAS) it becomes a panel
// op (cache-sized FP32 panels, per-thread SGEMM); otherwise ggml-blas expands it into one reused FP32 buffer.
void flux_image_3_float32_weights(ggml_context* context, ggml_tensor* output, ggml_backend* blas = nullptr,
                                  ggml_cgraph* ordered = nullptr, ggml_backend* device = nullptr);
// CPU only: rewrites every MUL_MAT under output whose weight leaf is Q8_0 into an AVX2 kernel that reads the
// GGUF blocks in place and computes in FP32 (exact dequantization, FP32 FMA sums), instead of an in-graph F32
// copy of the weight. Returns false (graph unchanged) without AVX2/FMA/F16C. Call before flux_image_3_float32_weights.
bool flux_image_3_cpu_q8_matmuls(ggml_context* context, ggml_tensor* output);

// Rewrites every MUL_MAT under output with a Q8_0 weight leaf and an F32 input so the input is split into
// `planes` (2 or 3) stacked pieces whose products are summed: with 8-bit activation kernels (MMQ) the result
// keeps about 8 * planes bits of each input block instead of 8. When `backend` runs such a matmul in one kernel
// (src1 precision F32 or F16 accepted for Q8_0), only the precision is set. Call before building the real graph.
void flux_image_3_activation_planes(ggml_context* context, ggml_tensor* output, int planes, ggml_backend* backend = nullptr);
// Marks every MUL_MAT under output whose weight leaf is F16 or quantized: src1 may be rounded to F16 but not quantized,
// and sums accumulate in F32 (GGML_PREC_F16 / GGML_PREC_F32). Needs a GGML that honours it (tools/flux_q8f16_ggml.patch).
void flux_image_3_float16_activations(ggml_context* context, ggml_tensor* output);
// Marks every MUL_MAT under output whose weight leaf is BF16 with GGML_PREC_BF16, so a GPU backend runs it as a
// BF16 tensor-core GEMM (inputs rounded to BF16, as the publisher's BF16 pipeline does) instead of widening the
// weight to FP32 SGEMM. On NVIDIA, GGML accumulates and writes these in FP32. The pipeline keeps FP32 for the rest.
void flux_image_3_bfloat16_matmuls(ggml_context* context, ggml_tensor* output);

// GPUs of compute capability 8.0 (A100, A30) and 9.0 (H100, H200) have no fused GeForce kernels, and run a matmul with a
// quantized weight in GGML's quantized kernels, on 8-bit activations. Rebuilding the weight as BF16 on the GPU first and
// multiplying on BF16 tensor cores is faster there.
bool flux_image_3_wants_dense_matmuls(ggml_backend* backend);

// Rewrites every such MUL_MAT under output that the backend can rebuild; call before building the real graph.
void flux_image_3_dense_matmuls(ggml_context* context, ggml_tensor* output, ggml_backend* backend);

// Matmuls over F16 weights and flash attention may add up products in F16 (fast_f16_sums.h).
void flux_image_3_float16_sums(ggml_context* context, ggml_tensor* output);

ggml_tensor* flux_image_3_denoiser(ggml_context* context,
                                 const std::array<FluxImage3Stream, 3>& streams,
                                 const FluxImage3Positions& joint_positions,
                                 ggml_tensor* reference_time,
                                 const FluxImage3DenoiserWeights& weights,
                                 bool bfloat_compute = false, float spatial_rope_scale = 1.0f,
                                 bool fused = false, bool bfloat_conditioning = false,
                                 std::vector<ggml_tensor*>* joint_states = nullptr,  // the hidden state before the first joint block and after each
                                 bool slice_projection = false);

// The fused denoiser for x86 CPUs, on the kernels of cpu_gemm.h (cpu_gemm_kernel() must not be none). Takes the unfused
// weights; `rows` (I32) holds for every token of text, target and references, in this order, the number of its stream among
// those that are present. bfloat: BF16 arithmetic, rounded after every operation where the published pipeline rounds, for
// BF16 and quantised weights; else FP32.
ggml_tensor* flux_image_3_cpu_denoiser(ggml_context* context, const std::array<FluxImage3Stream, 3>& streams,
                                       const FluxImage3Positions& positions, ggml_tensor* rows, ggml_tensor* reference_time,
                                       const FluxImage3DenoiserWeights& weights, bool bfloat);
// input x weight on the same kernels and in the same arithmetic.
ggml_tensor* flux_image_3_cpu_projection(ggml_context* context, ggml_tensor* weight, ggml_tensor* input, bool bfloat);

// Whether the backend can round to BF16 and back, which bfloat_conditioning needs.
bool flux_image_3_bfloat_conditioning_supported(ggml_backend* backend);

// Whether the backend runs the fused block (flash attention without a mask and the four-axis RoPE op).
bool flux_image_3_fused_supported(ggml_backend* backend);
// Frequency factors that make ggml's multi-axis RoPE reproduce the four FLUX axes.
std::array<float, 64> flux_image_3_rope_factors(float spatial_scale);

}  // namespace vc::media
