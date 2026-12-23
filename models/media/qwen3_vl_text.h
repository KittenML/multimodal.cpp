#pragma once

#include <span>

struct ggml_context;
struct ggml_tensor;

namespace vc::media {

struct Qwen3VLTextWeights {
  ggml_tensor* input_norm;
  ggml_tensor* query;
  ggml_tensor* key;
  ggml_tensor* value;
  ggml_tensor* query_norm;
  ggml_tensor* key_norm;
  ggml_tensor* projection;
  ggml_tensor* output_norm;
  ggml_tensor* gate;
  ggml_tensor* up;
  ggml_tensor* down;
};

// One Qwen3-VL conditioner layer in full-sequence prefill mode. RoPE tensors are
// [head width / 2, 1, tokens], with the publisher's interleaved axis selection already applied.
// BF16 weights round activations to BF16 like the publisher's BF16 run, unless float32_activations is set
// (BF16 storage of an FP32 reference: exact when every matmul weight is cast to FP32).
// widen_bf16_weights keeps every activation in F32 with BF16 projection weights, through the CPU projection GEMM
// (exact widening, same math as F32 copies of the weights); use it only when qwen_image_21_cpu_gemm_available().
// publisher_cpu rounds to BF16 wherever PyTorch's CPU run of the BF16 model does, also with widen_bf16_weights: after every
// operation and, unlike the default, in the attention probabilities. Give it RoPE tensors that are rounded too.
ggml_tensor* qwen3_vl_text_layer(ggml_context* context, ggml_tensor* hidden,
                                 ggml_tensor* cosine, ggml_tensor* sine,
                                 ggml_tensor* causal_mask, const Qwen3VLTextWeights& weights,
                                 bool float32_activations = false, bool widen_bf16_weights = false,
                                 bool publisher_cpu = false);

// The two halves of that layer, for callers that stream each half's weights on their own: the residual after
// attention (input_norm to projection), then the layer output (output_norm to down).
ggml_tensor* qwen3_vl_text_attention(ggml_context* context, ggml_tensor* hidden, ggml_tensor* cosine, ggml_tensor* sine,
                                     ggml_tensor* causal_mask, const Qwen3VLTextWeights& weights,
                                     bool float32_activations = false);
ggml_tensor* qwen3_vl_text_mlp(ggml_context* context, ggml_tensor* residual, const Qwen3VLTextWeights& weights,
                               bool float32_activations = false);

// Prefill accepts the prepared text and optional vision embeddings. DeepStack
// inputs have one column per token and zero columns outside vision tokens.
// Image generation uses the final layer output before the model's output norm.
ggml_tensor* qwen3_vl_text_prefill(ggml_context* context, ggml_tensor* embeddings,
                                   ggml_tensor* cosine, ggml_tensor* sine, ggml_tensor* causal_mask,
                                   std::span<const Qwen3VLTextWeights> layers,
                                   std::span<ggml_tensor* const> deepstack = {});

}  // namespace vc::media
