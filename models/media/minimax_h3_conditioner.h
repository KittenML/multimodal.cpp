#pragma once

struct ggml_context;
struct ggml_tensor;

namespace vc::media {

struct MiniMaxH3ConditionerWeights {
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
// [64, 1, tokens], with the publisher's interleaved axis selection already applied.
ggml_tensor* minimax_h3_conditioner_layer(ggml_context* context, ggml_tensor* hidden,
                                         ggml_tensor* cosine, ggml_tensor* sine,
                                         ggml_tensor* causal_mask,
                                         const MiniMaxH3ConditionerWeights& weights);

}  // namespace vc::media
