#pragma once

struct ggml_context;
struct ggml_tensor;

namespace mm_pokka {

// Time embeddings for the fixed interval used by one-step LSD decode. This is
// invariant across frames and can be evaluated once after loading the weights.
ggml_tensor* build_flow_time_embedding(ggml_context* graph, ggml_context* weights);

// [640, batch] LM conditioning and [32, batch] injected noise produce the next
// normalized latent [32, batch]. time_embedding is the shared [768] vector.
ggml_tensor* build_flow_step(ggml_context* graph, ggml_context* weights, ggml_tensor* conditioning,
                             ggml_tensor* noise, ggml_tensor* time_embedding);

}  // namespace mm_pokka
