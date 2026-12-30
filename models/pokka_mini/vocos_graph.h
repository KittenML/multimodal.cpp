#pragma once

struct ggml_context;
struct ggml_tensor;

namespace mm_pokka {

// End-to-end offline Vocos graph. The input is [32, latent frames] and the
// result is [962, latent frames * 8] in the row format expected by VocosIstft.
// The caller owns graph allocation, the weights, and the backend.
ggml_tensor* build_vocos_graph(ggml_context* graph, ggml_context* weights, ggml_tensor* latents);

}  // namespace mm_pokka
