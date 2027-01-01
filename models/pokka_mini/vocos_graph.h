#pragma once

#include <array>
#include <cstdint>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace mm_pokka {

// End-to-end offline Vocos graph. The input is [32, latent frames] and the
// result is [962, latent frames * 8] in the row format expected by VocosIstft.
// The caller owns graph allocation, the weights, and the backend.
ggml_tensor* build_vocos_graph(ggml_context* graph, ggml_context* weights, ggml_tensor* latents);

struct VocosStream {
  static constexpr int kStages = 11;
  std::array<ggml_tensor*, kStages> cache{};
  std::array<int64_t, kStages> available{};
};

struct VocosStreamStep {
  ggml_tensor* spectrum;
  std::array<int64_t, VocosStream::kStages> available;
};

// The caller places and zeros all caches once before each utterance.
VocosStream make_vocos_stream(ggml_context* cache_context);

// The graph carries cache writes even when no spectral rows are ready. Commit
// the returned counters only after the graph succeeds. Flush once at the end.
VocosStreamStep build_vocos_stream_step(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights,
                                       const VocosStream& state, ggml_tensor* latents, bool flush);

}  // namespace mm_pokka
