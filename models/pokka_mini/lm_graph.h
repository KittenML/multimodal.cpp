#pragma once

#include <array>
#include <cstdint>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace mm_pokka {

struct LmCache {
  static constexpr int kLayers = 12;
  std::array<ggml_tensor*, kLayers> keys{};
  std::array<ggml_tensor*, kLayers> values{};
  int64_t capacity = 0;
};

struct LmStep {
  ggml_tensor* conditioning;
  ggml_tensor* eos;
};

// Allocate the persistent cache in a context separate from the request graph.
// The caller places its tensors on the same backend as the LM weights.
LmCache make_lm_cache(ggml_context* cache_context, int64_t capacity);

// Registers the bidirectional prefill's cache writes in `execution` and returns
// the conditioning prefix [640, 1 + voice_frames + token_count] for tracing.
ggml_tensor* build_lm_prefill(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights,
                             const LmCache& cache, ggml_tensor* positions, ggml_tensor* tokens, ggml_tensor* voice);

// Registers one new causal frame. The caller supplies its absolute position and
// advances `used` only after a successful graph execution. Null previous uses BOS.
LmStep build_lm_step(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights,
                    const LmCache& cache, int64_t used, ggml_tensor* position, ggml_tensor* previous);

}  // namespace mm_pokka
