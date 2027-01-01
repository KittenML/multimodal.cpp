#pragma once

#include "lm_graph.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

struct ggml_context;

namespace mm_pokka {

// The per-frame decode (LM and flow) and the Vocos stream on the CPU, without ggml's graph: each projection is one
// parallel loop of AVX2 or NEON kernels on a pool that spins between them. The engine also runs the prefill where it
// has a BLAS for it (float32 on Apple). Elsewhere ggml's matrix kernels are faster for the prefix's few hundred rows,
// so the prefill stays a ggml graph and the engine takes the cache rows it wrote.
class CpuEngine {
 public:
  static constexpr int kLatent = 32;

  // The Vocos stream's history: the rows each convolution stage still needs from earlier pushes.
  struct VocoderState {
    static constexpr int kStages = 11;
    std::array<std::vector<float>, kStages> history;
  };

  // Null when this CPU has no kernels or the weights are not in host memory.
  static std::unique_ptr<CpuEngine> create(ggml_context* weights, int threads);
  ~CpuEngine();

  // `time` is the flow's time embedding.
  void set_time(std::span<const float> time);
  // Sizes the cache to `capacity` rows.
  void reserve(int64_t capacity);
  bool runs_prefill() const;
  // The prefix [BOS, voice latents, text tokens]: fills its cache rows.
  void prefill(std::span<const int32_t> tokens, std::span<const float> voice);
  // A layer's cache rows (128 floats each), for a prefill that ran elsewhere.
  float* keys(int layer);
  float* values(int layer);
  // The frame at cache row `position`: writes the row, returns the end logit and the next normalized latent.
  float step(int position, const float* previous, const float* noise, float* latent);

  void reset(VocoderState& state) const;
  // Spectral rows for these latents (none while the stages still fill); `flush` ends the stream.
  std::vector<float> vocode(VocoderState& state, std::span<const float> latents, bool flush);

  struct Data;

 private:
  explicit CpuEngine(std::unique_ptr<Data> data);
  std::unique_ptr<Data> data_;
};

}  // namespace mm_pokka
