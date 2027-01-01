#pragma once

#include <ggml-backend.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace mm_pokka {

struct SynthesisOptions {
  float temperature = 0.3f;
  float eos_threshold = -4.0f;
  int32_t max_frames = 300;
  int32_t min_steps_before_eos = 6;
  int32_t steps_after_eos = 2;
  int32_t chunk_frames = 4;
  uint64_t seed = 470;
};

struct SynthesisStats {
  int32_t frames = 0;
  int32_t eos_frame = -1;
  int64_t samples = 0;
  double prefill_ms = 0.0;
  double ttfa_ms = 0.0;
  double total_ms = 0.0;
  bool cancelled = false;
  int64_t cache_rows = 0;  // what attention covered for each frame
};

class SynthesisRunner {
 public:
  static constexpr int kSampleRate = 24000;

  using AudioSink = std::function<bool(std::span<const float>)>;
  using CancelCheck = std::function<bool()>;
  // EOS logit and denormalized Vocos input for this frame.
  using FrameTrace = std::function<void(float, std::span<const float>)>;

  // The backend and weight tensors remain owned by the caller.
  SynthesisRunner(ggml_backend_t backend, ggml_context* weights, int cpu_threads = 0, int gpu_device = -1);
  ~SynthesisRunner();

  // Emits mono PCM in order. A false sink return or a true cancellation check
  // stops before the next decode step. An optional noise fixture overrides RNG.
  // When supplied, on_final_audio receives the decoder flush instead of on_audio.
  SynthesisStats synthesize(std::span<const int32_t> tokens, ggml_tensor* voice, const SynthesisOptions& options,
                             const AudioSink& on_audio, const CancelCheck& cancelled = {},
                             std::span<const float> noise = {}, const FrameTrace& trace = {},
                             const AudioSink& on_final_audio = {});

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

}  // namespace mm_pokka
