// Chatterbox Turbo S3Gen render on HIP, FP32 (X tier): speech tokens -> UpsampleConformerEncoder -> 2-step
// meanflow ConditionalDecoder -> HiFT vocoder -> 24 kHz waveform (clamped, trim-faded), the pinned reference's
// S3Token2Wav.inference(speech_tokens + 3 x S3GEN_SIL, ref_dict=conds.gen, n_cfm_timesteps=2) with its own
// counter-based noise (Philox keyed by the request seed) in place of torch's generator.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tth {

class Pack;
struct S3Weights;

// Device-resident weights, shared by every render worker.
class S3GenModel {
 public:
  S3GenModel();
  ~S3GenModel();
  bool load(Pack& pack, std::string* err);
  int prompt_tokens() const { return n_prompt_tok_; }
  int prompt_mel() const { return n_prompt_mel_; }
  const S3Weights* w() const { return w_.get(); }

 private:
  std::unique_ptr<S3Weights> w_;
  int n_prompt_tok_ = 0, n_prompt_mel_ = 0;
};

struct RenderTimes {
  float encoder_ms = 0, estimator_ms = 0, hift_ms = 0, total_ms = 0;
};

// Parity testing only (tools/render_parity.py): replace the renderer's own random draws with the reference's.
struct RenderInject {
  const float* z = nullptr;           // [Tm][80] time-major flow noise (prompt + generated frames)
  const float* phase = nullptr;       // [9] SineGen initial phases (harmonic 0 is 0 in the reference)
  const float* sine_noise = nullptr;  // [9][L] SineGen N(0,1) draws (multiplied by noise_amp in-kernel)
  const float* source = nullptr;      // [L] merged NSF source; skips the f0 predictor and SineGen entirely
};

class Renderer {
 public:
  Renderer();
  ~Renderer();
  // max_gen: the largest number of generated speech tokens a request can have (T3 cap), before the 3 SIL tokens.
  bool init(const S3GenModel* model, int max_gen, std::string* err);
  // tokens: generated speech tokens (< 6561; the caller drops start/stop/out-of-range ids). Appends 3 x S3GEN_SIL.
  // Writes the 24 kHz waveform (float, pre-watermark) to *wav. Returns false and sets *err on failure.
  bool render(const int* tokens, int n, uint64_t seed, std::vector<float>* wav, std::string* err,
              RenderTimes* times = nullptr, const RenderInject* inject = nullptr);
  // Debug: copy of the last mel (generated part, [Tg][80] time-major) and encoder output mu ([Tm][80]).
  std::vector<float> last_mel, last_mu, last_f0;
  bool keep_debug = false;
  void* stream() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace tth
