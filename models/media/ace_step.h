#pragma once

#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vc::media {

// The publisher's GenerationParams for text (and lyrics) to music with the turbo checkpoint; the same defaults.
struct AceStepRequest {
  std::string caption, lyrics;
  std::string vocal_language = "unknown";
  int bpm = 0;                          // 0: the LM picks one, or "N/A"
  std::string keyscale, timesignature;  // empty: the LM picks
  double duration = 0;                  // seconds, 10-600; 0: the LM picks (120 without it)

  // The transformer's sampler
  int steps = 8;
  float shift = 3.0f;
  std::vector<float> timesteps;  // replaces steps and shift; each is moved to the nearest trained timestep
  std::string sampler = "euler";  // or "heun"
  std::string method = "ode";     // or "sde"
  bool dcw = true;
  std::string dcw_mode = "double";  // low, high, double, pix (Haar wavelet)
  float dcw_scaler = 0.05f, dcw_high_scaler = 0.02f;
  float velocity_norm_threshold = 0, velocity_ema_factor = 0;
  float latent_shift = 0, latent_rescale = 1;

  // The 5 Hz planner
  bool thinking = true;  // the LM writes the audio codes that guide the transformer
  bool use_cot_metas = true, use_cot_caption = true, use_cot_language = true, constrained = true;
  float lm_temperature = 0.85f, lm_cfg_scale = 2.0f, lm_top_p = 0.9f, lm_repetition_penalty = 1.0f;
  int lm_top_k = 0;
  std::string lm_negative_prompt = "NO USER INPUT";
  std::vector<int> audio_codes;  // given codes (0-63999, 5 a second): the LM is not run

  // Output
  bool normalize = true;
  float normalization_db = -1.0f;
  float fade_in = 0, fade_out = 0;  // seconds

  uint64_t seed = 0;
  std::vector<float> noise;  // [64 x frames] initial latent, for comparisons; empty: drawn from the seed
};

struct AceStepOutput {
  std::vector<float> samples;  // interleaved stereo at 48 kHz
  int sample_rate = 48000;
  std::vector<int> codes;  // the audio codes that guided the transformer
  std::string caption, language, keyscale, timesignature;
  int bpm = 0;
  double duration = 0;
  std::vector<float> latent;  // the final [64 x frames] latent, for comparisons
};

// ACE-Step 1.5 turbo: a Qwen3 planner that writes metadata and 5 Hz audio codes, a Qwen3 text encoder, a flow
// transformer over 25 Hz latents and the Oobleck VAE decoder (48 kHz stereo).
class AceStep {
 public:
  // Weights stay on the device; when it cannot hold them all, each stage loads its own and frees the others.
  AceStep(const std::filesystem::path& transformer, const std::filesystem::path& lm, const std::filesystem::path& text_encoder,
          const std::filesystem::path& vae, ggml_backend* backend);
  ~AceStep();
  AceStep(const AceStep&) = delete;
  AceStep& operator=(const AceStep&) = delete;

  // cancel() throws to stop between steps; progress(done, total) follows LM tokens and denoising steps.
  AceStepOutput generate(const AceStepRequest& request, const std::function<void()>& cancel = {},
                         const std::function<void(int, int)>& progress = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media
