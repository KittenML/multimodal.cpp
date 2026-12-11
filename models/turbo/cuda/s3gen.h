// Chatterbox Turbo S3Gen render, CUDA, X tier (fp32 FFMA everywhere, no TF32):
//   speech tokens -> UpsampleConformerEncoder -> 2-step meanflow ConditionalDecoder -> HiFT vocoder -> 24 kHz PCM
// with R-exact semantics: the pinned reference's S3Token2Wav.inference(speech_tokens + 3 x S3GEN_SIL,
// ref_dict = built-in voice, n_cfm_timesteps = 2, finalize = True), then the trim fade. The encoder and the estimator
// run over the prompt tokens plus the generated tokens (bidirectional attention), exactly as the reference does.
// Noise: counter-based Philox keyed by the request seed (the reference uses torch's generator).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common.h"

namespace turbo {

class Pack;

struct RenderJob {
  std::vector<int> tokens;  // generated speech tokens (< 6561), WITHOUT the 3 trailing SIL tokens
  uint64_t seed = 0;
  // outputs
  std::vector<float> mel;   // flow output: generated mel [80][Tm] (host)
  std::vector<float> wav;   // 24 kHz, clamped to +-0.99, trim-faded (pre-watermark)
  // optional debug captures (set want_debug)
  bool want_debug = false;
  std::vector<float> dbg_mu;   // encoder_proj output [T2][80] (time-major), whole utterance incl. prompt
  std::vector<float> dbg_mel;  // generated mel [80][Tm] (channel-major)
  std::vector<float> dbg_f0;   // [Tm]
  // optional injected noise (parity tests): z [80][T2] for the CFM; sine phases [9]; if empty, Philox is used
  std::vector<float> inject_z;
  bool inject_no_source_noise = false;  // parity: zero the SineGen noise and phases
};

struct RenderStats {
  double encoder_ms = 0, estimator_ms = 0, hift_ms = 0;
  int rows = 0;
};

class S3Gen {
 public:
  // role: 0 = flow + vocoder, 1 = flow only, 2 = vocoder only. Uploads the weights it needs; throws turbo::Error.
  explicit S3Gen(const Pack& pack, int stream_priority = 0, int role = 0);
  ~S3Gen();
  int prompt_tokens() const;
  int prompt_frames() const;
  // Render a batch of jobs (one batched flow, per-row HiFT). Thread-compatible: one caller at a time per S3Gen
  // workspace; create one S3Gen per render thread (weights are shared through the Pack's device copies).
  void render(std::vector<RenderJob*>& jobs, RenderStats* stats = nullptr);  // flow + vocode
  // The two stages separately (one S3Gen object per thread: each owns its stream, handles and workspaces).
  void flow(std::vector<RenderJob*>& jobs, RenderStats* stats = nullptr);    // encoder + meanflow -> job.mel
  void vocode(RenderJob& job, RenderStats* stats = nullptr);                 // HiFT + trim fade -> job.wav
  Gpu& gpu();

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace turbo
