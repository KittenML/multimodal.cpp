// MOSS-Audio-Tokenizer-Nano streaming decoder (VieNeu-TTS v3 Turbo codec), native fp32 CPU (AVX2/FMA).
// Replaces the vendor ONNX `decode_step` graph in the serving path.
//
// Semantics follow the vendor fp32 decode_step graph (moss_audio_tokenizer_decode_step.onnx, codec ceff0d07):
//   16 RLFQ codebooks (8-d) -> 1x1 conv 8->512 each, summed in codebook order -> 1x1 conv 512->768
//   -> patch 4 -> 4 causal transformer stages (d 256, 4 heads x 64, FFN 1024 exact-erf GELU, pre-LayerNorm,
//      layer scale, interleaved-pair RoPE theta 1e4 on absolute positions, local attention window
//      500/800/1200/1600 at 50/100/200/400 Hz; patch 2 between stages) -> patch 240 -> interleaved stereo 48 kHz.
// Exactness contract (ours vs ours): every output sample depends only on the codes, never on how frames are
// split into decode calls or on the thread count (fixed per-row GEMM K order, per-query attention, no
// split-K), so streaming == full decode bit for bit. Versus the ONNX reference the arithmetic is fp32 with
// different summation orders and transcendental implementations: parity is SNR-based (see codec_parity.py).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vcmc {

constexpr int kSamplesPerFrame = 3840;  // mono samples at 48 kHz per 12.5 Hz code frame
constexpr int kCodebooks = 16;

// Parallel-for provider (the plugin backs it with its pinned worker pool). run() returns when all tasks ran.
struct Par {
  virtual ~Par() = default;
  virtual int threads() const = 0;
  virtual void run(int ntasks, const std::function<void(int task)>& f) = 0;
};
struct SerialPar final : Par {
  int threads() const override { return 1; }
  void run(int n, const std::function<void(int)>& f) override {
    for (int i = 0; i < n; ++i) f(i);
  }
};

struct Weights;
struct Stream;
void destroy_stream(Stream* s);
struct StreamDeleter {
  void operator()(Stream* s) const { destroy_stream(s); }
};
using StreamPtr = std::unique_ptr<Stream, StreamDeleter>;

class Codec {
 public:
  ~Codec();
  static std::unique_ptr<Codec> load(const std::string& pack_path, std::string* err);
  StreamPtr new_stream() const;
  // Decode n frames (codes: n x 16 int32, frame-major) continuing `s`. Writes n*3840 mono samples
  // ((L+R)/2, fp32) to mono and, if stereo != nullptr, n*3840*2 interleaved L/R samples.
  void decode(Stream& s, const int32_t* codes, int n, float* mono, float* stereo, Par& par) const;
  size_t weight_bytes() const;

 private:
  Codec() = default;
  std::unique_ptr<Weights> w_;
};

}  // namespace vcmc
