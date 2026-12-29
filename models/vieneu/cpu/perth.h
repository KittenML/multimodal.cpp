// Native port of the Perth implicit watermarker as the vendor applies it (resemble-perth 1.0.1, MIT):
//   PerthImplicitWatermarker.apply_watermark(block, sample_rate=48000)
//   = librosa.resample(48k -> 32k, soxr_hq) -> STFT (n_fft 2048, hop 320, hann, center, reflect) -> log-magnitude
//     normalise -> encoder residual on the first 128 bins (Conv1d 128-256 k1, 5x 256-256 k7, 256-128 k1, LeakyReLU
//     0.01) gated by the frame-energy mask -> denormalise, original phase -> ISTFT -> resample 32k -> 48k (soxr_hq)
//     -> librosa fix_length.
// Arithmetic: fp32 like torch for the spectral and conv math (fixed per-output order); the FFT runs in fp64. On x86
// the resampler is libsoxr (the library python-soxr wraps) with the same quality recipe (SOXR_HQ, single thread), and
// the parity target (VIENEU-21) is SNR >= 60 dB vs resemble-perth on identical blocks and identical get_watermark
// bits. Arm builds have no libsoxr and use a windowed-sinc polyphase resampler (perth.cc): their samples are not
// bit-identical to x86, and what is checked is that resemble-perth's detector reads the mark.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "codec/moss_codec.h"  // vcmc::Par

namespace vcvn {

class Perth {
 public:
  ~Perth();
  static std::unique_ptr<Perth> load(const std::string& vcpk_path, std::string* err);
  // Watermark one 48 kHz mono block in place (n samples; output length == n, as librosa.fix_length makes it).
  // Each call uses its own scratch. With `par` the work is split over its threads (one caller per `par` at a time);
  // the samples are the same bit for bit.
  bool apply48k(std::vector<float>& block, std::string* err, vcmc::Par* par = nullptr) const;

 private:
  Perth() = default;
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace vcvn
