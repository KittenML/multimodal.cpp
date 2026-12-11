// HiFTGenerator (S3Gen vocoder) for Chatterbox Turbo on CPU, FP32: ConvRNN F0 predictor, nearest x480 upsample,
// SineGen + SourceModuleHnNSF (9 harmonics, voiced threshold, noise), n_fft=16/hop=4 STFT of the source, the
// conv/ConvTranspose/Snake decode, exp/sin magnitude-phase head, iSTFT, clamp, then S3Gen's 20 ms trim fade.
#pragma once

#include <vector>

#include "common.h"

namespace vc::turbo_cpu {

class Hift {
 public:
  void load(const Pack& pk);
  // mel [80][T] (channel-major). src_in (optional, tests): the source signal [480*T] to use instead of SineGen.
  // det_source: SineGen with phase 0 and no noise (tests). Writes the faded waveform (24 kHz) to wav.
  void infer(vcr* r, const float* mel, int T, Rng* rng, std::vector<float>* wav, const float* src_in = nullptr,
             bool det_source = false, std::vector<float>* f0_out = nullptr, std::vector<float>* src_out = nullptr,
             std::vector<float>* raw_out = nullptr);

 private:
  struct RB {  // one (conv1, conv2) pair of a Snake ResBlock
    Conv c1, c2;
    const float *a1, *i1, *a2, *i2;
  };
  void conv(vcr* r, const Conv& c, const float* X, int T, float* Y, const float* R = nullptr);
  int conv_out_len(const Conv& c, int T) const { return (T + 2 * c.pad - c.dil * (c.K - 1) - 1) / c.stride + 1; }
  void resblock(vcr* r, std::vector<RB>& rb, const float* x, int T, int C, float* out);

  std::vector<Conv> f0c_;
  float f0_cls_b_ = 0.0f;
  std::vector<float> f0_cls_w_;
  std::vector<float> src_w_;
  float src_b_ = 0.0f;
  Conv pre_, post_;
  struct Up { LinPtr lin; std::vector<float> bias; int K, Ci, Co, stride, pad; };
  std::vector<Up> ups_;
  std::vector<Conv> sdowns_;
  std::vector<std::vector<RB>> srbs_, rbs_;
  std::vector<float> window_, trim_fade_;
  int nk_ = 3, n_fft_ = 16, hop_ = 4, up_ = 480, harm_ = 8;
  float lrelu_ = 0.1f, limit_ = 0.99f, sine_amp_ = 0.1f, noise_std_ = 0.003f, vthr_ = 10.0f, sr_ = 24000.0f;
};

}  // namespace vc::turbo_cpu
