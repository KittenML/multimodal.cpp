// Perth implicit watermarker (resemble-perth PerthImplicitWatermarker.apply_watermark) on CPU, FP32:
// 24 -> 32 kHz resample, STFT (n_fft 2048, hop 320, periodic Hann, centred), dB magnitude normalised to the
// model range, the 7-layer conv encoder on the lowest `subband` bins gated by the energy mask, back to linear
// magnitude, iSTFT, 32 -> 24 kHz resample. Output lengths follow librosa's fix_length (ceil) and torch.istft.
// The resampler is a linear-phase Kaiser-windowed sinc polyphase filter (the reference uses soxr HQ); both are
// transparent in the passband, so outputs agree to a high SNR, not bit for bit.
#pragma once

#include <vector>

#include "common.h"

namespace vc::turbo_cpu {

class Perth {
 public:
  void load(const Pack& pk);
  void apply(vcr* r, const std::vector<float>& in24, std::vector<float>* out24);
  static void resample(const float* x, int n, int up, int down, int out_len, std::vector<float>* y);

 private:
  std::vector<Conv> convs_;
  std::vector<bool> acts_;
  int n_fft_ = 2048, hop_ = 320, sub_ = 128, sr_ = 32000;
  float mag_min_ = 1e-9f, headroom_ = 15.0f, mask_p_ = 0.05f, slope_ = 0.01f;
  std::vector<float> win_;
  std::vector<float> tw_re_, tw_im_;  // FFT twiddles
  std::vector<int> rev_;
  void fft(float* re, float* im, bool inverse) const;
};

}  // namespace vc::turbo_cpu
