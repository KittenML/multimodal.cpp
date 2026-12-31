// Perth implicit watermark (resemble-perth, PerthImplicitWatermarker.apply_watermark) for the Turbo plugin:
//   24 kHz -> soxr HQ -> 32 kHz -> STFT(2048, hop 320, hann, center/reflect) -> dB magnitude (normalised) and phase
//   -> sub-band encoder (Conv1d k1, 5 x k7, k1; leaky ReLU) * energy mask added to the low 2 kHz band
//   -> magnitude/phase back to a spectrum -> iSTFT -> soxr HQ -> 24 kHz.
// GPU (cuFFT + the vck convolutions) for the spectral part, libsoxr (LGPL, shared library) for the two resamplers.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "common.h"

namespace turbo {

class Pack;

class Perth {
 public:
  explicit Perth(const Pack& pack, int stream_priority = 0);  // throws turbo::Error without perth tensors
  ~Perth();
  // In place: wav (24 kHz) -> watermarked wav (24 kHz; the reference's length rule, see perth.cu).
  void apply(std::vector<float>& wav, int sample_rate);
  double last_ms = 0;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// The two cuFFT plans of the watermark on the stream st, ready to run: kFftFrames real transforms of length nfft to
// nfft / 2 + 1 bins, and back. Made once per load, never while sounds are made.
constexpr int kFftFrames = 64;
void fft_plans(int nfft, cudaStream_t st, int* forward, int* inverse);

// libsoxr one-shot resample with python-soxr's "soxr_hq" settings, then librosa's fix_length to
// ceil(n * out / in) samples.
std::vector<float> soxr_resample(const std::vector<float>& x, double in_rate, double out_rate);

}  // namespace turbo
