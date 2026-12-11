// Native NeMo FilterbankFeatures (AudioToMelSpectrogramPreprocessor, eval mode) for
// IndicConformer. Constants (window, mel matrix, sizes) come from the vendor TorchScript
// preprocessor, exported once by tools/prepare_pack.py into vc_pack/fbank.bin, so the
// engine never re-derives them.
//
// Numerics: FP32 class. The vendor runs torch.stft (MKL) and float32 reductions; this
// code mirrors the op order in float where it is cheap and accumulates in double where
// torch's own summation order cannot be reproduced. Features differ from the vendor at
// about 1e-6; transcripts are checked for identity (gate E), not assumed.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vc {

class NemoFbank {
 public:
  explicit NemoFbank(const std::string &pack_path);
  // Returns features [n_mels x F] (mel-major, like the vendor's [1, 80, F]); *n_valid = seq_len.
  // x: mono 16 kHz float waveform; the vendor worker feeds int16 / 32768 (exact in float).
  std::vector<float> compute(const float *x, size_t n, int64_t *n_valid) const;
  std::vector<float> compute(const int16_t *pcm, size_t n, int64_t *n_valid) const;
  // Same, with the per-frame work split over the calling thread plus up to n_helpers threads pinned to
  // helper_cpus (bit-identical: frames are independent; normalisation stays serial).
  std::vector<float> compute(const float *x, size_t n, int64_t *n_valid, const int *helper_cpus, int n_helpers) const;
  int n_mels() const { return n_mels_; }

 private:
  int n_fft_ = 512, hop_ = 160, win_ = 400, n_mels_ = 80, pad_to_ = 0;
  int normalize_ = 1;  // 1 = per_feature
  float preemph_ = 0.97f;
  float log_guard_ = 5.9604644775390625e-08f;  // 2**-24
  float pad_value_ = 0.f;
  float std_eps_ = 1e-5f;
  std::vector<float> window_;              // n_fft, zero-padded and centred like torch.stft
  std::vector<float> fb_;                  // n_mels x (n_fft/2+1)
  std::vector<int> fb_lo_, fb_hi_;         // non-zero column range per mel row
  std::vector<double> cos_, sin_;          // twiddles for the n_fft-point DFT
  std::vector<int> bitrev_;
  void fft(std::vector<double> &re, std::vector<double> &im) const;
};

}  // namespace vc
