// Perth implicit watermark (resemble-perth 1.x PerthImplicitWatermarker.apply_watermark), native: the step the pinned
// reference applies to every Chatterbox Turbo output. CPU: soxr HQ resampling 24 -> 32 kHz and back (libsoxr, the
// library python-soxr wraps; librosa.resample's fix_length), STFT/iSTFT (n_fft 2048, hop 320, periodic Hann, centre,
// reflect), dB normalisation, mask; GPU: the 7-layer conv encoder on the 128 lowest bins (vck FP32 conv family).
// Weights perth.c{0..6} come from the weight pack (tools/make_pack.py).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tth {

class Pack;
struct PerthWeights;

class PerthModel {
 public:
  PerthModel();
  ~PerthModel();
  bool load(Pack& pk, std::string* err);
  const PerthWeights* w() const { return w_.get(); }

 private:
  std::unique_ptr<PerthWeights> w_;
};

class PerthMarker {
 public:
  PerthMarker();
  ~PerthMarker();
  // max_samples: the longest 24 kHz input this marker will see.
  bool init(const PerthModel* m, int64_t max_samples, std::string* err);
  // In place on 24 kHz float PCM; the length can change by the resampling round trip, exactly as the reference.
  bool apply(std::vector<float>* wav, std::string* err);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace tth
