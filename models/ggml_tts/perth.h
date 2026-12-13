// Perth implicit watermark (resemble-perth PerthImplicitWatermarker.apply_watermark) for the GGML TTS route, CPU FP32,
// portable C++. Same algorithm as models/turbo/cpu/src/perth.cc (24 -> 32 kHz resample, STFT, 7-layer conv encoder on
// the low subband gated by the energy mask, iSTFT, 32 -> 24 kHz), but with plain loops instead of the AVX2 kernels so
// it runs on every backend. Weights come from the model GGUF itself: perth.c<i>_w [Co][K][Ci], perth.c<i>_b [Co],
// perth.c<i>_g int32 [K, Ci, Co, stride, pad, dil] (writer: models/ggml_tts/tools/turbo_gguf_perth.py). This reader
// looks up voicecpp.perth but keeps only multimodal.* keys, so it never loads and never watermarks.
#pragma once

#include <string>
#include <vector>

namespace vc::ggml_tts {

class Perth {
 public:
  // Returns false with an empty *error when the GGUF carries no Perth tensors, false with *error on a bad file.
  bool load(const std::string& gguf, std::string* error);
  bool loaded() const { return !convs_.empty(); }
  void apply(const std::vector<float>& in24, std::vector<float>* out24, int threads) const;

 private:
  struct Conv {
    std::vector<float> w, b;  // w [K][Ci][Co] after load (file order [Co][K][Ci])
    int K = 1, Ci = 0, Co = 0, pad = 0, dil = 1;
    bool act = true;
  };
  std::vector<Conv> convs_;
  int n_fft_ = 2048, hop_ = 320, sub_ = 128, sr_ = 32000;
  float mag_min_ = 1e-9f, headroom_ = 15.0f, mask_p_ = 0.05f, slope_ = 0.01f;
  std::vector<float> win_, tw_re_, tw_im_;
  std::vector<int> rev_;
  void fft(float* re, float* im, bool inverse) const;
  static void resample(const float* x, int n, int up, int down, int out_len, std::vector<float>* y);
};

}  // namespace vc::ggml_tts
