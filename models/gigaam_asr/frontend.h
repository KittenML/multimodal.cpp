// GigaAM's log-mel features: 64 HTK mels of 20 ms power spectra every 10 ms, without padding at the ends.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace mm_gigaam {

constexpr int kSampleRate = 16000, kHop = 160, kFft = 320, kMels = 64;

// Whole 20 ms windows in n samples.
inline int64_t mel_frames(int64_t samples) { return samples < kFft ? 0 : (samples - kFft) / kHop + 1; }

class Frontend {
 public:
  // window: kFft values; filters: kMels rows of kFft / 2 + 1 weights. Both come from the checkpoint.
  Frontend(const float* window, const float* filters);
  // Features of mel frames [first, first + count) of pcm: kMels floats a frame.
  void features(const float* pcm, int64_t first, int64_t count, float* out) const;

 private:
  struct Filter {
    int begin = 0;
    std::vector<float> weights;
  };
  std::array<float, kFft> window_;
  std::array<Filter, kMels> filters_;
  std::vector<std::array<float, 2>> twiddles_;  // of every stage of the complex transform, in the order it reads them
  std::array<std::array<float, 2>, kFft / 2 + 1> split_;  // turn the half-length transform into the real one's bins
};

}  // namespace mm_gigaam
