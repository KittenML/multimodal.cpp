// The model's log-mel features, those of WhisperFeatureExtractor: 128 bins of 25 ms power spectra every 10 ms, with the ends of
// the recording mirrored and everything 80 dB below its loudest value cut off.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace mm_qwen3_aligner {

constexpr int kSampleRate = 16000, kHop = 160, kFft = 400, kMels = 128, kChunk = 100;
constexpr size_t kShortest = 8000;  // samples: a shorter recording is filled up with silence

struct Filter {  // of one mel band: the first bin it hears and the weights from there on
  int begin = 0;
  std::vector<float> weights;
};

class Frontend {
 public:
  // window: kFft values; filters: kMels rows of kFft / 2 + 1 weights.
  Frontend(std::span<const float> window, std::span<const float> filters);

  static int frames(size_t samples) { return static_cast<int>((samples < kShortest ? kShortest : samples) / kHop); }
  // The features in chunks of kChunk frames, of which the last is filled up with zeros: [kChunk, kMels, chunks].
  std::vector<float> features(std::vector<float> pcm) const;

 private:
  std::array<float, kFft> window_;
  std::array<Filter, kMels> filters_;
  std::vector<std::array<float, 2>> twiddles_;  // of every stage of the complex transform, in the order it reads them
  std::array<std::array<float, 2>, kFft / 2 + 1> split_;  // turn the half-length transform into the real one's bins
};

}  // namespace mm_qwen3_aligner
