// Cutting a long recording at pauses, as the publisher's transcribe_longform does.
#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace mm_gigaam {

constexpr double kFrameSeconds = 0.04;     // one speech probability
constexpr double kLongest = 30.0;          // seconds the recogniser takes at once

struct Segmentation {
  double merge_gap = 0.7, pad = 0.2, longest = kLongest;
  double threshold = 0.5, neg_threshold = 0.35, min_speech = 0.1, min_silence = 0.1;
};

// The parts to transcribe, in seconds, from the speech probabilities of a recording of `duration` seconds.
std::vector<std::pair<double, double>> segments(std::span<const float> speech, double duration, const Segmentation& options);

}  // namespace mm_gigaam
