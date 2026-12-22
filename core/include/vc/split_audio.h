#pragma once
// Cuts a recording into pieces a model can take, at quiet moments, so that few words are cut in two.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace vc {

// Samples [begin, end) of 16 kHz audio.
struct AudioPiece {
  size_t begin;
  size_t end;
};

// The start of the quietest 100 ms, by RMS, in [begin, end). The last full window is not scored, as in the processor
// that Cohere publishes.
inline size_t quietest(std::span<const float> pcm, size_t begin, size_t end) {
  constexpr size_t kWindowSamples = 1600;
  if (end - begin <= kWindowSamples) return (begin + end) / 2;
  float lowest = std::numeric_limits<float>::infinity();
  size_t split = begin;
  for (size_t offset = 0; offset < end - begin - kWindowSamples; offset += kWindowSamples) {
    double sum = 0;
    for (const float sample : pcm.subspan(begin + offset, kWindowSamples)) sum += double(sample) * sample;
    const float energy = std::sqrt(static_cast<float>(sum / kWindowSamples));
    if (energy < lowest) {
      lowest = energy;
      split = begin + offset;
    }
  }
  return split;
}

// Pieces of at most `limit` samples. Each cut falls in the last `search` samples before the limit.
inline std::vector<AudioPiece> split_audio(std::span<const float> pcm, size_t limit, size_t search) {
  std::vector<AudioPiece> pieces;
  for (size_t begin = 0; begin < pcm.size();) {
    const size_t end = begin + limit >= pcm.size()
                           ? pcm.size()
                           : std::max(begin + 1, quietest(pcm, begin + limit - search, begin + limit));
    pieces.push_back({begin, end});
    begin = end;
  }
  return pieces;
}

}  // namespace vc
