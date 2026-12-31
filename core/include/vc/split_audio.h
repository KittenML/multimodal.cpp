#pragma once
// Cuts a recording into pieces a model can take, at quiet moments, so that few words are cut in two.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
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

// Finds where to end a piece of 16 kHz audio that is still coming in. In the last 15 seconds before the limit, a piece
// ends as soon as 0.3 seconds are quiet next to the rest of it. What counts as quiet grows up to the limit.
class LiveCut {
 public:
  // The next audio of the piece. Returns how much of it the piece takes when it ends there. No limit is 0.
  std::optional<size_t> feed(std::span<const float> pcm, size_t limit) {
    constexpr size_t kTenth = 1600;
    limit = longest_ = std::max(longest_, limit);  // a piece that began with a longer limit keeps it
    const size_t search = std::min<size_t>(limit / 2, 150 * kTenth);
    if (!limit) taken_ += pcm.size();
    for (size_t i = 0; limit && i < pcm.size(); ++i) {
      energy_ += double(pcm[i]) * pcm[i];
      if (++taken_ % kTenth) continue;
      levels_.push_back(std::exchange(energy_, 0));
      if (taken_ + search < limit || levels_.size() < 3) continue;
      const double level = *std::max_element(levels_.end() - 3, levels_.end());
      const auto quieter = std::count_if(levels_.begin(), levels_.end(), [&](double other) { return other < level; });
      const double rise = 1 - double(limit - std::min(limit, taken_)) / double(search);
      if (taken_ >= limit || double(quieter) < 3 + rise * rise * rise * double(levels_.size())) return i + 1;
    }
    return {};
  }
  size_t taken() const { return taken_; }

  // The next piece starts with `again`, the last samples of this one. Speech there would be heard twice, and written
  // twice, so each tenth with more than a fiftieth of the piece's mean energy becomes silence.
  void silence_speech(std::span<float> again) const {
    constexpr size_t kTenth = 1600;
    const double quiet = 0.02 * std::accumulate(levels_.begin(), levels_.end(), 0.0) / double(levels_.size());
    for (size_t t = 1; t <= std::min(again.size() / kTenth, levels_.size()); ++t)
      if (levels_[levels_.size() - t] > quiet) std::ranges::fill(again.subspan(again.size() - t * kTenth, kTenth), 0.f);
  }

 private:
  double energy_ = 0;
  size_t taken_ = 0, longest_ = 0;
  std::vector<double> levels_;  // of each tenth of a second
};

}  // namespace vc
