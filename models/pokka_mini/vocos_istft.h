#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace mm_pokka {

// Per-utterance overlap-add state for the pinned Pokka Mini 1.1 Vocos.
class VocosIstft {
 public:
  static constexpr std::size_t kFftSize = 960;
  static constexpr std::size_t kHopSize = 240;
  static constexpr std::size_t kBins = kFftSize / 2 + 1;
  static constexpr std::size_t kRowSize = 2 * kBins;

  // Each row contains all log magnitude bins followed by all phase bins.
  void append(std::span<const float> rows, std::vector<float>& output);
  void finish(std::vector<float>& output);
  void reset();

 private:
  void emit_hop(std::vector<float>& output);

  static constexpr std::size_t kLookaheadHops = 2;
  std::array<float, kFftSize> overlap_{};
  std::size_t head_ = 0;
  std::size_t skip_ = kLookaheadHops;
  bool finished_ = false;
};

}  // namespace mm_pokka
