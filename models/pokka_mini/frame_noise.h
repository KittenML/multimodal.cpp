#pragma once

#include <array>
#include <cstdint>

namespace mm_pokka {

// Matches the publisher's MLX-compatible frame-local Gaussian sampling.
class FrameNoise {
 public:
  static constexpr int kWidth = 32;
  explicit FrameNoise(uint64_t seed);
  std::array<float, kWidth> next(float standard_deviation);

 private:
  std::array<uint32_t, 2> key_;
};

}  // namespace mm_pokka
