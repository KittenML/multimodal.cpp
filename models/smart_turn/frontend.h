#pragma once

#include <span>
#include <vector>

namespace mm::smart_turn {

inline constexpr int kSampleRate = 16000;
inline constexpr int kSamples = 8 * kSampleRate;
inline constexpr int kMels = 80;
inline constexpr int kFrames = 800;

// Frame-major layout: the 80 frequencies for each frame are contiguous.
std::vector<float> log_mel(std::span<const float> audio);

} // namespace mm::smart_turn
