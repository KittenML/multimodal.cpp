#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace mm_tiny_voca {

// Source-filter dimensions of the published TinyVoca F32 checkpoint.
inline constexpr int sample_rate = 24000;
inline constexpr int frame_hop = 256;
inline constexpr std::size_t max_frames = 3000;
inline constexpr int harmonic_channels = 98;
inline constexpr int noise_channels = 36;

// Each head is stored as a row per acoustic frame. Noise is supplied by the
// caller so the same excitation can be reused across implementations.
std::vector<float> synthesize_pcm(std::span<const float> f0,
                                  std::span<const float> harmonic_head,
                                  std::span<const float> noise_head,
                                  std::span<const float> white_noise);

}  // namespace mm_tiny_voca
