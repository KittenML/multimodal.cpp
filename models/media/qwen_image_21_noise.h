#pragma once

#include <random>

#include "qwen_image_21_pipeline.h"
#include "vc/portable_random.h"

namespace vc::media {

// The starting noise of one picture. An edit must not start from the noise that drew its reference: with the seed and size
// that made the reference it did, and the edit came out damaged and oversaturated. So the reference's pixels change the
// sequence of an edit. Without references the noise depends on the seed alone.
inline std::vector<float> qwen_image_21_noise(uint64_t seed, std::span<const QwenImage21Reference> references,
                                              size_t samples) {
  std::vector<uint32_t> words{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
  if (!references.empty()) {
    uint64_t pixels = 14695981039346656037ull;  // FNV-1a
    for (const auto& reference : references)
      for (const uint8_t byte : reference.rgba) pixels = (pixels ^ byte) * 1099511628211ull;
    words.insert(words.end(), {static_cast<uint32_t>(pixels), static_cast<uint32_t>(pixels >> 32)});
  }
  std::seed_seq sequence(words.begin(), words.end());
  std::mt19937 random(sequence);
  vc::NormalDistribution gaussian;
  std::vector<float> noise(samples);
  for (auto& sample : noise) sample = gaussian(random);
  return noise;
}

}  // namespace vc::media
