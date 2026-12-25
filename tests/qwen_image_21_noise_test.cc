// An edit must not start from the noise that drew its reference; text to image keeps the noise of its seed.
#include <cstdio>

#include "../models/media/qwen_image_21_noise.h"

int main() {
  using vc::media::QwenImage21Reference;
  const std::vector<QwenImage21Reference> first{{{32, 32}, std::vector<uint8_t>(32 * 32 * 4, 1)}};
  auto second = first;
  second[0].rgba[0] = 2;
  const auto draw = [](const std::vector<QwenImage21Reference>& references) {
    return vc::media::qwen_image_21_noise(417, references, 64);
  };
  std::seed_seq sequence{417u, 0u};
  std::mt19937 random(sequence);
  std::normal_distribution<float> gaussian;
  std::vector<float> seeded(64);
  for (auto& sample : seeded) sample = gaussian(random);
  const bool ok = draw({}) == seeded && draw(first) != seeded && draw(first) != draw(second) && draw(first) == draw(first);
  if (!ok) std::fputs("Qwen Image noise: text to image must keep its seed's noise and an edit must differ by reference\n", stderr);
  return ok ? 0 : 1;
}
