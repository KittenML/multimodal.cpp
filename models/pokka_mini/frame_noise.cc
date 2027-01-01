#include "frame_noise.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>

namespace mm_pokka {
namespace {

using Pair = std::array<uint32_t, 2>;

Pair threefry2x32(Pair key, Pair input) {
  constexpr std::array<int, 8> shifts{13, 15, 26, 6, 17, 29, 16, 24};
  const std::array schedule{key[0], key[1], key[0] ^ key[1] ^ 0x1bd11bdau};
  auto x = input[0] + key[0];
  auto y = input[1] + key[1];
  for (uint32_t step = 1; step <= 5; ++step) {
    for (uint32_t round = 0; round < 4; ++round) {
      x += y;
      y = std::rotl(y, shifts[((step - 1) * 4 + round) % shifts.size()]) ^ x;
    }
    x += schedule[step % 3];
    y += schedule[(step + 1) % 3] + step;
  }
  return {x, y};
}

float gaussian(uint32_t bits) {
  // Giles' two-region inverse-erf approximation, evaluated in F32.
  constexpr float edge = 0x1.fffffep-1f;
  const float value = std::min(static_cast<float>(bits) * 0x1p-31f - edge, edge);
  const float region = -std::log((1.0f - value) * (1.0f + value));
  constexpr std::array central{
      2.8102264e-8f, 3.4327394e-7f, -3.5233877e-6f, -4.3915065e-6f, 0.00021858087f,
      -0.001253725f, -0.0041776816f, 0.24664073f, 1.5014094f,
  };
  constexpr std::array tail{
      -0.00020021426f, 0.00010095056f, 0.0013493432f, -0.0036734284f, 0.0057395087f,
      -0.0076224613f, 0.009438871f, 1.001674f, 2.8329768f,
  };
  const bool inner = region < 5.0f;
  const float t = inner ? region - 2.5f : std::sqrt(region) - 3.0f;
  float p = 0.0f;
  for (const auto coefficient : inner ? central : tail) p = std::fma(p, t, coefficient);
  return std::numbers::sqrt2_v<float> * (p * value);
}

}  // namespace

FrameNoise::FrameNoise(uint64_t seed) : key_{static_cast<uint32_t>(seed >> 32), static_cast<uint32_t>(seed)} {}

std::array<float, FrameNoise::kWidth> FrameNoise::next(float standard_deviation) {
  const auto a = threefry2x32(key_, {0, 2});
  const auto b = threefry2x32(key_, {1, 3});
  key_ = {a[0], b[0]};
  const Pair frame_key{a[1], b[1]};
  constexpr uint32_t half = kWidth / 2;
  std::array<float, kWidth> result;
  for (uint32_t i = 0; i < half; ++i) {
    const auto pair = threefry2x32(frame_key, {i, i + half});
    result[i] = gaussian(pair[0]) * standard_deviation;
    result[i + half] = gaussian(pair[1]) * standard_deviation;
  }
  return result;
}

}  // namespace mm_pokka
