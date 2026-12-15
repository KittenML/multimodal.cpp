#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace vc::media {

// image_tokens is the packed latent sequence length, width / 16 * height / 16.
// The shift extrapolates beyond 4096 tokens, as in the publisher sampler.
inline float flux_1_dev_timestep(int step, int steps, int64_t image_tokens) {
  if (steps <= 0 || step < 0 || step > steps || image_tokens <= 0) {
    throw std::invalid_argument("FLUX.1-dev requires 0 <= step <= steps, positive steps and positive image tokens");
  }
  if (step == 0) return 1.0f;
  if (step == steps) return 0.0f;
  const double mu = 0.5 + (static_cast<double>(image_tokens) - 256.0) * (1.15 - 0.5) / (4096.0 - 256.0);
  const double remaining = steps - step;
  return static_cast<float>(remaining / (remaining + step * std::exp(-mu)));
}

}  // namespace vc::media
