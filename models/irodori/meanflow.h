#ifndef MM_IRODORI_MEANFLOW_H
#define MM_IRODORI_MEANFLOW_H

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vc::irodori {

// The caller owns model conditions, latent masking and the context cache.
// Velocity fills one value per latent and receives the positive interval width.
template<class Velocity, class Progress>
void sample_meanflow(std::vector<float>& latents, int steps, Velocity velocity, Progress progress) {
  if (steps <= 0 || latents.empty()) {
    throw std::invalid_argument("MeanFlow requires a positive step count and nonempty latents");
  }

  std::vector<float> update(latents.size());
  const auto flow_time = [steps](int index) {
    return static_cast<float>(static_cast<double>(steps - index) / steps);
  };

  for (int step = 0; step < steps; ++step) {
    progress(step, steps);
    const float t = flow_time(step);
    const float delta = t - flow_time(step + 1);
    velocity(latents.data(), update.data(), latents.size(), t, delta);
    for (std::size_t i = 0; i < latents.size(); ++i) {
      latents[i] -= delta * update[i];
    }
  }
  progress(steps, steps);
}

}  // namespace vc::irodori

#endif
