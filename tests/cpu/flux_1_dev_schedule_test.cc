#include "../../models/media/flux_1_dev_schedule.h"

#include <array>
#include <cstdio>

int main() {
  using vc::media::flux_1_dev_timestep;
  struct Golden {
    int64_t image_tokens;
    std::array<double, 3> interior;
  };
  // Black Forest Labs flux sampling.py at 802fb4713906133fcbd0d8dc5351620ca4773036.
  const Golden cases[] = {
    {256, {0.831824344, 0.622459331, 0.354661244}},
    {1024, {0.849234831, 0.652489462, 0.384944749}},
    {4096, {0.904530767, 0.759510917, 0.512844102}},
    {8192, {0.949881433, 0.863342458, 0.678027355}},
  };
  for (const auto& test : cases) {
    for (int step = 1; step < 4; ++step) {
      if (std::abs(flux_1_dev_timestep(step, 4, test.image_tokens) - test.interior[step - 1]) > 1e-7) {
        std::fprintf(stderr, "FLUX.1-dev schedule mismatch at step %d\n", step);
        return 1;
      }
    }
  }
  if (flux_1_dev_timestep(0, 1, 8192) != 1 || flux_1_dev_timestep(1, 1, 8192) != 0 ||
      flux_1_dev_timestep(1, 1, INT64_MAX) != 0) return 1;
  for (const auto& args : {std::array{0, 0, 256}, std::array{-1, 1, 256},
                          std::array{2, 1, 256}, std::array{0, 1, 0}}) {
    try {
      flux_1_dev_timestep(args[0], args[1], args[2]);
    } catch (const std::invalid_argument&) {
      continue;
    }
    std::fprintf(stderr, "FLUX.1-dev schedule accepted invalid input\n");
    return 1;
  }
}
