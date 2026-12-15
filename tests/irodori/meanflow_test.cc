#include "../../models/irodori/meanflow.h"

#include <array>

int main() {
  struct Cancelled {};
  // Fixed initial noise and a deterministic stand-in for the publisher's velocity graph.
  // t = [1, .75, .5, .25], delta = .25, velocity(x, t, delta) = x + t + delta.
  constexpr std::array<float, 5> expected{1.f, .4375f, .078125f, -.12890625f, -.2216796875f};
  std::vector<float> latents{1.f};
  int seen = 0;
  auto velocity = [](const float* input, float* output, std::size_t, float t, float delta) {
    *output = *input + t + delta;
  };
  auto progress = [&](int completed, int total) {
    if (total != 4 || completed != seen++ || latents[0] != expected.at(completed)) {
      throw std::runtime_error("MeanFlow trajectory differs from the reference");
    }
  };
  vc::irodori::sample_meanflow(latents, 4, velocity, progress);
  if (seen != 5) return 1;

  std::vector<float> one_step{1.f, -1.f};
  vc::irodori::sample_meanflow(one_step, 1,
      [](const float* input, float* output, std::size_t count, float t, float delta) {
        for (std::size_t i = 0; i < count; ++i) {
          output[i] = input[i] * t + delta * static_cast<float>(i + 1);
        }
      },
      [](int, int) {});
  if (one_step != std::vector<float>{-1.f, -2.f}) return 5;

  try {
    vc::irodori::sample_meanflow(latents, 0, velocity, progress);
    return 2;
  } catch (const std::invalid_argument&) {
  }

  latents[0] = 1.f;
  seen = 0;
  try {
    vc::irodori::sample_meanflow(latents, 4, velocity, [&](int completed, int total) {
      progress(completed, total);
      if (completed == 1) throw Cancelled{};
    });
    return 3;
  } catch (const Cancelled&) {
    if (seen != 2 || latents[0] != expected[1]) return 4;
  }
  return 0;
}
