// Ideogram 4.6's noise schedule and edit snapback against values from the publisher's scheduler.py and snapback.py.
#include "ideogram4.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

int main() {
  bool ok = true;
  const auto check = [&](bool passed, const char* what) {
    std::printf("%s %s\n", passed ? "PASS" : "FAIL", what);
    ok &= passed;
  };

  // get_schedule_for_resolution((1024, 1024), known_mean=1.25, std=2.25, alpha=0.25) over linspace(0, 1, 13).
  const float times[] = {0.999447227f, 0.819825113f, 0.641096115f, 0.480267346f, 0.348091871f, 0.245434895f, 0.168461055f,
                         0.112043321f, 0.0713781491f, 0.042526301f, 0.0224606879f, 0.00893936958f, 0.00012339458f};
  bool close = true;
  for (int i = 0; i <= 12; ++i)
    close &= std::abs(vc::media::ideogram4_time(i / 12.0, 1.25 + 0.25 * std::log(4.0), 2.25) - times[i]) < 1e-6f;
  check(close, "schedule");

  const auto wide = vc::media::ideogram4_edit_size({8192, 2048}), small = vc::media::ideogram4_edit_size({1023, 769});
  check(wide.width == 4096 && wide.height == 1024 && small.width == 1023 && small.height == 769, "edit size");

  // A gradient, and the same gradient shaded by 4 with a red rectangle: the edit.
  constexpr int width = 192, height = 128;
  std::vector<uint8_t> reference(width * height * 3), output(reference.size());
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      const int values[] = {x, y, (x + y) / 2}, red[] = {200, 30, 30};
      const bool edited = y >= 40 && y < 80 && x >= 60 && x < 120;
      for (int c = 0; c < 3; ++c) {
        reference[(y * width + x) * 3 + c] = uint8_t(values[c]);
        output[(y * width + x) * 3 + c] = uint8_t(edited ? red[c] : std::min(255, values[c] + 4));
      }
    }
  const auto result = vc::media::ideogram4_snapback(output, reference, width, height);
  const std::pair<std::pair<int, int>, std::vector<int>> pixels[] = {
      {{0, 0}, {0, 0, 0}},          {{90, 60}, {195, 23, 26}},    {{60, 40}, {195, 23, 26}}, {{45, 60}, {45, 60, 52}},
      {{150, 100}, {150, 100, 125}}, {{130, 60}, {130, 60, 94}}, {{30, 20}, {30, 20, 25}}};
  close = true;
  for (const auto& [at, expected] : pixels)
    for (int c = 0; c < 3; ++c)
      close &= std::abs(int(result[(at.second * width + at.first) * 3 + c]) - expected[c]) <= 1;
  check(close, "snapback pixels");
  const long sum = std::accumulate(result.begin(), result.end(), 0L);
  std::printf("sum %ld\n", sum);
  // OpenCV's Lab conversions are splines, so single values differ by 1; a wrong shade match moves the sum by about 4%.
  check(std::labs(sum - 5888264L) < 11776, "snapback picture within 0.2% of the publisher's");
  return ok ? 0 : 1;
}
