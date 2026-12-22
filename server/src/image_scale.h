// Scales a picture down to the largest side an engine takes.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>

namespace vc {

// Averages every row down to `to` pixels and turns the picture on its side, so a second call does the columns.
// With four channels a pixel's colour counts by its opacity: what lies under transparent pixels must not show at the edges.
inline std::string narrowed(const std::string& pixels, int w, int h, int channels, int to) {
  std::string out(size_t(to) * h * channels, '\0');
  const double step = double(w) / to;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < to; ++x) {
      const double from = x * step, end = std::min<double>(from + step, w);
      double sum[4] = {}, weight = 0;
      for (int i = int(from); i < end; ++i) {
        const auto* p = reinterpret_cast<const unsigned char*>(pixels.data()) + (size_t(y) * w + i) * channels;
        const double share = std::min<double>(i + 1, end) - std::max<double>(i, from);
        const double solid = channels == 4 ? share * p[3] : share;
        for (int c = 0; c < 3; ++c) sum[c] += solid * p[c];
        if (channels == 4) sum[3] += solid;
        weight += solid;
      }
      auto* q = out.data() + (size_t(x) * h + y) * channels;
      for (int c = 0; c < 3 && weight > 0; ++c) q[c] = char(int(sum[c] / weight + 0.5));
      if (channels == 4) q[3] = char(int(sum[3] / step + 0.5));
    }
  }
  return out;
}

inline void fit_side(std::string& pixels, int& w, int& h, int channels, int most) {
  const double k = double(std::max(w, h)) / most;
  if (k <= 1) return;
  const int to_w = std::max(1, int(std::lround(w / k))), to_h = std::max(1, int(std::lround(h / k)));
  pixels = narrowed(pixels, w, h, channels, to_w);
  pixels = narrowed(pixels, h, to_w, channels, to_h);
  w = to_w, h = to_h;
}

}  // namespace vc
