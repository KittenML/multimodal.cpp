// The two text and audio steps Chatterbox Turbo voice cloning does outside audio.cpp.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string_view>
#include <vector>

namespace vc::ggml_tts {

// One piece per sentence, the unit a cloned voice is streamed in: a piece ends at . ! ? or a newline that whitespace
// or the end of the text follows.
inline std::vector<std::string_view> sentences(std::string_view text) {
  std::vector<std::string_view> out;
  size_t start = 0;
  for (size_t end = text.find_first_of(".!?\n"); end != std::string_view::npos; end = text.find_first_of(".!?\n", end + 1)) {
    const auto next = end + 1;
    if (end == start || (next < text.size() && !std::isspace(static_cast<unsigned char>(text[next])))) continue;
    out.push_back(text.substr(start, next - start));
    start = text.find_first_not_of(" \t\r\n", next);
    if (start == std::string_view::npos) break;
  }
  if (start < text.size()) out.push_back(text.substr(start));
  if (out.empty()) out.push_back(text);
  return out;
}

// Integrated loudness in LUFS (ITU-R BS.1770 as pyloudnorm computes it): K-weighting, 400 ms blocks every 100 ms,
// gates at -70 LUFS and 10 LU below the loudness of what passes the first gate. -inf when nothing passes.
inline double loudness(const std::vector<float>& mono, int rate) {
  const double pi = std::acos(-1.0);
  std::vector<double> x(mono.begin(), mono.end());
  const auto biquad = [&](double b0, double b1, double b2, double a0, double a1, double a2) {
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (double& value : x) {
      const double y = (b0 * value + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
      x2 = x1, x1 = value, y2 = y1, y1 = y;
      value = y;
    }
  };
  {  // high shelf, +4 dB at 1500 Hz, Q 1/sqrt(2)
    const double a = std::pow(10.0, 4.0 / 40), w = 2 * pi * 1500 / rate, c = std::cos(w);
    const double k = 2 * std::sqrt(a) * std::sin(w) / std::sqrt(2.0);  // 2 sqrt(A) alpha
    biquad(a * ((a + 1) + (a - 1) * c + k), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - k),
           (a + 1) - (a - 1) * c + k, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - k);
  }
  {  // high pass, 38 Hz, Q 0.5
    const double w = 2 * pi * 38 / rate, c = std::cos(w), alpha = std::sin(w);
    biquad((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + alpha, -2 * c, 1 - alpha);
  }
  const double seconds = static_cast<double>(x.size()) / rate;
  const auto blocks = static_cast<long>(std::nearbyint((seconds - 0.4) / 0.1)) + 1;
  std::vector<double> power;
  for (long j = 0; j < blocks; ++j) {
    const auto begin = static_cast<size_t>(0.4 * (j * 0.25) * rate);
    const auto end = std::min(x.size(), static_cast<size_t>(0.4 * (j * 0.25 + 1) * rate));
    double sum = 0;
    for (size_t i = begin; i < end; ++i) sum += x[i] * x[i];
    power.push_back(sum / (0.4 * rate));
  }
  const auto lufs = [](double mean) { return -0.691 + 10 * std::log10(mean); };
  const auto gated = [&](double gate) {
    double sum = 0;
    size_t count = 0;
    for (double p : power)
      if (lufs(p) > gate) sum += p, ++count;
    return count ? lufs(sum / count) : -HUGE_VAL;
  };
  return gated(std::max(-70.0, gated(-70.0) - 10));
}

// tts_turbo.py norm_loudness: scale the reference to -27 LUFS; leave silence alone.
inline void normalize_loudness(std::vector<float>& mono, int rate, double target = -27) {
  const double measured = loudness(mono, rate);
  if (!std::isfinite(measured)) return;
  const auto gain = static_cast<float>(std::pow(10.0, (target - measured) / 20));
  for (float& sample : mono) sample *= gain;
}

}  // namespace vc::ggml_tts
