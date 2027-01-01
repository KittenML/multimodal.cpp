// Chatterbox's mixed-radix DFT against the plain sum at the sizes it uses, and its resampler on a tone.
#include <cstdio>
#include <random>

#include "../models/chatterbox/dsp.h"

int main() {
  const double pi = std::numbers::pi;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (const int n : {16, 400, 1920}) {
    std::vector<float> re(n), im(n, 0.0f), x;
    for (float& v : re) v = value(rng);
    x = re;
    mm_chatterbox::dft(re, im, false);
    double error = 0;
    for (int k = 0; k < n; ++k) {
      double a = 0, b = 0;
      for (int t = 0; t < n; ++t) {
        const double angle = -2 * pi * static_cast<double>(static_cast<long long>(k) * t % n) / n;
        a += x[t] * std::cos(angle), b += x[t] * std::sin(angle);
      }
      error = std::max({error, std::fabs(a - re[k]), std::fabs(b - im[k])});
    }
    std::printf("dft %d max error %g\n", n, error);
    if (!(error < 1e-3)) return 1;
  }
  std::vector<float> tone(48000);
  for (size_t i = 0; i < tone.size(); ++i) tone[i] = static_cast<float>(std::sin(2 * pi * 440 * i / 48000));
  const auto out = mm_chatterbox::resample(tone, 48000, 16000);
  double error = 0;
  for (size_t i = 100; i + 100 < out.size(); ++i) error = std::max(error, std::fabs(out[i] - std::sin(2 * pi * 440 * i / 16000)));
  std::printf("resample %zu samples, max error %g\n", out.size(), error);
  return out.size() == 16000 && error < 1e-2 ? 0 : 1;
}
