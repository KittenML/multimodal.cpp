// ZONOS3's batched inverse real FFT against the plain sum, at both of the codec's sizes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "../models/zonos3/irfft.h"

int main() {
  using mm_zonos3::InverseRfft;
  constexpr int L = InverseRfft::kLanes;
  const double pi = std::acos(-1.0);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (const int n : {736, 2208}) {
    const int bins = n / 2 + 1;
    std::vector<float> re(static_cast<size_t>(bins * L)), im(re.size()), work;
    for (size_t i = 0; i < re.size(); ++i) re[i] = value(rng), im[i] = value(rng);
    InverseRfft fft;
    fft.init(n);
    const auto z = fft.run(re.data(), im.data(), work);
    double error = 0;
    for (const int b : {0, 7, L - 1})
      for (int t = 0; t < n; ++t) {
        double sum = re[static_cast<size_t>(b * bins)] + (t % 2 ? -1.0 : 1.0) * re[static_cast<size_t>(b * bins + n / 2)];
        for (int k = 1; k < n / 2; ++k) {
          const size_t at = static_cast<size_t>(b * bins + k);
          const double a = 2 * pi * static_cast<double>(static_cast<long long>(k) * t % n) / n;
          sum += 2 * (re[at] * std::cos(a) - im[at] * std::sin(a));
        }
        // Not (t % 2 ? z.odd : z.even)[...]: GCC 13's UBSan computes that index in one branch only and reads garbage.
        const float* half = t % 2 ? z.odd : z.even;
        const float got = half[(t / 2) * L + b];
        error = std::max(error, std::fabs(sum / n - got));
      }
    std::printf("n=%d max error %g\n", n, error);
    if (!(error < 1e-6)) return 1;  // the signal's RMS is about 0.02
  }
}
