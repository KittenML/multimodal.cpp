// The two signal routines the front ends and the vocoder need.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm_chatterbox {
namespace detail {

// Mixed-radix decimation in time: the smallest factor at each level, a direct sum to combine.
inline void transform(const std::complex<float>* in, size_t stride, std::complex<float>* out, int n,
                      const std::complex<float>* tw, int total) {
  using cf = std::complex<float>;
  if (n == 1) {
    out[0] = in[0];
    return;
  }
  int p = 2;
  while (n % p) ++p;
  const int m = n / p;
  for (int r = 0; r < p; ++r) transform(in + r * stride, stride * p, out + r * m, m, tw, total);
  cf stack_parts[8];
  std::vector<cf> heap_parts(p > 8 ? p : 0);
  cf* part = p > 8 ? heap_parts.data() : stack_parts;
  const int step = total / n;
  for (int k = 0; k < m; ++k) {
    for (int r = 0; r < p; ++r) part[r] = out[r * m + k];
    for (int q = 0; q < p; ++q) {
      const int64_t bin = k + static_cast<int64_t>(q) * m;
      cf sum = part[0];
      for (int r = 1; r < p; ++r) {
        const cf w = tw[(r * bin % n) * step];
        sum += cf(part[r].real() * w.real() - part[r].imag() * w.imag(),
                  part[r].real() * w.imag() + part[r].imag() * w.real());
      }
      out[q * m + k] = sum;
    }
  }
}

}  // namespace detail

// In-place DFT of any length, unnormalised in both directions (fast for factors 2, 3 and 5).
inline void dft(std::vector<float>& re, std::vector<float>& im, bool inverse) {
  using cf = std::complex<float>;
  const int n = static_cast<int>(re.size());
  static thread_local std::map<std::pair<int, bool>, std::vector<cf>> tables;
  auto& tw = tables[{n, inverse}];
  if (tw.empty())
    for (int i = 0; i < n; ++i) {
      const double angle = 2 * std::numbers::pi * i / n;
      tw.emplace_back(static_cast<float>(std::cos(angle)),
                      static_cast<float>((inverse ? 1 : -1) * std::sin(angle)));
    }
  std::vector<cf> in(n), out(n);
  for (int i = 0; i < n; ++i) in[i] = {re[i], im[i]};
  detail::transform(in.data(), 1, out.data(), n, tw.data(), n);
  for (int i = 0; i < n; ++i) re[i] = out[i].real(), im[i] = out[i].imag();
}

// torchaudio.transforms.Resample (sinc_interp_hann, lowpass width 6, rolloff 0.99).
inline std::vector<float> resample(const std::vector<float>& in, int from, int to) {
  if (from == to) return in;
  if (from <= 0 || to <= 0) throw std::invalid_argument("bad sample rate");
  const int g = std::gcd(from, to);
  const int orig = from / g, next = to / g;
  const double base = std::min(orig, next) * 0.99;
  const int width = static_cast<int>(std::ceil(6 * orig / base));
  const int64_t taps = 2 * width + orig;
  if (taps * next > 4'000'000) throw std::invalid_argument("unsupported sample rate " + std::to_string(from));
  std::vector<float> kernel(static_cast<size_t>(taps * next));
  for (int phase = 0; phase < next; ++phase)
    for (int64_t k = 0; k < taps; ++k) {
      double t = (static_cast<double>(k - width) / orig - static_cast<double>(phase) / next) * base;
      t = std::clamp(t, -6.0, 6.0);
      const double window = std::pow(std::cos(t * std::numbers::pi / 6 / 2), 2);
      t *= std::numbers::pi;
      kernel[phase * taps + k] = static_cast<float>((t == 0 ? 1.0 : std::sin(t) / t) * window * base / orig);
    }
  const int64_t n = static_cast<int64_t>(in.size());
  std::vector<float> out(static_cast<size_t>((n * next + orig - 1) / orig));
  for (int64_t i = 0; i < static_cast<int64_t>(out.size()); ++i) {
    const int64_t start = i / next * orig - width;
    const float* weights = kernel.data() + (i % next) * taps;
    float sum = 0;
    for (int64_t k = std::max<int64_t>(0, -start); k < std::min(taps, n - start); ++k)
      sum += weights[k] * in[start + k];
    out[i] = sum;
  }
  return out;
}

}  // namespace mm_chatterbox
