#include "dsp.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace vc::stem_fission {
namespace {

constexpr double kPi = std::numbers::pi;

// In-place radix-2 FFT of a power-of-two size; `inverse` omits the 1/n.
struct Fft {
  explicit Fft(size_t n) : n(n), twiddle(n / 2) {
    for (size_t k = 0; k < n / 2; ++k) {
      const double a = -2 * kPi * double(k) / double(n);
      twiddle[k] = {float(std::cos(a)), float(std::sin(a))};
    }
  }
  void run(std::complex<float>* x, bool inverse) const {
    for (size_t i = 1, j = 0; i < n; ++i) {
      size_t bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) std::swap(x[i], x[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
      const size_t half = len / 2, step = n / len;
      for (size_t i = 0; i < n; i += len) {
        for (size_t k = 0; k < half; ++k) {
          const std::complex<float> w = inverse ? std::conj(twiddle[k * step]) : twiddle[k * step];
          const std::complex<float> u = x[i + k], v = x[i + k + half];
          const std::complex<float> t(v.real() * w.real() - v.imag() * w.imag(),
                                      v.real() * w.imag() + v.imag() * w.real());
          x[i + k] = u + t;
          x[i + k + half] = u - t;
        }
      }
    }
  }
  size_t n;
  std::vector<std::complex<float>> twiddle;
};

std::vector<float> hann(int n) {
  std::vector<float> w(n);
  for (int i = 0; i < n; ++i) w[i] = float(0.5 - 0.5 * std::cos(2 * kPi * i / n));
  return w;
}

// The modified Bessel function of order 0, by its series (libc++ has no std::cyl_bessel_i).
double bessel_i0(double x) {
  double sum = 1, term = 1;
  for (int k = 1; term > 1e-16 * sum; ++k) {
    term *= (x / (2 * k)) * (x / (2 * k));
    sum += term;
  }
  return sum;
}

// Index of position `i` of a signal of `n` samples reflected at both ends without repeating them.
size_t reflect(std::ptrdiff_t i, size_t n) {
  if (n == 1) return 0;
  const std::ptrdiff_t period = 2 * std::ptrdiff_t(n - 1);
  i %= period;
  if (i < 0) i += period;
  return size_t(i < std::ptrdiff_t(n) ? i : period - i);
}

}  // namespace

std::vector<float> resample(const std::vector<float>& wave, int from, int to, const Sinc& filter) {
  if (from == to) return wave;
  const int g = std::gcd(from, to);
  const int orig = from / g, next = to / g;
  const double base = std::min(orig, next) * filter.rolloff;
  const int width = int(std::ceil(filter.width * orig / base));
  const int taps = 2 * width + orig;
  std::vector<float> kernel(size_t(next) * taps);
  for (int phase = 0; phase < next; ++phase) {
    for (int k = 0; k < taps; ++k) {
      double t = (double(-phase) / next + double(k - width) / orig) * base;
      t = std::clamp(t, -double(filter.width), double(filter.width));
      double window;
      if (filter.beta == 0) {
        const double c = std::cos(t * kPi / filter.width / 2);
        window = c * c;
      } else {
        const double r = t / filter.width;
        window = bessel_i0(filter.beta * std::sqrt(std::max(0.0, 1 - r * r))) / bessel_i0(filter.beta);
      }
      const double x = t * kPi;
      const double sinc = x == 0 ? 1.0 : std::sin(x) / x;
      kernel[size_t(phase) * taps + k] = float(sinc * window * (base / orig));
    }
  }
  const std::ptrdiff_t n = std::ptrdiff_t(wave.size());
  const size_t length = size_t((int64_t(next) * n + orig - 1) / orig);
  std::vector<float> out(length);
  constexpr size_t kBlock = 8192;
  parallel_for((length + kBlock - 1) / kBlock, [&](size_t block) {
    for (size_t i = block * kBlock; i < std::min(length, (block + 1) * kBlock); ++i) {
      const std::ptrdiff_t start = std::ptrdiff_t(i / next) * orig - width;
      const float* h = &kernel[(i % next) * taps];
      float sum = 0;
      for (int k = 0; k < taps; ++k) {
        const std::ptrdiff_t at = start + k;
        if (at >= 0 && at < n) sum += h[k] * wave[size_t(at)];
      }
      out[i] = sum;
    }
  });
  return out;
}

std::vector<std::complex<float>> stft(const float* wave, size_t samples, int n_fft, int hop, bool center) {
  const std::ptrdiff_t pad = center ? n_fft / 2 : 0;
  const size_t padded = samples + 2 * size_t(pad);
  if (samples == 0 || padded < size_t(n_fft)) throw std::invalid_argument("audio is too short for the STFT");
  const size_t frames = 1 + (padded - n_fft) / hop, bins = n_fft / 2 + 1;
  const Fft fft(n_fft);
  const std::vector<float> window = hann(n_fft);
  std::vector<std::complex<float>> out(frames * bins), x(n_fft);
  for (size_t f = 0; f < frames; ++f) {
    const std::ptrdiff_t start = std::ptrdiff_t(f) * hop - pad;
    for (int i = 0; i < n_fft; ++i) x[i] = window[i] * wave[reflect(start + i, samples)];
    fft.run(x.data(), false);
    std::copy_n(x.begin(), bins, out.begin() + f * bins);
  }
  return out;
}

std::vector<float> istft(const std::complex<float>* spectrum, size_t frames, int n_fft, int hop, size_t samples) {
  const size_t bins = n_fft / 2 + 1, total = n_fft + size_t(hop) * (frames - 1);
  const Fft fft(n_fft);
  const std::vector<float> window = hann(n_fft);
  std::vector<float> sum(total), weight(total), out(samples);
  std::vector<std::complex<float>> x(n_fft);
  for (size_t f = 0; f < frames; ++f) {
    const std::complex<float>* s = spectrum + f * bins;
    // The inverse of a real signal's half spectrum: the imaginary parts of the two real bins do not count.
    x[0] = s[0].real();
    x[n_fft / 2] = s[n_fft / 2].real();
    for (int k = 1; k < n_fft / 2; ++k) {
      x[k] = s[k];
      x[n_fft - k] = std::conj(s[k]);
    }
    fft.run(x.data(), true);
    const size_t start = f * hop;
    for (int i = 0; i < n_fft; ++i) {
      sum[start + i] += window[i] * x[i].real() / float(n_fft);
      weight[start + i] += window[i] * window[i];
    }
  }
  const size_t pad = n_fft / 2;
  for (size_t i = 0; i < samples && pad + i < total; ++i)
    out[i] = weight[pad + i] > 1e-11f ? sum[pad + i] / weight[pad + i] : 0.0f;
  return out;
}

std::vector<float> log_mel(const std::vector<float>& wave) {
  constexpr int kFft = 1024, kHop = 240, kMels = 128, kBins = kFft / 2 + 1, kRate = 24000;
  constexpr float kMean = -4.089994845986366f, kStd = 2.0242277159094813f;
  const size_t pad = (kFft - kHop) / 2;
  std::vector<float> padded(wave.size() + 2 * pad);
  for (size_t i = 0; i < padded.size(); ++i)
    padded[i] = wave[reflect(std::ptrdiff_t(i) - std::ptrdiff_t(pad), wave.size())];
  const auto spectrum = stft(padded.data(), padded.size(), kFft, kHop, false);
  const size_t frames = spectrum.size() / kBins;

  // torchaudio.functional.melscale_fbanks(513, 0, 12000, 128, 24000, "slaney", "slaney")
  const auto to_mel = [](double f) {
    constexpr double step = 200.0 / 3, knee = 1000.0;
    return f < knee ? f / step : knee / step + std::log(f / knee) / (std::log(6.4) / 27);
  };
  const auto to_hz = [](double m) {
    constexpr double step = 200.0 / 3, knee = 1000.0;
    return m < knee / step ? m * step : knee * std::exp((std::log(6.4) / 27) * (m - knee / step));
  };
  std::vector<double> points(kMels + 2);
  for (int i = 0; i < kMels + 2; ++i) points[i] = to_hz(to_mel(0) + (to_mel(kRate / 2.0) - to_mel(0)) * i / (kMels + 1));
  struct Filter {
    int first = 0;
    std::vector<float> weight;
  };
  std::vector<Filter> filters(kMels);
  for (int m = 0; m < kMels; ++m) {
    const double norm = 2.0 / (points[m + 2] - points[m]);
    for (int k = 0; k < kBins; ++k) {
      const double f = double(k) * (kRate / 2) / (kBins - 1);
      const double w = std::max(0.0, std::min((f - points[m]) / (points[m + 1] - points[m]),
                                              (points[m + 2] - f) / (points[m + 2] - points[m + 1])));
      if (w > 0) {
        if (filters[m].weight.empty()) filters[m].first = k;
        filters[m].weight.push_back(float(w * norm));
      }
    }
  }

  std::vector<float> out(frames * kMels);
  constexpr size_t kBlock = 64;
  parallel_for((frames + kBlock - 1) / kBlock, [&](size_t block) {
    float magnitude[kBins];
    for (size_t t = block * kBlock; t < std::min(frames, (block + 1) * kBlock); ++t) {
      for (int k = 0; k < kBins; ++k) magnitude[k] = std::sqrt(std::norm(spectrum[t * kBins + k]) + 1e-9f);
      for (int m = 0; m < kMels; ++m) {
        float sum = 0;
        for (size_t i = 0; i < filters[m].weight.size(); ++i)
          sum += filters[m].weight[i] * magnitude[filters[m].first + i];
        out[t * kMels + m] = (std::log(std::max(sum, 1e-5f)) - kMean) / kStd;
      }
    }
  });
  return out;
}

}  // namespace vc::stem_fission
