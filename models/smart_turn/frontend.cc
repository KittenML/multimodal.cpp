#include "frontend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>

namespace mm::smart_turn {
namespace {

constexpr int kFFT = 400;
constexpr int kHop = 160;
constexpr int kBins = 1 + kFFT / 2;
constexpr int kRadix = 20;
static_assert(kRadix * kRadix == kFFT);

using Complex = std::complex<double>;

double slaney_hertz(double mel) {
  return mel < 15.0 ? mel * (200.0 / 3.0) : 1000.0 * std::exp((mel - 15.0) * (std::log(6.4) / 27.0));
}

struct FrontendPlan {
  struct Filter {
    std::array<double, kBins> weights{};
    int first = kBins;
    int end = 0;
  };

  std::array<double, kFFT> window;
  std::array<std::array<Complex, kRadix>, kRadix> first_roots;
  std::array<std::array<Complex, kRadix>, kBins> second_roots;
  std::array<Filter, kMels> filters{};

  FrontendPlan() {
    std::array<Complex, kFFT> unit_roots;
    for (int i = 0; i < kFFT; ++i) {
      const double angle = 2.0 * std::numbers::pi * i / kFFT;
      window[i] = 0.5 * (1.0 - std::cos(angle));
      unit_roots[i] = {std::cos(angle), -std::sin(angle)};
    }
    for (int k = 0; k < kRadix; ++k) {
      for (int j = 0; j < kRadix; ++j) first_roots[k][j] = unit_roots[(kRadix * k * j) % kFFT];
    }
    for (int k = 0; k < kBins; ++k) {
      for (int j = 0; j < kRadix; ++j) second_roots[k][j] = unit_roots[(k * j) % kFFT];
    }
    const double mel_max = 15.0 + std::log(8.0) * (27.0 / std::log(6.4));
    std::array<double, kMels + 2> edges;
    for (int i = 0; i < kMels + 2; ++i) edges[i] = slaney_hertz(i * mel_max / (kMels + 1));
    for (int mel = 0; mel < kMels; ++mel) {
      const double left = edges[mel], center = edges[mel + 1], right = edges[mel + 2];
      const double area = 2.0 / (right - left);
      auto& filter = filters[mel];
      for (int bin = 0; bin < kBins; ++bin) {
        const double hz = static_cast<double>(bin * kSampleRate) / kFFT;
        const double weight = area * std::max(0.0, std::min((hz - left) / (center - left),
                                                           (right - hz) / (right - center)));
        filter.weights[bin] = weight;
        if (weight > 0.0) {
          filter.first = std::min(filter.first, bin);
          filter.end = bin + 1;
        }
      }
    }
  }

  // A 400-point DFT split into two 20-point passes. Only the nonnegative bins
  // of the real input are needed by the mel projection.
  std::array<double, kBins> power(const std::array<double, kFFT>& frame) const {
    std::array<std::array<Complex, kRadix>, kRadix> partial{};
    for (int k = 0; k < kRadix; ++k) {
      for (int j = 0; j < kRadix; ++j) {
        const auto root = first_roots[k][j];
        const auto* samples = frame.data() + kRadix * j;
        for (int offset = 0; offset < kRadix; ++offset) {
          partial[k][offset] += samples[offset] * root;
        }
      }
    }
    std::array<double, kBins> result;
    for (int k = 0; k < kBins; ++k) {
      Complex spectrum{};
      for (int j = 0; j < kRadix; ++j) {
        spectrum += partial[k % kRadix][j] * second_roots[k][j];
      }
      result[k] = std::norm(spectrum);
    }
    return result;
  }
};

} // namespace

std::vector<float> log_mel(std::span<const float> audio) {
  static const FrontendPlan plan;
  audio = audio.last(std::min(audio.size(), static_cast<size_t>(kSamples)));
  const int leading_padding = kSamples - static_cast<int>(audio.size());
  // A window entirely inside the left padding has the same normalized samples as frame zero.
  // Its leftmost reflected sample is at kFFT / 2. The final sample moves by kHop each frame.
  const int padded_frames = leading_padding > kFFT / 2
      ? std::min(kFrames, 1 + (leading_padding - kFFT / 2) / kHop) : 0;
  std::vector<float> samples(kSamples, 0.0f);
  std::copy(audio.begin(), audio.end(), samples.end() - audio.size());

  double sum = 0.0;
  for (const float value : samples) sum += value;
  const auto mean = static_cast<float>(sum / kSamples);
  double variance = 0.0;
  for (const float value : samples) {
    const float delta = value - mean;
    variance += delta * delta;
  }
  const float scale = std::sqrt(static_cast<float>(variance / kSamples) + 1e-7f);
  for (float& value : samples) value = (value - mean) / scale;

  std::vector<float> mel(kFrames * kMels);
  float peak = -10.0f;
  for (int time = 0; time < kFrames;) {
    std::array<double, kFFT> frame;
    for (int i = 0; i < kFFT; ++i) {
      int source = time * kHop - kFFT / 2 + i;
      if (source < 0) source = -source;
      if (source >= kSamples) source = 2 * kSamples - 2 - source;
      frame[i] = samples[source] * plan.window[i];
    }

    const auto bins = plan.power(frame);
    for (int channel = 0; channel < kMels; ++channel) {
      double energy = 0.0;
      const auto& filter = plan.filters[channel];
      for (int bin = filter.first; bin < filter.end; ++bin) energy += bins[bin] * filter.weights[bin];
      const auto value = static_cast<float>(std::log10(std::max(1e-10, energy)));
      mel[time * kMels + channel] = value;
      peak = std::max(peak, value);
    }
    const int next = time == 0 ? std::max(1, padded_frames) : time + 1;
    for (int copied_time = time + 1; copied_time < next; ++copied_time) {
      std::copy_n(mel.begin(), kMels, mel.begin() + copied_time * kMels);
    }
    time = next;
  }
  for (float& value : mel) value = (std::max(value, peak - 8.0f) + 4.0f) * 0.25f;
  return mel;
}

} // namespace mm::smart_turn
