#include "vocos_istft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

namespace mm_pokka {
namespace {

using Complex = std::complex<float>;
constexpr std::size_t kSize = VocosIstft::kFftSize;

struct InverseTransform {
  std::array<Complex, kSize> roots;
  std::array<float, kSize> window;

  InverseTransform() {
    for (std::size_t i = 0; i < kSize; ++i) {
      const float angle = 2.0f * std::numbers::pi_v<float> * static_cast<float>(i) / kSize;
      roots[i] = {std::cos(angle), std::sin(angle)};
      // Four overlapping periodic Hann windows sum to 1.5 in squared amplitude.
      window[i] = (0.5f - 0.5f * roots[i].real()) / (1.5f * kSize);
    }
  }

  void inverse(const Complex* input, std::size_t stride, std::size_t size, Complex* output) const {
    if (size == 1) {
      *output = *input;
      return;
    }

    // 960 = 2^6 * 3 * 5. Transform the interleaved subsequences, then combine at each frequency.
    const std::size_t radix = size % 2 == 0 ? 2 : (size % 3 == 0 ? 3 : 5);
    const std::size_t part = size / radix;
    for (std::size_t j = 0; j < radix; ++j) {
      inverse(input + j * stride, stride * radix, part, output + j * part);
    }

    const std::size_t root_stride = kSize / size;
    if (radix == 2) {
      for (std::size_t k = 0; k < part; ++k) {
        const Complex even = output[k];
        const Complex odd = output[part + k] * roots[k * root_stride];
        output[k] = even + odd;
        output[part + k] = even - odd;
      }
      return;
    }
    for (std::size_t k = 0; k < part; ++k) {
      std::array<Complex, 5> values;
      for (std::size_t j = 0; j < radix; ++j) {
        values[j] = output[j * part + k];
      }
      for (std::size_t h = 0; h < radix; ++h) {
        const std::size_t w = (k + h * part) * root_stride;
        Complex value = values[0];
        for (std::size_t j = 1; j < radix; ++j) {
          value += values[j] * roots[(j * w) % kSize];
        }
        output[h * part + k] = value;
      }
    }
  }
};

}  // namespace

void VocosIstft::append(std::span<const float> rows, std::vector<float>& output) {
  if (finished_ || rows.size() % kRowSize != 0) {
    throw std::invalid_argument("Pokka Vocos received incomplete spectral rows or a finished stream");
  }

  static const InverseTransform transform;
  std::array<Complex, kFftSize> frequency;
  std::array<Complex, kFftSize> time;
  for (std::size_t row = 0; row < rows.size(); row += kRowSize) {
    for (std::size_t i = 0; i < kBins; ++i) {
      const float amplitude = std::exp(std::clamp(rows[row + i], -12.0f, 6.0f));
      const float phase = rows[row + kBins + i];
      frequency[i] = {amplitude * std::cos(phase), amplitude * std::sin(phase)};
    }
    frequency.front().imag(0.0f);
    frequency[kBins - 1].imag(0.0f);
    for (std::size_t i = 1; i + 1 < kBins; ++i) {
      frequency[kFftSize - i] = std::conj(frequency[i]);
    }

    transform.inverse(frequency.data(), 1, kFftSize, time.data());
    for (std::size_t i = 0; i < kFftSize; ++i) {
      overlap_[(head_ + i) % kFftSize] += transform.window[i] * time[i].real();
    }
    emit_hop(output);
  }
}

void VocosIstft::emit_hop(std::vector<float>& output) {
  const auto first = overlap_.begin() + head_;
  if (skip_ > 0) {
    --skip_;
  } else {
    output.insert(output.end(), first, first + kHopSize);
  }
  std::fill_n(first, kHopSize, 0.0f);
  head_ = (head_ + kHopSize) % kFftSize;
}

void VocosIstft::finish(std::vector<float>& output) {
  if (finished_) return;
  for (std::size_t i = 0; i < kLookaheadHops; ++i) {
    emit_hop(output);
  }
  finished_ = true;
}

void VocosIstft::reset() {
  overlap_.fill(0.0f);
  head_ = 0;
  skip_ = kLookaheadHops;
  finished_ = false;
}

}  // namespace mm_pokka
