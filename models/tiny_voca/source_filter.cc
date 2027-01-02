#include "source_filter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

constexpr double pi = std::numbers::pi;

template <int Size>
class Fft {
 public:
  using Buffer = std::array<std::complex<double>, Size>;

  Fft() {
    for (int index = 1; index < Size; ++index) {
      reversal_[index] = reversal_[index / 2] / 2 + (index % 2) * (Size / 2);
    }
    for (int index = 0; index < Size / 2; ++index) {
      roots_[index] = std::polar(1.0, -2.0 * pi * index / Size);
    }
  }

  void transform(Buffer& values, bool inverse = false) const {
    for (int index = 0; index < Size; ++index) {
      if (index < reversal_[index]) std::swap(values[index], values[reversal_[index]]);
    }
    for (int width = 2; width <= Size; width *= 2) {
      const int half = width / 2;
      for (int first = 0; first < Size; first += width) {
        for (int index = 0; index < half; ++index) {
          const auto twiddle = roots_[index * (Size / width)];
          const auto odd = values[first + index + half] * (inverse ? std::conj(twiddle) : twiddle);
          const auto even = values[first + index];
          values[first + index] = even + odd;
          values[first + index + half] = even - odd;
        }
      }
    }
    if (inverse) {
      for (auto& value : values) value /= Size;
    }
  }

 private:
  std::array<int, Size> reversal_{};
  std::array<std::complex<double>, Size / 2> roots_{};
};

template <int Size>
class RealFft {
 public:
  using Signal = std::array<double, Size>;
  using Spectrum = std::array<std::complex<double>, Size / 2 + 1>;

  RealFft() {
    for (int index = 0; index < Size; ++index) {
      window[index] = 0.5 - 0.5 * std::cos(2.0 * pi * index / Size);
    }
    for (int bin = 0; bin < Size / 2; ++bin) {
      rotation_[bin] = std::polar(1.0, -2.0 * pi * bin / Size);
    }
    rotation_[Size / 2] = {-1.0, 0.0};
  }

  Spectrum forward(const Signal& input) const {
    constexpr int half = Size / 2;
    typename Fft<half>::Buffer packed;
    for (int index = 0; index < half; ++index) {
      packed[index] = {input[2 * index], input[2 * index + 1]};
    }
    fft_.transform(packed);

    // Recover the transforms of the even and odd real sample sequences.
    Spectrum result;
    for (int bin = 0; bin <= half; ++bin) {
      const auto one = packed[bin % half];
      const auto other = std::conj(packed[(half - bin) % half]);
      const auto even = (one + other) * 0.5;
      const auto odd = (one - other) * std::complex<double>(0.0, -0.5);
      result[bin] = even + rotation_[bin] * odd;
    }
    return result;
  }

  Signal inverse(const Spectrum& input) const {
    constexpr int half = Size / 2;
    typename Fft<half>::Buffer packed;
    for (int bin = 0; bin < half; ++bin) {
      const auto lower = input[bin];
      const auto upper = std::conj(input[half - bin]);
      const auto even = (lower + upper) * 0.5;
      const auto imaginary_odd = (lower - upper) * std::conj(rotation_[bin]) * std::complex<double>(0.0, 0.5);
      packed[bin] = even + imaginary_odd;
    }
    fft_.transform(packed, true);
    Signal result;
    for (int index = 0; index < half; ++index) {
      result[2 * index] = packed[index].real();
      result[2 * index + 1] = packed[index].imag();
    }
    return result;
  }

  Signal window;

 private:
  Fft<Size / 2> fft_;
  Spectrum rotation_;
};

std::vector<float> harmonic_source(std::span<const float> f0) {
  constexpr double cutoff = 0.47 * sample_rate;
  std::vector<double> knots(f0.size());
  std::ranges::transform(f0, knots.begin(), [](float hz) { return std::log(std::max(1.0, double(hz))); });
  std::vector<float> source(f0.size() * frame_hop);
  double phase = 0.0;
  for (std::size_t frame = 0; frame < f0.size(); ++frame) {
    const auto next = std::min(frame + 1, f0.size() - 1);
    for (int index = 0; index < frame_hop; ++index) {
      const double fraction = double(index) / frame_hop;
      const double hz = std::exp(std::lerp(knots[frame], knots[next], fraction));
      phase += 2.0 * pi * hz / sample_rate;
      const double theta = std::fmod(phase, 2.0 * pi);
      const double bands = std::max(1.0, cutoff / hz);
      const double whole = std::floor(bands);
      const double denominator = 2.0 * std::sin(theta / 2.0);
      const double harmonics = std::abs(denominator) < 1e-7
                                 ? whole
                                 : std::sin((whole + 0.5) * theta) / denominator - 0.5;
      const double edge = (bands - whole) * std::cos((whole + 1.0) * theta);
      source[frame * frame_hop + index] = static_cast<float>((harmonics + edge) * std::sqrt(2.0 / bands));
    }
  }
  return source;
}

constexpr double lifter(int index) {
  return index == 0 ? 2.0 : 1.0 / (1.0 + index / 4.0);
}

template <int Size, bool Harmonic>
std::vector<double> filter(std::span<const float> source, std::span<const float> heads) {
  constexpr int fft_hop = Size / 4;
  constexpr int steps = frame_hop / fft_hop;
  constexpr int causal = Harmonic ? 80 : 32;
  constexpr int anticausal = Harmonic ? 16 : 0;
  constexpr int channels = causal + anticausal + steps;
  static const RealFft<Size> fft;
  const int samples = static_cast<int>(source.size());
  std::vector<double> signal(source.size());
  static const auto overlap = [] {
    std::array<double, fft_hop * 2> normalizer{};
    for (int index = 0; index < fft_hop; ++index) {
      double partial = 0.0;
      for (int window = 2; window >= 0; --window) {
        const auto value = fft.window[index + window * fft_hop];
        partial += value * value;
      }
      const auto earliest = fft.window[index + 3 * fft_hop];
      normalizer[index] = partial;
      normalizer[fft_hop + index] = earliest * earliest;
      for (int window = 2; window >= 0; --window) {
        const auto value = fft.window[index + window * fft_hop];
        normalizer[fft_hop + index] += value * value;
      }
    }
    return normalizer;
  }();
  const int subframes = samples / fft_hop;
  int cached_frame = -1;
  typename RealFft<Size>::Spectrum cached_response;
  typename RealFft<Size>::Spectrum cached_direction;
  std::array<double, Size / 2 + 1> cached_magnitude;
  const double min_magnitude = std::exp(-14.0);
  const double max_magnitude = std::exp(6.0);
  for (int step = 0; step < subframes + 2; ++step) {
    const int selected = std::min(step, subframes - 1);
    const int frame = selected / steps;
    const int next = std::min((selected + 1) / steps, (subframes - 1) / steps);
    const auto* current = heads.data() + frame * channels;
    const auto* following = heads.data() + next * channels;

    const double gain = current[causal + anticausal + selected % steps];
    if (Harmonic || cached_frame != frame) {
      typename RealFft<Size>::Signal cepstrum{};
      for (int index = 0; index < causal; ++index) {
        const double value = Harmonic ? 0.5 * (current[index] + following[index]) : current[index];
        cepstrum[index] = value * lifter(index);
      }
      if constexpr (Harmonic) {
        for (int index = 0; index < anticausal; ++index) {
          const int coeff = causal + index;
          const double value = 0.5 * (current[coeff] + following[coeff]);
          cepstrum[Size - 1 - index] = value * lifter(index + 1);
        }
        cepstrum[0] += gain;
      }
      cached_response = fft.forward(cepstrum);
      if constexpr (!Harmonic) {
        // The subframe gain changes the zero-quefrency coefficient only. Its
        // Fourier contribution is a constant real offset, leaving phase fixed.
        for (int index = 0; index <= Size / 2; ++index) {
          const auto response = cached_response[index];
          cached_direction[index] = std::polar(1.0, response.imag());
          cached_magnitude[index] = std::abs(response.real()) <= 300.0 ? std::exp(response.real()) : 0.0;
        }
        cached_frame = frame;
      }
    }

    typename RealFft<Size>::Signal segment{};
    const int first = step * fft_hop - Size / 2;
    const int begin = std::max(0, -first);
    const int end = std::min(Size, samples - first);
    for (int index = begin; index < end; ++index) {
      segment[index] = double(source[first + index]) * fft.window[index];
    }
    auto spectrum = fft.forward(segment);
    const double step_magnitude = !Harmonic && std::abs(gain) <= 300.0 ? std::exp(gain) : 0.0;
    for (int index = 0; index <= Size / 2; ++index) {
      const auto entry = cached_response[index];
      if constexpr (Harmonic) {
        spectrum[index] *= std::polar(std::exp(std::clamp(entry.real(), -14.0, 6.0)), entry.imag());
      } else {
        const double magnitude = entry.real() + gain;
        double scale;
        if (magnitude < -14.0) scale = min_magnitude;
        else if (magnitude > 6.0) scale = max_magnitude;
        else if (step_magnitude && cached_magnitude[index]) scale = step_magnitude * cached_magnitude[index];
        else scale = std::exp(magnitude);
        spectrum[index] *= scale * cached_direction[index];
      }
    }
    const auto filtered = fft.inverse(spectrum);
    for (int index = begin; index < end; ++index) {
      const double window = fft.window[index];
      signal[first + index] += window * filtered[index];
    }
  }
  for (int index = 0; index < samples; ++index) {
    const auto offset = index < fft_hop ? index : fft_hop + index % fft_hop;
    signal[index] /= overlap[offset];
  }
  return signal;
}

}  // namespace

std::vector<float> synthesize_pcm(std::span<const float> f0,
                                  std::span<const float> harmonic_head,
                                  std::span<const float> noise_head,
                                  std::span<const float> white_noise) {
  if (f0.empty() || f0.size() > max_frames || harmonic_head.size() != f0.size() * harmonic_channels ||
      noise_head.size() != f0.size() * noise_channels || white_noise.size() != f0.size() * frame_hop) {
    throw std::invalid_argument("Invalid tiny-voca source-filter dimensions");
  }
  for (const auto values : {f0, harmonic_head, noise_head, white_noise}) {
    if (!std::ranges::all_of(values, [](float value) { return std::isfinite(value); })) {
      throw std::invalid_argument("Nonfinite tiny-voca source-filter input");
    }
  }
  const auto pulses = harmonic_source(f0);
  const auto voiced = filter<512, true>(pulses, harmonic_head);
  const auto noise = filter<256, false>(white_noise, noise_head);
  std::vector<float> pcm(white_noise.size());
  for (std::size_t index = 0; index < pcm.size(); ++index) {
    pcm[index] = static_cast<float>(voiced[index] + noise[index]);
  }
  return pcm;
}

}  // namespace mm_tiny_voca
