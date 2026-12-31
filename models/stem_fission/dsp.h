// The signal processing around the network, as PyTorch and torchaudio do it: the 44.1 to 24 kHz resampler, the STFT
// and its inverse, the log-mel front of the encoder and the interpolation of its features to the separator's frames.
#pragma once

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstddef>
#include <thread>
#include <vector>

#include "vc/platform/usable_cpus.h"

namespace vc::stem_fission {

// f(i) for every i below `count`, on up to 16 threads. `f` must not throw.
template <class F>
void parallel_for(size_t count, F f) {
  std::atomic<size_t> next{0};
  const auto work = [&] {
    for (size_t i = next++; i < count; i = next++) f(i);
  };
  static const unsigned usable = std::clamp(vc::platform::usable_cpus(), 1u, 16u);
  std::vector<std::thread> threads(std::min<size_t>(count, usable));
  for (auto& t : threads) t = std::thread(work);
  for (auto& t : threads) t.join();
}

// The windowed sinc of torchaudio.functional.resample: a Hann window when `beta` is 0, else a Kaiser window.
struct Sinc {
  int width;
  double rolloff, beta;
};
constexpr Sinc kEncoderSinc{6, 0.99, 0};    // torchaudio's defaults
constexpr Sinc kSongSinc{64, 0.95, 14.77};  // the publisher's song resampler (pipeline.py)

std::vector<float> resample(const std::vector<float>& wave, int from, int to, const Sinc& sinc);

// torch.stft with a periodic Hann window: `center` pads n_fft/2 by reflection. Returns [frames][n_fft/2+1].
std::vector<std::complex<float>> stft(const float* wave, size_t samples, int n_fft, int hop, bool center);

// torch.istft of a centred stft with the same window, cut or zero filled to `samples`.
std::vector<float> istft(const std::complex<float>* spectrum, size_t frames, int n_fft, int hop, size_t samples);

// The encoder's log-mel spectrogram of mono 24 kHz audio: [frames][128].
std::vector<float> log_mel(const std::vector<float>& wave);

}  // namespace vc::stem_fission
