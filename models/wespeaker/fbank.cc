#include "fbank.h"

#include "vc/platform/thread_pool.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>

namespace mm_wespeaker {
namespace {

constexpr int kFft = 512;
constexpr int kBins = kFft / 2;  // also the size of the complex FFT the real input is packed into
// Frames computed side by side. Every loop below runs its innermost index over them, so all of it vectorises,
// including the short butterfly stages that do not vectorise within one frame.
constexpr int kLanes = 16;
using Lanes = float[kLanes];

struct Tables {
  float window[kWindow];
  int order[kBins];
  float stage_cos[kBins], stage_sin[kBins];  // the butterfly stage of length 2*h reads entries h..2h-1
  float split_cos[kBins], split_sin[kBins];
  struct Band { int first = 0; std::vector<float> weights; } bands[kMels];

  explicit Tables(bool povey) {
    const double pi = std::numbers::pi;
    for (int i = 0; i < kWindow; ++i) {
      const double turn = std::cos(2 * pi * i / (kWindow - 1));
      window[i] = static_cast<float>(povey ? std::pow(0.5 - 0.5 * turn, 0.85) : 0.54 - 0.46 * turn);
    }
    for (int i = 0, j = 0; i < kBins; ++i) {
      order[i] = j;
      int bit = kBins >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
    }
    for (int h = 1; h < kBins; h *= 2) {
      for (int k = 0; k < h; ++k) {
        stage_cos[h + k] = static_cast<float>(std::cos(pi * k / h));
        stage_sin[h + k] = static_cast<float>(-std::sin(pi * k / h));
      }
    }
    for (int k = 0; k < kBins; ++k) {
      split_cos[k] = static_cast<float>(std::cos(2 * pi * k / kFft));
      split_sin[k] = static_cast<float>(-std::sin(2 * pi * k / kFft));
    }
    const auto mel = [](double hz) { return 1127.0 * std::log(1.0 + hz / 700.0); };
    const double low = mel(20), step = (mel(kSampleRate / 2.0) - low) / (kMels + 1);
    for (int b = 0; b < kMels; ++b) {
      const double left = low + b * step, center = left + step, right = center + step;
      for (int k = 0; k < kBins; ++k) {
        const double m = mel(static_cast<double>(kSampleRate) / kFft * k);
        const double w = std::min((m - left) / (center - left), (right - m) / (right - center));
        if (w <= 0) continue;
        if (bands[b].weights.empty()) bands[b].first = k;
        bands[b].weights.resize(k - bands[b].first + 1, 0.f);
        bands[b].weights.back() = static_cast<float>(w);
      }
    }
  }
};

// Natural log of a positive normal float, as a polynomial (Cephes logf, within 2 ulp) so the compiler can
// vectorise it; std::log is one scalar library call per value.
inline float log_positive(float x) {
  const auto bits = std::bit_cast<uint32_t>(x);
  // Split x into 2^e * (1 + m) with 1 + m in [sqrt(1/2), sqrt(2)).
  const int32_t e = static_cast<int32_t>(bits - 0x3f3504f3u) >> 23;
  const float m = std::bit_cast<float>(bits - (static_cast<uint32_t>(e) << 23)) - 1.f;
  const float z = m * m, k = static_cast<float>(e);
  // Written out rather than looped: an inner loop here stops the callers' loops from vectorising.
  float y = 7.0376836292e-2f * m - 1.1514610310e-1f;
  y = y * m + 1.1676998740e-1f;
  y = y * m - 1.2420140846e-1f;
  y = y * m + 1.4249322787e-1f;
  y = y * m - 1.6668057665e-1f;
  y = y * m + 2.0000714765e-1f;
  y = y * m - 2.4999993993e-1f;
  y = y * m + 3.3333331174e-1f;
  y = y * m * z - 2.12194440e-4f * k - 0.5f * z;
  return m + y + 0.693359375f * k;
}

// Power spectra of kLanes real frames of kFft samples each. Even and odd samples are the real and imaginary parts of
// a half-size complex FFT, whose output is then split back into the two real spectra.
void power_spectra(const Lanes* x, const Tables& t, Lanes* power) {
  Lanes re[kBins], im[kBins];
  for (int i = 0; i < kBins; ++i) {
    std::copy_n(x[2 * t.order[i]], kLanes, re[i]);
    std::copy_n(x[2 * t.order[i] + 1], kLanes, im[i]);
  }
  for (int h = 1; h < kBins; h *= 2) {
    for (int i = 0; i < kBins; i += 2 * h) {
      for (int k = 0; k < h; ++k) {
        const float wr = t.stage_cos[h + k], wi = t.stage_sin[h + k];
        float *ar = re[i + k], *ai = im[i + k], *br = re[i + k + h], *bi = im[i + k + h];
        for (int l = 0; l < kLanes; ++l) {
          const float vr = br[l] * wr - bi[l] * wi, vi = br[l] * wi + bi[l] * wr;
          br[l] = ar[l] - vr;
          bi[l] = ai[l] - vi;
          ar[l] += vr;
          ai[l] += vi;
        }
      }
    }
  }
  for (int k = 0; k < kBins; ++k) {
    const int m = (kBins - k) & (kBins - 1);
    for (int l = 0; l < kLanes; ++l) {
      const float er = 0.5f * (re[k][l] + re[m][l]), ei = 0.5f * (im[k][l] - im[m][l]);          // even samples
      const float odd_r = 0.5f * (im[k][l] + im[m][l]), odd_i = 0.5f * (re[m][l] - re[k][l]);  // odd samples
      const float r = er + t.split_cos[k] * odd_r - t.split_sin[k] * odd_i;
      const float i = ei + t.split_cos[k] * odd_i + t.split_sin[k] * odd_r;
      power[k][l] = r * r + i * i;
    }
  }
}

}  // namespace

std::vector<float> fbank(const std::vector<float>& pcm, vc::platform::ThreadPool* pool, bool subtract_mean, bool povey) {
  static const Tables hamming(false), kaldi(true);
  const Tables& tables = povey ? kaldi : hamming;
  const int64_t frames = frame_count(pcm.size());
  std::vector<float> out(static_cast<size_t>(frames) * kMels);
  const auto batch = [&](int64_t index, int) {  // frames [first, first + kLanes), independent of every other batch
    const int64_t first = index * kLanes;
    const int live = static_cast<int>(std::min<int64_t>(kLanes, frames - first));
    Lanes frame[kFft], power[kBins];
    std::memset(frame + kWindow, 0, sizeof(Lanes) * (kFft - kWindow));  // samples past the window stay zero
    for (int i = 0; i < kWindow; ++i) {
      for (int l = 0; l < kLanes; ++l) {
        frame[i][l] = l < live ? pcm[static_cast<size_t>(first + l) * kShift + i] * 32768.f : 0.f;
      }
    }
    Lanes dc = {};
    for (int i = 0; i < kWindow; ++i) {
      for (int l = 0; l < kLanes; ++l) dc[l] += frame[i][l];
    }
    for (int l = 0; l < kLanes; ++l) dc[l] /= kWindow;
    for (int i = 0; i < kWindow; ++i) {
      for (int l = 0; l < kLanes; ++l) frame[i][l] -= dc[l];
    }
    for (int i = kWindow - 1; i > 0; --i) {
      for (int l = 0; l < kLanes; ++l) frame[i][l] -= 0.97f * frame[i - 1][l];
    }
    for (int l = 0; l < kLanes; ++l) frame[0][l] -= 0.97f * frame[0][l];
    for (int i = 0; i < kWindow; ++i) {
      for (int l = 0; l < kLanes; ++l) frame[i][l] *= tables.window[i];
    }
    power_spectra(frame, tables, power);
    for (int b = 0; b < kMels; ++b) {
      const auto& band = tables.bands[b];
      Lanes energy = {};
      for (size_t i = 0; i < band.weights.size(); ++i) {
        const float w = band.weights[i];
        const float* p = power[band.first + i];
        for (int l = 0; l < kLanes; ++l) energy[l] += w * p[l];
      }
      constexpr float floor = std::numeric_limits<float>::epsilon();
      for (int l = 0; l < kLanes; ++l) energy[l] = energy[l] > floor ? energy[l] : floor;  // std::max blocks vectorising
      for (int l = 0; l < kLanes; ++l) energy[l] = log_positive(energy[l]);
      for (int l = 0; l < live; ++l) out[static_cast<size_t>(first + l) * kMels + b] = energy[l];
    }
  };
  const int64_t batches = (frames + kLanes - 1) / kLanes;
  if (pool) {
    pool->parallel_for(batches, batch);
  } else {
    for (int64_t i = 0; i < batches; ++i) batch(i, 0);
  }
  for (int b = 0; subtract_mean && b < kMels; ++b) {
    double sum = 0;
    for (int64_t t = 0; t < frames; ++t) sum += out[static_cast<size_t>(t) * kMels + b];
    const float mean = static_cast<float>(sum / static_cast<double>(std::max<int64_t>(frames, 1)));
    for (int64_t t = 0; t < frames; ++t) out[static_cast<size_t>(t) * kMels + b] -= mean;
  }
  return out;
}

}  // namespace mm_wespeaker
