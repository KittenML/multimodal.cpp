#include "fbank.h"

#include <pthread.h>
#include <sched.h>

#include <cmath>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace vc {
namespace {

template <class T>
T rd(std::ifstream &f) {
  T v;
  f.read(reinterpret_cast<char *>(&v), sizeof(T));
  if (!f) throw std::runtime_error("fbank pack truncated");
  return v;
}

}  // namespace

// vc_pack/fbank.bin, written by tools/prepare_pack.py (little endian):
//   char[8] "VCFBANK1"; int32 n_fft, hop, win_length, n_mels, pad_to, normalize;
//   float32 preemph, log_guard, pad_value, std_eps;
//   float32 window[n_fft] (already zero-padded/centred as torch.stft uses it);
//   float32 fb[n_mels * (n_fft/2+1)].
NemoFbank::NemoFbank(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  f.read(magic, 8);
  if (!f || std::memcmp(magic, "VCFBANK1", 8) != 0) throw std::runtime_error("bad fbank pack");
  n_fft_ = rd<int32_t>(f);
  hop_ = rd<int32_t>(f);
  win_ = rd<int32_t>(f);
  n_mels_ = rd<int32_t>(f);
  pad_to_ = rd<int32_t>(f);
  normalize_ = rd<int32_t>(f);
  preemph_ = rd<float>(f);
  log_guard_ = rd<float>(f);
  pad_value_ = rd<float>(f);
  std_eps_ = rd<float>(f);
  const int nb = n_fft_ / 2 + 1;
  window_.resize(n_fft_);
  f.read(reinterpret_cast<char *>(window_.data()), sizeof(float) * n_fft_);
  fb_.resize((size_t)n_mels_ * nb);
  f.read(reinterpret_cast<char *>(fb_.data()), sizeof(float) * fb_.size());
  if (!f) throw std::runtime_error("fbank pack truncated");
  if (n_fft_ & (n_fft_ - 1)) throw std::runtime_error("n_fft must be a power of two");
  fb_lo_.assign(n_mels_, 0);
  fb_hi_.assign(n_mels_, 0);
  for (int m = 0; m < n_mels_; ++m) {
    int lo = nb, hi = 0;
    for (int k = 0; k < nb; ++k)
      if (fb_[(size_t)m * nb + k] != 0.f) { lo = std::min(lo, k); hi = k + 1; }
    if (lo >= hi) { lo = 0; hi = 0; }
    fb_lo_[m] = lo;
    fb_hi_[m] = hi;
  }
  const int N = n_fft_;
  cos_.resize(N / 2);
  sin_.resize(N / 2);
  for (int k = 0; k < N / 2; ++k) {
    const double a = -2.0 * M_PI * k / N;
    cos_[k] = std::cos(a);
    sin_[k] = std::sin(a);
  }
  bitrev_.resize(N);
  int bits = 0;
  while ((1 << bits) < N) ++bits;
  for (int i = 0; i < N; ++i) {
    int r = 0;
    for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
    bitrev_[i] = r;
  }
}

// In-place iterative radix-2 complex DFT, X[k] = sum x[n] exp(-2 pi i k n / N), in double.
void NemoFbank::fft(std::vector<double> &re, std::vector<double> &im) const {
  const int N = n_fft_;
  for (int i = 0; i < N; ++i) {
    const int j = bitrev_[i];
    if (j > i) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
  }
  for (int len = 2; len <= N; len <<= 1) {
    const int half = len >> 1, step = N / len;
    for (int s = 0; s < N; s += len) {
      for (int k = 0; k < half; ++k) {
        const double wr = cos_[k * step], wi = sin_[k * step];
        const int a = s + k, b = a + half;
        const double tr = re[b] * wr - im[b] * wi;
        const double ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
}

std::vector<float> NemoFbank::compute(const int16_t *pcm, size_t n, int64_t *n_valid) const {
  // waveform = int16 / 32768 (vendor worker)
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = (float)pcm[i] / 32768.f;
  return compute(x.data(), n, n_valid);
}

std::vector<float> NemoFbank::compute(const float *x, size_t n, int64_t *n_valid) const {
  return compute(x, n, n_valid, nullptr, 0);
}

// helpers: logical CPUs for extra threads (frames are independent, so splitting them is bit-identical; the
// per-feature normalisation over time stays serial). n_helpers = 0: all on the calling thread.
std::vector<float> NemoFbank::compute(const float *x, size_t n, int64_t *n_valid, const int *helper_cpus,
                                      int n_helpers) const {
  if (n < (size_t)(n_fft_ / 2 + 1)) throw std::runtime_error("audio shorter than the reflect pad");
  const int N = n_fft_, nb = N / 2 + 1, pad = N / 2;
  // Pre-emphasis in float32 like torch: x = cat(x[0], x[1:] - preemph * x[:-1]).
  std::vector<float> y(n);
  y[0] = x[0];
  for (size_t i = 1; i < n; ++i) y[i] = x[i] - preemph_ * x[i - 1];
  // Vendor: torch.pad(x, [256, 256], "reflect") then torch.stft(center=False) (torchaudio style).
  const int64_t frames = 1 + (int64_t)n / hop_;
  const int64_t seq_len = (int64_t)n / hop_ + 1;  // get_seq_len: (n + 2*pad - n_fft) // hop + 1
  auto sample = [&](int64_t i) -> double {
    int64_t j = i - pad;  // reflect without repeating the edge sample
    if (j < 0) j = -j;
    if (j >= (int64_t)n) j = 2 * ((int64_t)n - 1) - j;
    return (double)y[j];
  };
  // Power spectrum, float like torch: |X| = sqrt(re^2 + im^2) on float re/im, then pow(2).
  std::vector<float> power((size_t)frames * nb);
  int64_t F = frames;
  if (pad_to_ > 0 && F % pad_to_) F += pad_to_ - F % pad_to_;
  std::vector<float> out((size_t)n_mels_ * F, pad_value_);
  std::vector<float> mel((size_t)n_mels_ * frames);
  // Frames [fa, fb) (fa even): FFT two real frames per complex transform, power, mel projection, log.
  auto frames_range = [&](int64_t fa, int64_t fb) {
  std::vector<double> re(N), im(N);
  for (int64_t f0 = fa; f0 < fb; f0 += 2) {
    const bool two = f0 + 1 < frames;
    for (int i = 0; i < N; ++i) {
      re[i] = sample(f0 * hop_ + i) * (double)window_[i];
      im[i] = two ? sample((f0 + 1) * hop_ + i) * (double)window_[i] : 0.0;
    }
    fft(re, im);
    // Separate the two real transforms packed as z = a + i b.
    for (int k = 0; k < nb; ++k) {
      const int nk = (N - k) & (N - 1);
      const double ar = 0.5 * (re[k] + re[nk]), ai = 0.5 * (im[k] - im[nk]);
      const double br = 0.5 * (im[k] + im[nk]), bi = -0.5 * (re[k] - re[nk]);
      {
        const float fr = (float)ar, fi = (float)ai;
        const float mag = std::sqrt(fr * fr + fi * fi);
        power[(size_t)f0 * nb + k] = mag * mag;
      }
      if (two) {
        const float fr = (float)br, fi = (float)bi;
        const float mag = std::sqrt(fr * fr + fi * fi);
        power[(size_t)(f0 + 1) * nb + k] = mag * mag;
      }
    }
  }
  // Mel projection (sparse rows of fb), log(x + guard).
  for (int64_t t = fa; t < std::min(fb, frames); ++t) {
    const float *p = &power[(size_t)t * nb];
    for (int m = 0; m < n_mels_; ++m) {
      const float *w = &fb_[(size_t)m * nb];
      double s = 0.0;
      for (int k = fb_lo_[m]; k < fb_hi_[m]; ++k) s += (double)w[k] * (double)p[k];
      mel[(size_t)m * frames + t] = std::log((float)s + log_guard_);
    }
  }
  };
  const int parts = std::max(1, std::min<int>(n_helpers + 1, (int)(frames / 64)));  // >= 64 frames per part
  if (parts == 1) {
    frames_range(0, frames);
  } else {
    const int64_t per = ((frames + parts - 1) / parts + 1) & ~int64_t(1);  // even part starts (frame pairs)
    std::vector<std::thread> pool;
    for (int p = 1; p < parts; ++p) {
      const int64_t fa = p * per, fb = std::min<int64_t>(frames, (p + 1) * per);
      if (fa >= fb) break;
      const int cpu = helper_cpus ? helper_cpus[(p - 1) % n_helpers] : -1;
      pool.emplace_back([&, fa, fb, cpu] {
        if (cpu >= 0) {
          cpu_set_t set;
          CPU_ZERO(&set);
          CPU_SET(cpu, &set);
#if defined(__ANDROID__)
          sched_setaffinity(0, sizeof(set), &set);  // bionic: no pthread_setaffinity_np
#else
          pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
        }
        frames_range(fa, fb);
      });
    }
    frames_range(0, std::min<int64_t>(frames, per));
    for (auto &t : pool) t.join();
  }
  // per_feature normalisation over the valid frames (unbiased std, + eps), float output.
  const int64_t V = std::min<int64_t>(seq_len, frames);
  for (int m = 0; m < n_mels_; ++m) {
    const float *r = &mel[(size_t)m * frames];
    float *o = &out[(size_t)m * F];
    if (normalize_ == 1) {
      double mean = 0.0;
      for (int64_t t = 0; t < V; ++t) mean += r[t];
      mean /= (double)V;
      const float meanf = (float)mean;
      double var = 0.0;
      for (int64_t t = 0; t < V; ++t) { const double d = (double)(r[t] - meanf); var += d * d; }
      // torch: stds = sqrt(clamp(sum(d^2) / (len - 1), min=2**-24)); x = d / (stds + eps)
      double v = V > 1 ? var / (double)(V - 1) : 0.0;
      float vf = std::max((float)v, 5.9604644775390625e-08f);
      float stdf = std::sqrt(vf) + std_eps_;
      for (int64_t t = 0; t < V; ++t) o[t] = (r[t] - meanf) / stdf;
    } else {
      for (int64_t t = 0; t < V; ++t) o[t] = r[t];
    }
  }
  if (n_valid) *n_valid = seq_len;
  return out;
}

}  // namespace vc
