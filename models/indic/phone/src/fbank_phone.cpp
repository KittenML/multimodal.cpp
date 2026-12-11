#include "fbank_phone.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace indic_phone {
namespace {

struct Reader {
  const char *p, *end;
  template <class T>
  T rd() {
    T v;
    take(&v, sizeof(T));
    return v;
  }
  void take(void *dst, size_t n) {
    if ((size_t)(end - p) < n) throw std::runtime_error("fbank pack truncated");
    std::memcpy(dst, p, n);
    p += n;
  }
};

}  // namespace

// vc_pack/fbank.bin, written by tools/prepare_pack.py (little endian):
//   char[8] "VCFBANK1"; int32 n_fft, hop, win_length, n_mels, pad_to, normalize;
//   float32 preemph, log_guard, pad_value, std_eps;
//   float32 window[n_fft] (already zero-padded/centred as torch.stft uses it);
//   float32 fb[n_mels * (n_fft/2+1)].
NemoFbank::NemoFbank(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  const std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  parse(blob.data(), blob.size());
}

NemoFbank::NemoFbank(const char *blob, size_t size) { parse(blob, size); }

void NemoFbank::parse(const char *blob, size_t size) {
  Reader f{blob, blob + size};
  char magic[8];
  f.take(magic, 8);
  if (std::memcmp(magic, "VCFBANK1", 8) != 0) throw std::runtime_error("bad fbank pack");
  n_fft_ = f.rd<int32_t>();
  hop_ = f.rd<int32_t>();
  win_ = f.rd<int32_t>();
  n_mels_ = f.rd<int32_t>();
  pad_to_ = f.rd<int32_t>();
  normalize_ = f.rd<int32_t>();
  preemph_ = f.rd<float>();
  log_guard_ = f.rd<float>();
  pad_value_ = f.rd<float>();
  std_eps_ = f.rd<float>();
  const int nb = n_fft_ / 2 + 1;
  window_.resize(n_fft_);
  f.take(window_.data(), sizeof(float) * n_fft_);
  fb_.resize((size_t)n_mels_ * nb);
  f.take(fb_.data(), sizeof(float) * fb_.size());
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
  // waveform = int16 / 32768 (vendor worker; exact in float)
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = (float)pcm[i] / 32768.f;
  return compute_f32(x.data(), n, n_valid);
}

std::vector<float> NemoFbank::compute_f32(const float *x, size_t n, int64_t *n_valid) const {
  if (n < (size_t)(n_fft_ / 2 + 1)) throw std::runtime_error("audio shorter than the reflect pad");
  const int N = n_fft_, nb = N / 2 + 1, pad = N / 2;
  // pre-emphasis in float32 like torch: x = cat(x[0], x[1:] - preemph * x[:-1]).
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
  std::vector<double> re(N), im(N);
  for (int64_t f0 = 0; f0 < frames; f0 += 2) {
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
  int64_t F = frames;
  if (pad_to_ > 0 && F % pad_to_) F += pad_to_ - F % pad_to_;
  std::vector<float> out((size_t)n_mels_ * F, pad_value_);
  std::vector<float> mel((size_t)n_mels_ * frames);
  for (int64_t t = 0; t < frames; ++t) {
    const float *p = &power[(size_t)t * nb];
    for (int m = 0; m < n_mels_; ++m) {
      const float *w = &fb_[(size_t)m * nb];
      double s = 0.0;
      for (int k = fb_lo_[m]; k < fb_hi_[m]; ++k) s += (double)w[k] * (double)p[k];
      mel[(size_t)m * frames + t] = std::log((float)s + log_guard_);
    }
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

}  // namespace indic_phone
