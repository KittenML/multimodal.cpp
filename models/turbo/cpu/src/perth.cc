#include "perth.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace vc::turbo_cpu {
namespace {

double bessel_i0(double x) {
  double s = 1.0, t = 1.0;
  for (int k = 1; k < 200; ++k) {
    t *= (x / (2.0 * k)) * (x / (2.0 * k));
    s += t;
    if (t < 1e-17 * s) break;
  }
  return s;
}

template <class F>
void pfor(vcr* r, int n, F&& f) {
  struct Ctx { F* f; } ctx{&f};
  vcr_parallel_for(r, n, [](void* c, int b, int e, int) { auto* x = static_cast<Ctx*>(c); for (int i = b; i < e; ++i) (*x->f)(i); }, &ctx);
}

}  // namespace

void Perth::load(const Pack& pk) {
  const Json& m = pk.meta("perth");
  sr_ = m.i("sample_rate", 32000);
  n_fft_ = m.i("n_fft", 2048);
  hop_ = m.i("hop", 320);
  sub_ = m.i("subband", 128);
  mag_min_ = static_cast<float>(m.num("mag_min", 1e-9));
  headroom_ = static_cast<float>(m.num("headroom_db", 15));
  mask_p_ = static_cast<float>(m.num("mask_p", 0.05));
  slope_ = static_cast<float>(m.num("leaky_slope", 0.01));
  if (m.i("win", n_fft_) != n_fft_) throw std::runtime_error("perth: win_length != n_fft not supported");
  const Json* acts = m.get("acts");
  for (int i = 0; pk.find("perth.c" + std::to_string(i) + "_w"); ++i) {
    convs_.push_back(make_conv(pk, "perth.c" + std::to_string(i)));
    acts_.push_back(acts && i < static_cast<int>(acts->a.size()) ? acts->a[i].b : true);
  }
  if (convs_.empty() || convs_.front().Ci != sub_ || convs_.back().Co != sub_) throw std::runtime_error("perth: conv shapes");
  win_.resize(n_fft_);
  for (int n = 0; n < n_fft_; ++n) win_[n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * M_PI * n / n_fft_));
  if (n_fft_ & (n_fft_ - 1)) throw std::runtime_error("perth: n_fft must be a power of two");
  tw_re_.resize(n_fft_ / 2);
  tw_im_.resize(n_fft_ / 2);
  for (int k = 0; k < n_fft_ / 2; ++k) {
    tw_re_[k] = static_cast<float>(std::cos(2.0 * M_PI * k / n_fft_));
    tw_im_[k] = static_cast<float>(-std::sin(2.0 * M_PI * k / n_fft_));
  }
  rev_.resize(n_fft_);
  int lg = 0;
  while ((1 << lg) < n_fft_) ++lg;
  for (int i = 0; i < n_fft_; ++i) {
    int x = 0;
    for (int b = 0; b < lg; ++b) x |= ((i >> b) & 1) << (lg - 1 - b);
    rev_[i] = x;
  }
}

// in-place radix-2 FFT; inverse uses conjugate twiddles (no 1/N here)
void Perth::fft(float* re, float* im, bool inverse) const {
  const int N = n_fft_;
  for (int i = 0; i < N; ++i)
    if (i < rev_[i]) { std::swap(re[i], re[rev_[i]]); std::swap(im[i], im[rev_[i]]); }
  for (int len = 2; len <= N; len <<= 1) {
    const int half = len >> 1, step = N / len;
    for (int s = 0; s < N; s += len)
      for (int j = 0; j < half; ++j) {
        const float wr = tw_re_[j * step], wi = inverse ? -tw_im_[j * step] : tw_im_[j * step];
        const int a = s + j, b = a + half;
        const float xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
  }
}

// Polyphase Kaiser-windowed sinc resampler, output rate = input * up / down; linear phase, zero delay.
void Perth::resample(const float* x, int n, int up, int down, int out_len, std::vector<float>* y) {
  const double rolloff = 0.95, beta = 9.0;
  const int zc = 32;
  const double a = (up >= down ? 1.0 : static_cast<double>(up) / down) * rolloff;  // 2 * cutoff, input units
  const int nh = static_cast<int>(std::ceil(zc / a));
  const double i0b = bessel_i0(beta);
  // phase p: tau = base + p / up
  std::vector<std::vector<float>> taps(up, std::vector<float>(2 * nh));
  for (int p = 0; p < up; ++p) {
    const double frac = static_cast<double>(p) / up;
    for (int k = -nh + 1; k <= nh; ++k) {
      const double d = k - frac;
      const double u = d / (nh + 1);
      double h = 0.0;
      if (std::fabs(u) < 1.0) {
        const double sx = a * d;
        const double sinc = std::fabs(sx) < 1e-12 ? 1.0 : std::sin(M_PI * sx) / (M_PI * sx);
        h = a * sinc * bessel_i0(beta * std::sqrt(1.0 - u * u)) / i0b;
      }
      taps[p][k + nh - 1] = static_cast<float>(h);
    }
  }
  y->assign(out_len, 0.0f);
  for (int m = 0; m < out_len; ++m) {
    const int64_t num = static_cast<int64_t>(m) * down;
    const int64_t base = num / up;
    const int p = static_cast<int>(num % up);
    const float* h = taps[p].data();
    double acc = 0.0;
    for (int k = -nh + 1; k <= nh; ++k) {
      const int64_t i = base + k;
      if (i < 0 || i >= n) continue;
      acc += static_cast<double>(x[i]) * h[k + nh - 1];
    }
    (*y)[m] = static_cast<float>(acc);
  }
}

void Perth::apply(vcr* r, const std::vector<float>& in24, std::vector<float>* out24) {
  const int L24 = static_cast<int>(in24.size());
  const int g = std::gcd(sr_, 24000);
  const int up = sr_ / g, down = 24000 / g;  // 4, 3
  const int L32 = static_cast<int>((static_cast<int64_t>(L24) * up + down - 1) / down);
  std::vector<float> x;
  resample(in24.data(), L24, up, down, L32, &x);
  const int nf = n_fft_ / 2 + 1, pad = n_fft_ / 2;
  const int F = 1 + L32 / hop_;
  std::vector<float> xpad(static_cast<size_t>(L32) + 2 * pad);
  for (int j = 0; j < L32 + 2 * pad; ++j) {
    int s = j - pad;
    if (s < 0) s = -s;
    if (s >= L32) s = 2 * (L32 - 1) - s;
    xpad[j] = x[s];
  }
  // spectrum -> normalised dB magnitude [nf][F] (time-major [F][nf] here) and phase
  std::vector<float> mag(static_cast<size_t>(F) * nf), ph(static_cast<size_t>(F) * nf);
  const float min_db = 20.0f * std::log10(mag_min_);
  const float scale = -min_db + headroom_;
  pfor(r, F, [&](int f) {
    std::vector<float> re(n_fft_), im(n_fft_, 0.0f);
    for (int n = 0; n < n_fft_; ++n) re[n] = xpad[static_cast<size_t>(f) * hop_ + n] * win_[n];
    fft(re.data(), im.data(), false);
    for (int k = 0; k < nf; ++k) {
      const float a = std::hypot(re[k], im[k]);
      const float db = 20.0f * std::log10(std::max(a, mag_min_));
      mag[static_cast<size_t>(f) * nf + k] = (db - min_db) / scale;
      ph[static_cast<size_t>(f) * nf + k] = std::atan2(im[k], re[k]);
    }
  });
  // energy mask over all bins
  std::vector<float> s(F);
  float smax = -INFINITY;
  for (int f = 0; f < F; ++f) {
    float acc = 0.0f;
    for (int k = 0; k < nf; ++k) acc += mag[static_cast<size_t>(f) * nf + k];
    s[f] = acc;
    smax = std::max(smax, acc);
  }
  const float thr = smax * mask_p_;
  // encoder on the low subband: [F][sub] time-major
  Buf a(static_cast<size_t>(F) * sub_), b;
  for (int f = 0; f < F; ++f) std::memcpy(a.data() + static_cast<size_t>(f) * sub_, mag.data() + static_cast<size_t>(f) * nf, sizeof(float) * sub_);
  int C = sub_;
  for (size_t i = 0; i < convs_.size(); ++i) {
    const Conv& c = convs_[i];
    Buf xp(static_cast<size_t>(F + 2 * c.pad) * C);
    std::memset(xp.data(), 0, sizeof(float) * c.pad * C);
    std::memcpy(xp.data() + static_cast<size_t>(c.pad) * C, a.data(), sizeof(float) * F * C);
    std::memset(xp.data() + static_cast<size_t>(c.pad + F) * C, 0, sizeof(float) * c.pad * C);
    b.resize(static_cast<size_t>(F) * c.Co);
    vcr_conv1d(r, c.lin.get(), xp.data(), F, C, c.K, c.dil, 1, b.data(), c.Co, nullptr);
    if (acts_[i]) vcr_leaky(r, b.data(), F, c.Co, c.Co, slope_, b.data(), c.Co);
    std::swap(a, b);
    C = c.Co;
  }
  for (int f = 0; f < F; ++f) {
    const float mk = s[f] > thr ? 1.0f : 0.0f;
    for (int k = 0; k < sub_; ++k) mag[static_cast<size_t>(f) * nf + k] += a[static_cast<size_t>(f) * sub_ + k] * mk;
  }
  // back to a complex spectrum, iSTFT
  const int Lout = hop_ * (F - 1);
  const int Lfull = n_fft_ + hop_ * (F - 1);
  std::vector<float> frames(static_cast<size_t>(F) * n_fft_);
  pfor(r, F, [&](int f) {
    std::vector<float> re(n_fft_, 0.0f), im(n_fft_, 0.0f);
    for (int k = 0; k < nf; ++k) {
      const float dn = mag[static_cast<size_t>(f) * nf + k] * scale + min_db;
      const float lin = std::pow(10.0f, std::min(dn / 20.0f, 10.0f));
      const float p = ph[static_cast<size_t>(f) * nf + k];
      re[k] = lin * std::cos(p);
      im[k] = lin * std::sin(p);
    }
    im[0] = 0.0f;
    im[nf - 1] = 0.0f;  // C2R ignores the imaginary parts of DC and Nyquist
    for (int k = 1; k < nf - 1; ++k) { re[n_fft_ - k] = re[k]; im[n_fft_ - k] = -im[k]; }
    fft(re.data(), im.data(), true);
    float* fr = frames.data() + static_cast<size_t>(f) * n_fft_;
    for (int n = 0; n < n_fft_; ++n) fr[n] = re[n] / static_cast<float>(n_fft_) * win_[n];
  });
  std::vector<double> ola(Lfull, 0.0), env(Lfull, 0.0);
  for (int f = 0; f < F; ++f)
    for (int n = 0; n < n_fft_; ++n) {
      ola[static_cast<size_t>(f) * hop_ + n] += frames[static_cast<size_t>(f) * n_fft_ + n];
      env[static_cast<size_t>(f) * hop_ + n] += static_cast<double>(win_[n]) * win_[n];
    }
  std::vector<float> y(Lout);
  for (int i = 0; i < Lout; ++i) {
    const int j = i + pad;
    y[i] = env[j] > 1e-11 ? static_cast<float>(ola[j] / env[j]) : 0.0f;
  }
  const int L24o = static_cast<int>((static_cast<int64_t>(Lout) * down + up - 1) / up);
  resample(y.data(), Lout, down, up, L24o, out24);
}

}  // namespace vc::turbo_cpu
