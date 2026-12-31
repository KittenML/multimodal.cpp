// Native Perth implicit watermarker (see perth.h for the exact pipeline it reproduces).
#include "perth.h"

#if defined(__aarch64__)
#include "../../../kernels/cpu/vieneu/vn_avx2_neon.h"
#else
#include <immintrin.h>
#include <soxr.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <numbers>
#include <numeric>

#include "vcpk.h"

namespace vcvn {

namespace {

constexpr int kSr = 32000, kNfft = 2048, kHop = 320, kBins = kNfft / 2 + 1, kSub = 128;
constexpr float kMinLevelDb = -180.0f;  // 20 * log10(stft_magnitude_min = 1e-9)
constexpr float kRange = 195.0f;        // -min_level_db + headroom_db (15)

// ------------------------------------------------------------------------------------------------ FFT (fp64)
struct Fft {
  int n = 0;
  std::vector<int> rev;
  std::vector<std::complex<double>> tw;
  explicit Fft(int n_) : n(n_), rev(n_), tw(n_ / 2) {
    int lg = 0;
    while ((1 << lg) < n) ++lg;
    for (int i = 0; i < n; ++i) {
      int r = 0;
      for (int b = 0; b < lg; ++b) r |= ((i >> b) & 1) << (lg - 1 - b);
      rev[i] = r;
    }
    for (int i = 0; i < n / 2; ++i) tw[i] = std::polar(1.0, -2.0 * std::numbers::pi * i / n);
  }
  // in-place forward (inverse = conj trick by the caller)
  void forward(std::complex<double>* a) const {
    for (int i = 0; i < n; ++i)
      if (i < rev[i]) std::swap(a[i], a[rev[i]]);
    for (int len = 2; len <= n; len <<= 1) {
      const int half = len / 2, step = n / len;
      for (int i = 0; i < n; i += len)
        for (int j = 0; j < half; ++j) {
          const std::complex<double> u = a[i + j], v = a[i + j + half] * tw[j * step];
          a[i + j] = u + v;
          a[i + j + half] = u - v;
        }
    }
  }
};

const Fft& fft2048() {
  static const Fft f(kNfft);
  return f;
}

const std::vector<float>& hann() {
  static const std::vector<float> w = [] {
    std::vector<float> v(kNfft);
    for (int i = 0; i < kNfft; ++i) v[i] = float(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / kNfft));  // periodic
    return v;
  }();
  return w;
}

// One task per index, on the caller's thread when there is no pool.
void pfor(vcmc::Par* par, int n, const std::function<void(int)>& f) {
  if (par) return par->run(n, f);
  for (int i = 0; i < n; ++i) f(i);
}

#if !defined(__aarch64__)
// librosa.resample(..., res_type='soxr_hq') on float32 mono: python-soxr divide_proc (SOXR_HQ, 1 thread,
// float32 interleaved I/O, process + flush) followed by librosa.util.fix_length(ceil(n * out / in)).
bool resample(const float* in, size_t n, double ir, double orr, std::vector<float>& out, std::string* err, vcmc::Par*) {
  soxr_error_t e = nullptr;
  const soxr_io_spec_t io = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
  const soxr_quality_spec_t q = soxr_quality_spec(SOXR_HQ, 0);
  const soxr_runtime_spec_t rt = soxr_runtime_spec(1);
  soxr_t s = soxr_create(ir, orr, 1, &e, &io, &q, &rt);
  if (!s || e) {
    if (err) *err = std::string("soxr_create: ") + (e ? e : "failed");
    if (s) soxr_delete(s);
    return false;
  }
  const size_t olen = size_t(double(n) * orr / ir + 1);
  out.assign(olen + 16, 0.f);
  size_t odone = 0, odone2 = 0;
  e = soxr_process(s, in, n, nullptr, out.data(), olen, &odone);
  if (!e) e = soxr_process(s, nullptr, 0, nullptr, out.data() + odone, olen - odone, &odone2);
  soxr_delete(s);
  if (e) {
    if (err) *err = std::string("soxr_process: ") + e;
    return false;
  }
  const size_t want = size_t(std::ceil(double(n) * orr / ir));
  out.resize(odone + odone2);
  out.resize(want, 0.f);  // fix_length: trim or zero-pad
  return true;
}
#else
double bessel_i0(double x) {
  double sum = 1.0, term = 1.0;
  for (int k = 1; k < 32; ++k) {
    term *= (x / (2.0 * k)) * (x / (2.0 * k));
    sum += term;
  }
  return sum;
}

// The Arm builds have no libsoxr: the same linear-phase Kaiser-windowed sinc polyphase resampler as the watermarker of
// the GGML TTS models (models/ggml_tts/perth.cc), with librosa's output length, ceil(n * out / in).
bool resample(const float* x, size_t n, double ir, double orr, std::vector<float>& y, std::string*, vcmc::Par* par) {
  const int g = std::gcd(int(ir), int(orr)), up = int(orr) / g, down = int(ir) / g;
  const double rolloff = 0.95, beta = 9.0;
  const int zc = 32;
  const double a = (up >= down ? 1.0 : double(up) / down) * rolloff, i0b = bessel_i0(beta);
  const int nh = int(std::ceil(zc / a));
  std::vector<std::vector<float>> taps(up, std::vector<float>(2 * nh));
  for (int p = 0; p < up; ++p) {
    for (int k = -nh + 1; k <= nh; ++k) {
      const double d = k - double(p) / up, u = d / (nh + 1), sx = a * d;
      const double sinc = std::fabs(sx) < 1e-12 ? 1.0 : std::sin(std::numbers::pi * sx) / (std::numbers::pi * sx);
      taps[p][k + nh - 1] =
          std::fabs(u) < 1.0 ? float(a * sinc * bessel_i0(beta * std::sqrt(1.0 - u * u)) / i0b) : 0.f;
    }
  }
  y.assign(size_t(std::ceil(double(n) * orr / ir)), 0.f);
  constexpr size_t kChunk = 2048;
  pfor(par, int((y.size() + kChunk - 1) / kChunk), [&](int task) {
  for (size_t m = task * kChunk, end = std::min(y.size(), m + kChunk); m < end; ++m) {
    const int64_t num = int64_t(m) * down, base = num / up;
    const float* h = taps[size_t(num % up)].data();
    double acc = 0.0;
    for (int k = -nh + 1; k <= nh; ++k) {
      const int64_t i = base + k;
      if (i >= 0 && i < int64_t(n)) acc += double(x[i]) * h[k + nh - 1];
    }
    y[m] = float(acc);
  }
  });
  return true;
}
#endif

struct ConvLayer {
  int cin = 0, cout = 0, k = 0;
  bool act = false;
  std::vector<float> wt;  // [(c * k + kk) * cout + o]
  std::vector<float> b;
};

// y[t][o] = b[o] + sum_{c,kk} w[o][c][kk] * x[t + kk - pad][c]; x is [T + 2 pad][cin] with zero pad rows.
// Fixed accumulation order (c, then kk) per output element: deterministic for any T.
void conv1d(const ConvLayer& L, const float* xpad, int T, float* y, vcmc::Par* par) {
  const int K = L.k, Co = L.cout;
  constexpr int TB = 6;
  pfor(par, Co / 16, [&](int panel) {
    const int o0 = panel * 16;
    const float* W = L.wt.data() + o0;
    for (int t0 = 0; t0 < T; t0 += TB) {
      const int nt = std::min(TB, T - t0);
      __m256 acc[TB][2];
      for (int r = 0; r < TB; ++r) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
      for (int c = 0; c < L.cin; ++c) {
        for (int kk = 0; kk < K; ++kk) {
          const float* w = W + size_t(c * K + kk) * Co;
          const __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8);
          const float* xr = xpad + size_t(t0 + kk) * L.cin + c;
          for (int r = 0; r < TB; ++r) {
            if (r >= nt) break;
            const __m256 xv = _mm256_broadcast_ss(xr + size_t(r) * L.cin);
            acc[r][0] = _mm256_fmadd_ps(xv, w0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(xv, w1, acc[r][1]);
          }
        }
      }
      for (int r = 0; r < nt; ++r) {
        float out[16];
        _mm256_storeu_ps(out, acc[r][0]);
        _mm256_storeu_ps(out + 8, acc[r][1]);
        float* yr = y + size_t(t0 + r) * Co + o0;
        for (int j = 0; j < 16; ++j) {
          float v = out[j] + L.b[o0 + j];
          if (L.act && !(v > 0.f)) v = v * 0.01f;
          yr[j] = v;
        }
      }
    }
  });
}

}  // namespace

struct Perth::Impl {
  ConvLayer layers[7];
};

Perth::~Perth() = default;

std::unique_ptr<Perth> Perth::load(const std::string& path, std::string* err) {
  Vcpk pk;
  if (!pk.open(path, err)) return nullptr;
  std::unique_ptr<Perth> p(new Perth());
  p->p_ = std::make_unique<Impl>();
  const int dims[7][3] = {{128, 256, 1}, {256, 256, 7}, {256, 256, 7}, {256, 256, 7},
                          {256, 256, 7}, {256, 256, 7}, {256, 128, 1}};
  for (int i = 0; i < 7; ++i) {
    ConvLayer& L = p->p_->layers[i];
    L.cin = dims[i][0];
    L.cout = dims[i][1];
    L.k = dims[i][2];
    const std::string pre = "enc." + std::to_string(i) + ".";
    const float* w = pk.data<float>(pre + "w", size_t(L.cout) * L.cin * L.k, err);
    const float* b = pk.data<float>(pre + "b", size_t(L.cout), err);
    const int32_t* act = pk.data<int32_t>(pre + "act", 1, err);
    if (!w || !b || !act) return nullptr;
    L.act = act[0] != 0;
    L.b.assign(b, b + L.cout);
    L.wt.resize(size_t(L.cout) * L.cin * L.k);
    for (int o = 0; o < L.cout; ++o)
      for (int c = 0; c < L.cin; ++c)
        for (int kk = 0; kk < L.k; ++kk)
          L.wt[size_t(c * L.k + kk) * L.cout + o] = w[(size_t(o) * L.cin + c) * L.k + kk];
  }
  if (p->p_->layers[6].act) {
    if (err) *err = "perth: last encoder layer must have no activation";
    return nullptr;
  }
  return p;
}

bool Perth::apply48k(std::vector<float>& block, std::string* err, vcmc::Par* par) const {
  const size_t n48 = block.size();
  if (n48 == 0) return true;
  // 1. 48 kHz -> 32 kHz
  std::vector<float> x;
  if (!resample(block.data(), n48, 48000.0, double(kSr), x, err, par)) return false;
  const int m = int(x.size());
  if (m <= kNfft / 2) {  // torch reflect padding needs m > n_fft / 2; blocks are always >= 1 frame (2560)
    if (err) *err = "perth: block too short";
    return false;
  }
  // 2. STFT, center=True, reflect padding
  const int T = 1 + m / kHop;
  std::vector<float> xp(size_t(m) + kNfft);
  for (int i = 0; i < m + kNfft; ++i) {
    int j = i - kNfft / 2;
    if (j < 0) j = -j;
    if (j >= m) j = 2 * (m - 1) - j;
    xp[i] = x[j];
  }
  const std::vector<float>& w = hann();
  const Fft& F = fft2048();
  std::vector<float> mag(size_t(kBins) * T), phase(size_t(kBins) * T);  // [bin][t]
  pfor(par, T, [&](int t) {
    std::vector<std::complex<double>> buf(kNfft);
    const float* seg = xp.data() + size_t(t) * kHop;
    for (int i = 0; i < kNfft; ++i) buf[i] = std::complex<double>(double(seg[i] * w[i]), 0.0);
    F.forward(buf.data());
    for (int f = 0; f < kBins; ++f) {
      const std::complex<float> z(float(buf[f].real()), float(buf[f].imag()));
      const float a = std::max(std::abs(z), 1e-9f);
      mag[size_t(f) * T + t] = (20.f * std::log10(a) - kMinLevelDb) / kRange;
      phase[size_t(f) * T + t] = std::arg(z);
    }
  });
  // 3. mask: frame energy of the normalised log-magnitude over all bins > 5% of the max
  std::vector<float> s(T, 0.f);
  for (int f = 0; f < kBins; ++f)
    for (int t = 0; t < T; ++t) s[t] += mag[size_t(f) * T + t];
  float smax = s[0];
  for (int t = 1; t < T; ++t) smax = std::max(smax, s[t]);
  const float thresh = smax * 0.05f;
  // 4. encoder residual on bins [0, 128)
  const Impl& P = *p_;
  int maxc = 0;
  for (const ConvLayer& L : P.layers) maxc = std::max(maxc, std::max(L.cin, L.cout));
  std::vector<float> a(size_t(T + 6) * maxc, 0.f), b(size_t(T + 6) * maxc, 0.f);
  // layer 0 input [T][128] (k = 1: no padding rows)
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < kSub; ++c) a[size_t(t) * kSub + c] = mag[size_t(c) * T + t];
  float* cur = a.data();
  float* nxt = b.data();
  for (int li = 0; li < 7; ++li) {
    const ConvLayer& L = P.layers[li];
    const ConvLayer* N = li < 6 ? &P.layers[li + 1] : nullptr;
    const int npad = N ? (N->k - 1) / 2 : 0;
    // write layer li's output into nxt with the next layer's padding rows
    std::fill(nxt, nxt + size_t(T + 2 * npad) * L.cout, 0.f);
    conv1d(L, cur, T, nxt + size_t(npad) * L.cout, par);
    std::swap(cur, nxt);
  }
  // cur: residual [T][128]
  for (int t = 0; t < T; ++t) {
    if (!(s[t] > thresh)) continue;
    for (int c = 0; c < kSub; ++c) mag[size_t(c) * T + t] += cur[size_t(t) * kSub + c];
  }
  // 5. denormalise, original phase, ISTFT (center=True, length=None)
  const int out_len = kHop * (T - 1);
  std::vector<double> ola(size_t(kNfft) + size_t(kHop) * (T - 1), 0.0), env(ola.size(), 0.0);
  std::vector<double> frames(size_t(T) * kNfft);
  pfor(par, T, [&](int t) {
    std::vector<std::complex<double>> buf(kNfft);
    // Hermitian full spectrum; DC and Nyquist imaginary parts dropped (C2R semantics)
    for (int f = 0; f < kBins; ++f) {
      float db = mag[size_t(f) * T + t] * kRange + kMinLevelDb;
      float e = std::min(db / 20.f, 10.f);
      const float am = std::pow(10.f, e);
      const float ph = phase[size_t(f) * T + t];
      const std::complex<float> z(am * std::cos(ph), am * std::sin(ph));
      std::complex<double> zd(z.real(), z.imag());
      if (f == 0 || f == kBins - 1) zd = std::complex<double>(zd.real(), 0.0);
      buf[f] = std::conj(zd);  // inverse via conj(FFT(conj(X)))
      if (f > 0 && f < kBins - 1) buf[kNfft - f] = zd;  // conj of conj
    }
    F.forward(buf.data());
    for (int i = 0; i < kNfft; ++i) frames[size_t(t) * kNfft + i] = buf[i].real() / kNfft;  // real(conj(.)) == real(.)
  });
  for (int t = 0; t < T; ++t) {
    const size_t off = size_t(t) * kHop;
    for (int i = 0; i < kNfft; ++i) {
      const double v = frames[size_t(t) * kNfft + i];
      ola[off + i] += v * double(w[i]);
      env[off + i] += double(w[i]) * double(w[i]);
    }
  }
  std::vector<float> y(out_len);
  for (int i = 0; i < out_len; ++i) {
    const size_t k = size_t(i) + kNfft / 2;
    y[i] = float(env[k] > 1e-11 ? ola[k] / env[k] : ola[k]);
  }
  // 6. 32 kHz -> 48 kHz, fix_length
  std::vector<float> z;
  if (!resample(y.data(), y.size(), double(kSr), 48000.0, z, err, par)) return false;
  if (z.size() != n48) z.resize(n48, 0.f);  // frame-aligned blocks already match; keep the stream length
  block.swap(z);
  return true;
}

}  // namespace vcvn
