// models/vieneu/cuda/vn_perth.cc: native port of resemble-perth 1.0.1 PerthImplicitWatermarker.apply_watermark
// (MIT), the watermark the vendor applies to every streamed block (v3turbo.py infer_stream -> _apply_watermark):
//   librosa.resample 48k -> 32k (soxr_hq via python-soxr 1.1.0: libsoxr 0.1.3-14-ga66f3ee, LGPL-2.1, loaded at run
//   time from its own shared library, same divide-and-flush calls as python-soxr's csoxr_divide_proc, then
//   librosa fix_length) -> torchaudio Spectrogram (n_fft 2048, hop 320, Hann periodic, center/reflect, complex) ->
//   magnitude dB, normalised -> encoder (Conv1d 128->256 k1, 5 x 256->256 k7, 256->128 k1, LeakyReLU 0.01) on the
//   0-2 kHz sub-band, gated by the energy mask -> back to complex with the original phase -> torch.istft ->
//   resample 32k -> 48k. fp32 throughout (tolerance tier vs torch/MKL: different FFT and conv summation order).
#include "vn_perth.h"
#include "../../turbo/gguf_table.h"
#include "vn_dl.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numbers>
#include <stdexcept>

#if defined(_MSC_VER) && !defined(__clang__)
#define VN_AVX2  // cl compiles AVX2 intrinsics without a flag
#else
#define VN_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace vn {
namespace {

// ---- libsoxr ABI (soxr.h 0.1.3): only what python-soxr's csoxr_divide_proc uses
struct soxr_io_spec_t { int itype, otype; double scale; void* e; unsigned long flags; };
struct soxr_quality_spec_t { double precision, phase_response, passband_end, stopband_begin; void* e; unsigned long flags; };
using soxr_t = void*;
using soxr_error_t = const char*;
struct Soxr {
  void* lib = nullptr;
  soxr_io_spec_t (*io_spec)(int, int) = nullptr;
  soxr_quality_spec_t (*quality_spec)(unsigned long, unsigned long) = nullptr;
  soxr_t (*create)(double, double, unsigned, soxr_error_t*, const soxr_io_spec_t*, const soxr_quality_spec_t*,
                   const void*) = nullptr;
  soxr_error_t (*process)(soxr_t, const void*, size_t, size_t*, void*, size_t, size_t*) = nullptr;
  void (*del)(soxr_t) = nullptr;
};
Soxr g_soxr;

constexpr unsigned long kSoxrHQ = 4;  // SOXR_HQ = SOXR_20_BITQ
constexpr int kFloat32I = 0;          // SOXR_FLOAT32_I

// librosa.resample(..., res_type="soxr_hq", fix=True): soxr.resample (divide_proc) then fix_length(ceil(n*ratio))
std::mutex g_soxr_mu;  // libsoxr keeps lazily-initialised shared tables (DFT setups): serialise every resample
std::vector<float> resample(const std::vector<float>& x, double in_rate, double out_rate) {
  std::lock_guard<std::mutex> whole(g_soxr_mu);
  const soxr_io_spec_t io = g_soxr.io_spec(kFloat32I, kFloat32I);
  const soxr_quality_spec_t q = g_soxr.quality_spec(kSoxrHQ, 0);
  soxr_error_t err = nullptr;
  soxr_t s = g_soxr.create(in_rate, out_rate, 1, &err, &io, &q, nullptr);
  if (err || !s) throw std::runtime_error(std::string("soxr_create: ") + (err ? err : "null"));
  const size_t ilen = x.size();
  const size_t olen = (size_t)(ilen * out_rate / in_rate + 1);
  const size_t div_len = (size_t)std::max(1000., 48000 * in_rate / out_rate);
  std::vector<float> y(olen, 0.f);
  size_t out_pos = 0, odone = 0;
  for (size_t idx = 0; idx < ilen; idx += div_len) {
    err = g_soxr.process(s, x.data() + idx, std::min(div_len, ilen - idx), nullptr, y.data() + out_pos, olen - out_pos,
                         &odone);
    out_pos += odone;
  }
  err = g_soxr.process(s, nullptr, 0, nullptr, y.data() + out_pos, olen - out_pos, &odone);
  out_pos += odone;
  g_soxr.del(s);
  if (err) throw std::runtime_error(std::string("soxr_process: ") + err);
  y.resize(out_pos);
  const size_t want = (size_t)std::ceil((double)ilen * (out_rate / in_rate));
  y.resize(want, 0.f);  // librosa fix_length: pad with zeros or trim
  return y;
}

// ---- radix-2 complex FFT (n a power of two), in place, double-precision twiddles from a table
void fft(std::vector<std::complex<float>>& a, bool inverse) {
  const size_t n = a.size();
  static thread_local std::vector<std::complex<float>> tw;
  if (tw.size() != n / 2) {
    tw.resize(n / 2);
    for (size_t k = 0; k < n / 2; ++k) tw[k] = std::complex<float>(std::polar(1.0, -2.0 * std::numbers::pi * (double)k / (double)n));
  }
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    const size_t step = n / len;
    for (size_t i = 0; i < n; i += len)
      for (size_t k = 0; k < len / 2; ++k) {
        const float wr = tw[k * step].real(), wi = inverse ? -tw[k * step].imag() : tw[k * step].imag();
        const float ur = a[i + k].real(), ui = a[i + k].imag();
        const float xr = a[i + k + len / 2].real(), xi = a[i + k + len / 2].imag();
        const float vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
        a[i + k] = {ur + vr, ui + vi};
        a[i + k + len / 2] = {ur - vr, ui - vi};
      }
  }
}

// Conv1d (zero padding (k-1)/2) + bias + optional LeakyReLU(0.01) on time-major x[T][in] -> y[T][out].
// Register-blocked: 4 time steps x 16 output channels of accumulators stay in AVX registers across the whole
// in x k reduction. Weights are packed [out/16][in][k][16] (one 64-byte line per (i, k) step, read sequentially),
// the input is channel-major with zero padding [in][T + 2p + 4] so the 4 time steps of a step are adjacent.
VN_AVX2 void conv_tm(const float* wpk, const float* b, int in, int out, int k, bool act,
                                                 int T, const std::vector<float>& x, std::vector<float>& y) {
  const int p = (k - 1) / 2;
  const int Tp = T + 2 * p + 4;
  thread_local std::vector<float> xc;
  xc.assign((size_t)in * Tp, 0.f);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < in; ++i) xc[(size_t)i * Tp + t + p] = x[(size_t)t * in + i];
  y.assign((size_t)T * out, 0.f);
  for (int o0 = 0; o0 < out; o0 += 16) {
    const float* wb = wpk + (size_t)(o0 / 16) * in * k * 16;
    for (int t0 = 0; t0 < T; t0 += 4) {
      __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
      const float* w = wb;
      for (int i = 0; i < in; ++i) {
        const float* xr = &xc[(size_t)i * Tp + t0];
        for (int kk = 0; kk < k; ++kk, w += 16) {
          const __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8);
          __m256 xv = _mm256_broadcast_ss(xr + kk);
          a00 = _mm256_fmadd_ps(xv, w0, a00); a01 = _mm256_fmadd_ps(xv, w1, a01);
          xv = _mm256_broadcast_ss(xr + kk + 1);
          a10 = _mm256_fmadd_ps(xv, w0, a10); a11 = _mm256_fmadd_ps(xv, w1, a11);
          xv = _mm256_broadcast_ss(xr + kk + 2);
          a20 = _mm256_fmadd_ps(xv, w0, a20); a21 = _mm256_fmadd_ps(xv, w1, a21);
          xv = _mm256_broadcast_ss(xr + kk + 3);
          a30 = _mm256_fmadd_ps(xv, w0, a30); a31 = _mm256_fmadd_ps(xv, w1, a31);
        }
      }
      alignas(32) float acc[4][16];
      _mm256_store_ps(acc[0], a00); _mm256_store_ps(acc[0] + 8, a01);
      _mm256_store_ps(acc[1], a10); _mm256_store_ps(acc[1] + 8, a11);
      _mm256_store_ps(acc[2], a20); _mm256_store_ps(acc[2] + 8, a21);
      _mm256_store_ps(acc[3], a30); _mm256_store_ps(acc[3] + 8, a31);
      for (int u = 0; u < 4 && t0 + u < T; ++u)
        for (int o = 0; o < 16; ++o) {
          float v = acc[u][o] + b[o0 + o];
          if (act && v < 0.f) v *= 0.01f;
          y[(size_t)(t0 + u) * out + o0 + o] = v;
        }
    }
  }
}

// Real FFT of n (power of two) via an n/2 complex FFT; out has n/2+1 bins. Float twiddles from a table.
void rfft(const float* x, int n, std::complex<float>* out) {
  thread_local std::vector<std::complex<float>> z;
  thread_local std::vector<std::complex<float>> tw;
  const int h = n / 2;
  if ((int)tw.size() != h) {
    tw.resize(h);
    for (int k = 0; k < h; ++k) tw[k] = std::complex<float>(std::polar(1.0, -2.0 * std::numbers::pi * (double)k / (double)n));
  }
  z.resize(h);
  for (int i = 0; i < h; ++i) z[i] = {x[2 * i], x[2 * i + 1]};
  fft(z, false);
  for (int k = 0; k <= h; ++k) {
    const std::complex<float> zk = z[k % h], zc = std::conj(z[(h - k) % h]);
    const std::complex<float> e = (zk + zc) * 0.5f;
    const std::complex<float> dz = zk - zc;
    const std::complex<float> o = {dz.imag() * 0.5f, -dz.real() * 0.5f};  // (zk - zc) * (-0.5 i)
    const std::complex<float> w = k < h ? tw[k] : std::complex<float>(-1.f, 0.f);
    out[k] = {e.real() + w.real() * o.real() - w.imag() * o.imag(), e.imag() + w.real() * o.imag() + w.imag() * o.real()};
  }
}
// Inverse of rfft (Hermitian spectrum of n/2+1 bins -> n real samples), unnormalised (sum, like a plain IDFT).
void irfft(const std::complex<float>* X, int n, float* x) {
  thread_local std::vector<std::complex<float>> z;
  thread_local std::vector<std::complex<float>> tw;
  const int h = n / 2;
  if ((int)tw.size() != h) {
    tw.resize(h);
    for (int k = 0; k < h; ++k) tw[k] = std::complex<float>(std::polar(1.0, 2.0 * std::numbers::pi * (double)k / (double)n));
  }
  z.resize(h);
  for (int k = 0; k < h; ++k) {
    const std::complex<float> a = X[k], bc = std::conj(X[h - k]);
    const std::complex<float> e = a + bc, d = a - bc;
    const float or_ = d.real() * tw[k].real() - d.imag() * tw[k].imag();
    const float oi = d.real() * tw[k].imag() + d.imag() * tw[k].real();
    z[k] = {e.real() - oi, e.imag() + or_};  // e + i * o
  }
  fft(z, true);
  for (int i = 0; i < h; ++i) {
    x[2 * i] = z[i].real();
    x[2 * i + 1] = z[i].imag();
  }
}

}  // namespace

struct PerthModel {
  struct Layer { int out, in, k; bool act; std::vector<float> w, b, wt; };
  std::vector<Layer> L;
  int n_fft = 2048, hop = 320, sr = 32000, subband = 128;
  std::vector<float> window;  // Hann, periodic
};
static PerthModel g_pm;

std::string Perth::load(const std::string& dir) try {
  ok_ = false;
  g_soxr.lib = open_library_near(dir, kSoxrLibrary);
  if (!g_soxr.lib) return std::string("cannot load ") + kSoxrLibrary + ": " + library_error();
  g_soxr.io_spec = reinterpret_cast<decltype(g_soxr.io_spec)>(library_symbol(g_soxr.lib, "soxr_io_spec"));
  g_soxr.quality_spec = reinterpret_cast<decltype(g_soxr.quality_spec)>(library_symbol(g_soxr.lib, "soxr_quality_spec"));
  g_soxr.create = reinterpret_cast<decltype(g_soxr.create)>(library_symbol(g_soxr.lib, "soxr_create"));
  g_soxr.process = reinterpret_cast<decltype(g_soxr.process)>(library_symbol(g_soxr.lib, "soxr_process"));
  g_soxr.del = reinterpret_cast<decltype(g_soxr.del)>(library_symbol(g_soxr.lib, "soxr_delete"));
  if (!g_soxr.io_spec || !g_soxr.quality_spec || !g_soxr.create || !g_soxr.process || !g_soxr.del)
    return "libsoxr lacks the expected symbols";
  g_pm.L.clear();
  const auto folder = std::filesystem::u8path(dir);
  if (std::ifstream g{folder / "perth.gguf", std::ios::binary}; g) {  // the published pack (tools/vieneu_to_gguf.py)
    const std::string blob((std::istreambuf_iterator<char>(g)), std::istreambuf_iterator<char>());
    turbo_gguf::Table t = turbo_gguf::table(reinterpret_cast<const uint8_t*>(blob.data()), blob.size(), blob.size());
    const std::string act = t.kv["vieneu.perth.act"];  // one '0' or '1' per layer
    for (size_t i = 0; i < act.size(); ++i) {
      const std::string name = "layer" + std::to_string(i);
      const auto w = t.tensors.find(name + ".w"), b = t.tensors.find(name + ".b");
      if (w == t.tensors.end() || b == t.tensors.end() || w->second.type != 0 || w->second.shape.size() != 3 ||
          b->second.type != 0 || b->second.nbytes != (uint64_t)w->second.shape[0] * 4)
        return "perth.gguf: missing or bad " + name;
      PerthModel::Layer l{(int)w->second.shape[0], (int)w->second.shape[1], (int)w->second.shape[2], act[i] == '1', {}, {}};
      l.w.resize(w->second.nbytes / 4);
      l.b.resize(l.out);
      std::memcpy(l.w.data(), blob.data() + w->second.offset, w->second.nbytes);
      std::memcpy(l.b.data(), blob.data() + b->second.offset, b->second.nbytes);
      g_pm.L.push_back(std::move(l));
    }
    if (g_pm.L.empty()) return "perth.gguf has no layers";
  } else {
    std::ifstream f(folder / "perth.bin", std::ios::binary);
    if (!f) return "cannot open " + dir + "/perth.bin";
    char mg[4];
    uint32_t ver = 0, n = 0;
    f.read(mg, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&n), 4);
    if (std::memcmp(mg, "VNPT", 4) != 0 || ver != 1) return "not a perth.bin";
    for (uint32_t i = 0; i < n; ++i) {
      int32_t h[4];
      f.read(reinterpret_cast<char*>(h), 16);
      PerthModel::Layer l{h[0], h[1], h[2], h[3] != 0, {}, {}};
      l.w.resize((size_t)l.out * l.in * l.k);
      l.b.resize(l.out);
      f.read(reinterpret_cast<char*>(l.w.data()), (std::streamsize)(l.w.size() * 4));
      f.read(reinterpret_cast<char*>(l.b.data()), (std::streamsize)(l.b.size() * 4));
      g_pm.L.push_back(std::move(l));
    }
    if (!f) return "perth.bin truncated";
  }
  for (auto& l : g_pm.L) {
    if (l.out % 16) return "perth layer width not a multiple of 16";
    l.wt.resize(l.w.size());  // packed [out/16][in][k][16]
    for (int o = 0; o < l.out; ++o)
      for (int ii = 0; ii < l.in; ++ii)
        for (int k = 0; k < l.k; ++k)
          l.wt[(((size_t)(o / 16) * l.in + ii) * l.k + k) * 16 + (o % 16)] = l.w[((size_t)o * l.in + ii) * l.k + k];
  }
  g_pm.subband = g_pm.L.front().in;
  // torch.hann_window(2048) (periodic): 0.5 - 0.5 cos(2 pi n / N)
  g_pm.window.resize(g_pm.n_fft);
  for (int i = 0; i < g_pm.n_fft; ++i)
    g_pm.window[i] = (float)(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * (double)i / (double)g_pm.n_fft));
  ok_ = true;
  // warm-up on this thread so every lazily-built libsoxr / FFT table exists before concurrent use
  std::vector<float> warm(15360, 0.f);
  for (int i = 0; i < 15360; ++i) warm[i] = 0.01f * std::sin(0.01f * (float)i);
  apply(warm, 48000);
  return "";
} catch (const std::exception& e) {
  return e.what();
}

double g_prof[6] = {0, 0, 0, 0, 0, 0};
static inline double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void Perth::apply(std::vector<float>& block, int sample_rate) const {
  if (!ok_ || block.empty()) return;
  double tp = now_ms();
  auto lap = [&](int i) { const double t = now_ms(); g_prof[i] += t - tp; tp = t; };
  const PerthModel& m = g_pm;
  const bool change = sample_rate != m.sr;
  std::vector<float> x = change ? resample(block, sample_rate, m.sr) : block;
  lap(0);
  const int N = m.n_fft, H = m.hop, F = N / 2 + 1, pad = N / 2;
  const int n = (int)x.size();
  if (n <= pad) return;  // reflect padding needs more than n_fft/2 samples (torch would raise)
  // center=True, reflect padding
  std::vector<float> xp((size_t)n + 2 * pad);
  for (int i = 0; i < n + 2 * pad; ++i) {
    int j = i - pad;
    if (j < 0) j = -j;
    if (j >= n) j = 2 * (n - 1) - j;
    xp[i] = x[j];
  }
  const int T = 1 + n / H;
  std::vector<float> mag((size_t)F * T);                // [f][t] normalised dB
  std::vector<std::complex<float>> spec((size_t)F * T);  // [f][t] the analysis spectrum (phase source)
  std::vector<std::complex<float>> buf(N);
  std::vector<float> fr(N);
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < N; ++i) fr[i] = xp[(size_t)t * H + i] * m.window[i];
    rfft(fr.data(), N, buf.data());
    for (int fq = 0; fq < F; ++fq) {
      const float re = buf[fq].real(), im = buf[fq].imag();
      const float a = std::hypot(re, im);
      spec[(size_t)fq * T + t] = buf[fq];
      const float db = 20.f * std::log10(std::max(a, 1e-9f));
      mag[(size_t)fq * T + t] = (db - (-180.f)) / (180.f + 15.f);
    }
  }
  lap(1);
  // magmask: sum over frequency, > 5% of the max over time
  std::vector<float> mask(T);
  float smax = -1e30f;
  for (int t = 0; t < T; ++t) {
    float s = 0.f;
    for (int fq = 0; fq < F; ++fq) s += mag[(size_t)fq * T + t];
    mask[t] = s;
    smax = std::max(smax, s);
  }
  const float th = smax * 0.05f;
  for (int t = 0; t < T; ++t) mask[t] = mask[t] > th ? 1.f : 0.f;
  // encoder on the sub-band [0, subband): time-major activations, weights pre-transposed to [in][k][out] so the
  // inner loop runs over output channels (contiguous, vectorised), 4 time steps share each weight load
  std::vector<float> cur((size_t)T * m.subband), nxt;
  for (int t = 0; t < T; ++t)
    for (int fq = 0; fq < m.subband; ++fq) cur[(size_t)t * m.subband + fq] = mag[(size_t)fq * T + t];
  for (const auto& l : m.L) conv_tm(l.wt.data(), l.b.data(), l.in, l.out, l.k, l.act, T, cur, nxt), cur.swap(nxt);
  lap(2);
  for (int fq = 0; fq < m.subband; ++fq)
    for (int t = 0; t < T; ++t) mag[(size_t)fq * T + t] += cur[(size_t)t * m.subband + fq] * mask[t];
  // back to a complex spectrum and torch.istft (center=True, Hann, window-envelope normalisation)
  const int L = H * (T - 1);
  std::vector<float> out((size_t)N + (size_t)H * (T - 1), 0.f), env(out.size(), 0.f);
  for (int t = 0; t < T; ++t) {
    // Vendor: magnitude back from dB and phase from atan2, i.e. a * exp(i * angle(X)). Only the watermarked
    // sub-band of unmasked frames changes magnitude; elsewhere the dB round trip returns |X| (max(|X|, 1e-9)), so
    // X itself is used (identical up to fp32 rounding of the round trip) and atan2/cos/sin are never evaluated.
    for (int fq = 0; fq < F; ++fq) {
      const std::complex<float> X = spec[(size_t)fq * T + t];
      const float ax = std::abs(X);
      const bool changed = fq < m.subband && mask[t] != 0.f;
      if (!changed && ax >= 1e-9f) {
        buf[fq] = X;
        continue;
      }
      const float db = mag[(size_t)fq * T + t] * 195.f - 180.f;
      const float a = std::pow(10.f, std::min(db / 20.f, 10.f));
      buf[fq] = ax > 0.f ? std::complex<float>(X.real() * (a / ax), X.imag() * (a / ax)) : std::complex<float>(a, 0.f);
    }
    buf[0] = {buf[0].real(), 0.f};
    buf[F - 1] = {buf[F - 1].real(), 0.f};
    irfft(buf.data(), N, fr.data());
    for (int i = 0; i < N; ++i) {
      out[(size_t)t * H + i] += fr[i] / (float)N * m.window[i];
      env[(size_t)t * H + i] += m.window[i] * m.window[i];
    }
  }
  std::vector<float> y(L);
  for (int i = 0; i < L; ++i) {
    const float e = env[(size_t)i + pad];
    y[i] = e > 1e-11f ? out[(size_t)i + pad] / e : 0.f;
  }
  lap(3);
  block = change ? resample(y, m.sr, sample_rate) : y;
  lap(4);
}

}  // namespace vn
