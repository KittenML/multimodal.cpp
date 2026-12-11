// Perth implicit watermark, native (see perth.h).
#include "perth.h"

#include <soxr.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>

#include "gpu_compat.h"
#include "pack.h"
#include "vck/vck.h"

namespace tth {

namespace {
constexpr int kSR = 32000, kNFFT = 2048, kHop = 320, kBins = kNFFT / 2 + 1, kHidden = 256;
constexpr double kMagMin = 1e-9;
constexpr int kLayers = 7;

// In-place iterative radix-2 complex FFT (double), size 2048. sign = -1 forward, +1 inverse (unscaled).
struct Fft {
  std::vector<std::complex<double>> tw;
  std::vector<int> rev;
  Fft() {
    tw.resize(kNFFT / 2);
    for (int k = 0; k < kNFFT / 2; ++k) tw[k] = std::polar(1.0, -2.0 * M_PI * k / kNFFT);
    rev.resize(kNFFT);
    int bits = 0;
    while ((1 << bits) < kNFFT) ++bits;
    for (int i = 0; i < kNFFT; ++i) {
      int r = 0;
      for (int b = 0; b < bits; ++b)
        if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = r;
    }
  }
  void run(std::complex<double>* a, int sign) const {
    for (int i = 0; i < kNFFT; ++i)
      if (i < rev[i]) std::swap(a[i], a[rev[i]]);
    for (int len = 2; len <= kNFFT; len <<= 1) {
      const int half = len >> 1, step = kNFFT / len;
      for (int i = 0; i < kNFFT; i += len)
        for (int j = 0; j < half; ++j) {
          std::complex<double> w = tw[j * step];
          if (sign > 0) w = std::conj(w);
          const std::complex<double> u = a[i + j], v = a[i + j + half] * w;
          a[i + j] = u + v;
          a[i + j + half] = u - v;
        }
    }
  }
};

// librosa.resample(res_type="soxr_hq") = soxr HQ, then fix_length to ceil(n * out / in).
bool resample(const std::vector<float>& in, double ir, double orate, std::vector<float>* out, std::string* err) {
  const size_t want = (size_t)std::ceil((double)in.size() * orate / ir);
  std::vector<float> o(want + 64, 0.f);
  size_t odone = 0;
  const soxr_io_spec_t io = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
  const soxr_quality_spec_t q = soxr_quality_spec(SOXR_HQ, 0);
  soxr_error_t e = soxr_oneshot(ir, orate, 1, in.data(), in.size(), nullptr, o.data(), o.size(), &odone, &io, &q,
                                nullptr);
  if (e) {
    *err = std::string("soxr: ") + e;
    return false;
  }
  o.resize(odone);
  o.resize(want, 0.f);  // fix_length: pad with zeros or trim
  out->swap(o);
  return true;
}
}  // namespace

struct PerthWeights {
  std::vector<void*> allocs;
  const float* wp[kLayers] = {};
  const float* b[kLayers] = {};
  int cin[kLayers] = {}, cout[kLayers] = {}, K[kLayers] = {};
  int subband = 128;
  std::vector<float> window;  // periodic Hann 2048
};

PerthModel::PerthModel() : w_(std::make_unique<PerthWeights>()) {}
PerthModel::~PerthModel() {
  for (void* p : w_->allocs) hipFree(p);
}

bool PerthModel::load(Pack& pk, std::string* err) {
  PerthWeights& W = *w_;
  W.subband = (int)std::lround(kBins * 2000.0 / (kSR / 2.0));  // compute_subband_freq: round(1025 * 2000 / 16000)
  for (int i = 0; i < kLayers; ++i) {
    const std::string n = "perth.c" + std::to_string(i);
    const PackTensor* t = pk.get(n + ".w");
    const PackTensor* bt = pk.get(n + ".b");
    if (!t || !bt || t->dims.size() != 3) {
      *err = "pack has no " + n;
      return false;
    }
    const int Co = (int)t->dims[0], K = (int)t->dims[1], Ci = (int)t->dims[2];  // stored [Co][K][Ci]
    W.cin[i] = Ci;
    W.cout[i] = Co;
    W.K[i] = K;
    std::vector<float> wt((size_t)Co * Ci * K);
    const float* src = (const float*)t->data;
    for (int o = 0; o < Co; ++o)
      for (int k = 0; k < K; ++k)
        for (int c = 0; c < Ci; ++c) wt[((size_t)o * Ci + c) * K + k] = src[((size_t)o * K + k) * Ci + c];
    std::vector<float> packed(vck_conv1d_packed_floats(Ci, Co, K));
    vck_conv1d_pack(wt.data(), Ci, Co, K, packed.data());
    void* d = nullptr;
    void* db = nullptr;
    if (hipMalloc(&d, packed.size() * 4) != hipSuccess || hipMalloc(&db, (size_t)Co * 4) != hipSuccess) {
      *err = "perth device alloc";
      return false;
    }
    W.allocs.push_back(d);
    W.allocs.push_back(db);
    hipMemcpy(d, packed.data(), packed.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(db, bt->data, (size_t)Co * 4, hipMemcpyHostToDevice);
    W.wp[i] = (const float*)d;
    W.b[i] = (const float*)db;
  }
  if (W.cin[0] != W.subband || W.cout[kLayers - 1] != W.subband || W.cout[0] != kHidden) {
    *err = "unexpected Perth geometry";
    return false;
  }
  W.window.resize(kNFFT);
  for (int i = 0; i < kNFFT; ++i) W.window[i] = (float)(0.5 - 0.5 * std::cos(2.0 * M_PI * i / kNFFT));  // torch.hann_window
  return true;
}

struct PerthMarker::Impl {
  const PerthWeights* W = nullptr;
  hipStream_t st = nullptr;
  int Tmax = 0;
  float *x = nullptr, *a = nullptr, *b = nullptr;  // device [256][Tmax]
  Fft fft;
};

PerthMarker::PerthMarker() : p_(std::make_unique<Impl>()) {}
PerthMarker::~PerthMarker() {
  hipFree(p_->x);
  hipFree(p_->a);
  hipFree(p_->b);
  if (p_->st) hipStreamDestroy(p_->st);
}

bool PerthMarker::init(const PerthModel* m, int64_t max_samples, std::string* err) {
  Impl& I = *p_;
  I.W = m->w();
  const int64_t n32 = (int64_t)std::ceil(max_samples * 4.0 / 3.0) + 8;
  I.Tmax = (int)(n32 / kHop + 2);
  if (hipStreamCreateWithFlags(&I.st, hipStreamNonBlocking) != hipSuccess ||
      hipMalloc((void**)&I.x, (size_t)kHidden * I.Tmax * 4) != hipSuccess ||
      hipMalloc((void**)&I.a, (size_t)kHidden * I.Tmax * 4) != hipSuccess ||
      hipMalloc((void**)&I.b, (size_t)kHidden * I.Tmax * 4) != hipSuccess) {
    *err = "perth scratch alloc";
    return false;
  }
  return true;
}

bool PerthMarker::apply(std::vector<float>* wav, std::string* err) {
  Impl& I = *p_;
  const PerthWeights& W = *I.W;
  std::vector<float> s32;
  if (!resample(*wav, 24000.0, (double)kSR, &s32, err)) return false;
  const int64_t L = (int64_t)s32.size();
  if (L < kNFFT / 2 + 1) return true;  // reflect padding needs L > n_fft/2: leave very short clips unmarked
  const int T = (int)(1 + L / kHop);
  if (T > I.Tmax) {
    *err = "perth input too long";
    return false;
  }
  // STFT (centre, reflect pad n_fft/2): norm dB [kBins][T] and phase
  std::vector<float> norm((size_t)kBins * T), mag_db_dummy;
  std::vector<float> phase((size_t)kBins * T);
  std::vector<std::complex<double>> buf(kNFFT);
  const double min_db = 20.0 * std::log10(kMagMin), scale = 1.0 / (-min_db + 15.0);
  for (int t = 0; t < T; ++t) {
    for (int m = 0; m < kNFFT; ++m) {
      int64_t p = (int64_t)t * kHop + m - kNFFT / 2;
      if (p < 0) p = -p;
      if (p >= L) p = 2 * (L - 1) - p;
      buf[m] = std::complex<double>((double)s32[p] * W.window[m], 0.0);
    }
    I.fft.run(buf.data(), -1);
    for (int k = 0; k < kBins; ++k) {
      const float re = (float)buf[k].real(), im = (float)buf[k].imag();
      const float mag = std::hypot(re, im);
      const float db = 20.0f * std::log10(std::max(mag, (float)kMagMin));
      norm[(size_t)k * T + t] = (float)((db - min_db) * scale);
      phase[(size_t)k * T + t] = std::atan2(im, re);
    }
  }
  // mask[t] = sum_f norm[f][t] > 0.05 * max_t(...)
  std::vector<float> colsum(T, 0.f);
  for (int k = 0; k < kBins; ++k)
    for (int t = 0; t < T; ++t) colsum[t] += norm[(size_t)k * T + t];
  const float thr = *std::max_element(colsum.begin(), colsum.end()) * 0.05f;
  // encoder on the lowest `subband` bins, GPU
  const int SB = W.subband;
  hipMemcpyAsync(I.x, norm.data(), (size_t)SB * T * 4, hipMemcpyHostToDevice, I.st);
  const float* in = I.x;
  float* outs[2] = {I.a, I.b};
  for (int i = 0; i < kLayers; ++i) {
    vck_conv1d_args a{};
    a.x = in;
    a.x_bstride = (long long)W.cin[i] * T;
    a.y = outs[i & 1];
    a.y_bstride = (long long)W.cout[i] * T;
    a.wp = W.wp[i];
    a.bias = W.b[i];
    a.out_scale = 1.0f;
    a.B = 1;
    a.cin = W.cin[i];
    a.cout = W.cout[i];
    a.lin = T;
    a.lout = T;
    a.K = W.K[i];
    a.dil = 1;
    a.pad = (W.K[i] - 1) / 2;
    a.pre = i == 0 ? VCK_PRE_NONE : VCK_PRE_LEAKY;  // LeakyReLU(0.01) after every conv but the last
    a.slope = 0.01f;
    if (vck_conv1d(&a, (void*)I.st) != 0) {
      *err = "perth conv failed";
      return false;
    }
    in = outs[i & 1];
  }
  std::vector<float> res((size_t)SB * T);
  hipMemcpyAsync(res.data(), in, res.size() * 4, hipMemcpyDeviceToHost, I.st);
  if (hipStreamSynchronize(I.st) != hipSuccess) {
    *err = "perth stream";
    return false;
  }
  for (int k = 0; k < SB; ++k)
    for (int t = 0; t < T; ++t) {
      const float m = colsum[t] > thr ? 1.0f : 0.0f;
      norm[(size_t)k * T + t] = norm[(size_t)k * T + t] + res[(size_t)k * T + t] * m;
    }
  // iSTFT (centre): y has hop*(T-1) samples
  const int64_t N = (int64_t)kHop * (T - 1);
  std::vector<double> ola((size_t)N + kNFFT, 0.0), env((size_t)N + kNFFT, 0.0);
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < kBins; ++k) {
      const float db = norm[(size_t)k * T + t] * (float)(-min_db + 15.0) + (float)min_db;
      const float mag = std::pow(10.0f, std::min(db / 20.0f, 10.0f));
      const float ph = phase[(size_t)k * T + t];
      buf[k] = std::complex<double>((double)(mag * std::cos(ph)), (double)(mag * std::sin(ph)));
    }
    buf[0] = std::complex<double>(buf[0].real(), 0.0);
    buf[kNFFT / 2] = std::complex<double>(buf[kNFFT / 2].real(), 0.0);
    for (int k = 1; k < kNFFT / 2; ++k) buf[kNFFT - k] = std::conj(buf[k]);
    I.fft.run(buf.data(), +1);
    for (int m = 0; m < kNFFT; ++m) {
      const int64_t p = (int64_t)t * kHop + m - kNFFT / 2;  // position in the un-padded signal
      if (p < 0 || p >= N) continue;
      const double w = W.window[m];
      ola[p] += buf[m].real() / kNFFT * w;
      env[p] += w * w;
    }
  }
  std::vector<float> y((size_t)N);
  for (int64_t n = 0; n < N; ++n) y[n] = env[n] > 1e-11 ? (float)(ola[n] / env[n]) : 0.f;
  return resample(y, (double)kSR, 24000.0, wav, err);
}

}  // namespace tth
