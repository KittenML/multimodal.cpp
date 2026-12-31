#include "perth.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "../../core/include/vc/file_range.h"
#include "../../core/src/registry/json_lite.h"

namespace vc::ggml_tts {
namespace {

constexpr double kPi = 3.14159265358979323846;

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
void pfor(int n, int threads, F&& f) {
  threads = std::clamp(threads, 1, std::max(n, 1));
  if (threads == 1) {
    for (int i = 0; i < n; ++i) f(i);
    return;
  }
  std::vector<std::thread> team;
  for (int t = 0; t < threads; ++t)
    team.emplace_back([&, t] {
      for (int i = static_cast<int>(int64_t(n) * t / threads); i < int64_t(n) * (t + 1) / threads; ++i) f(i);
    });
  for (auto& th : team) th.join();
}

// Minimal GGUF (v2/v3) reader: string keys we need, plus F32/I32 tensors by name.
class Gguf {
 public:
  explicit Gguf(const std::string& path) : f_(path, std::ios::binary), weights_(path) {
    if (!f_) throw std::runtime_error("perth: cannot open " + path);
    char magic[4];
    read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("perth: not a GGUF file");
    const auto version = u32();
    if (version < 2 || version > 3) throw std::runtime_error("perth: unsupported GGUF version");
    const auto tensors = u64(), kvs = u64();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kvs; ++i) {
      const auto key = str();
      const auto type = u32();
      if (key == "general.alignment" && type == 4) alignment = u32();
      else if (key == "voicecpp.perth" && type == 8) strings_[key] = str();  // the name published GGUFs carry
      else skip(type);
    }
    for (uint64_t i = 0; i < tensors; ++i) {
      Info info;
      const auto name = str();
      const auto dims = u32();
      if (dims > 8) throw std::runtime_error("perth: bad tensor rank");
      info.n = 1;
      for (uint32_t d = 0; d < dims; ++d) info.n *= u64();
      info.type = u32();
      info.offset = u64();
      tensors_[name] = info;
    }
    const auto here = static_cast<uint64_t>(f_.tellg());
    data_ = (here + alignment - 1) / alignment * alignment;
  }
  const std::string* string(const std::string& key) const {
    const auto it = strings_.find(key);
    return it == strings_.end() ? nullptr : &it->second;
  }
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  template <class T>
  std::vector<T> tensor(const std::string& name, uint32_t type) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second.type != type) throw std::runtime_error("perth: missing or mistyped " + name);
    std::vector<T> out(it->second.n);
    const size_t bytes = out.size() * sizeof(T);
    if (weights_.read(data_ + it->second.offset, out.data(), bytes) != bytes)
      throw std::runtime_error("perth: truncated GGUF");
    return out;
  }

 private:
  struct Info {
    uint64_t n = 0, offset = 0;
    uint32_t type = 0;
  };
  std::ifstream f_;  // for the metadata
  vc::FileRange weights_;
  std::map<std::string, std::string> strings_;
  std::map<std::string, Info> tensors_;
  uint64_t data_ = 0;
  void read(void* p, size_t n) {
    if (!f_.read(static_cast<char*>(p), static_cast<std::streamsize>(n))) throw std::runtime_error("perth: truncated GGUF");
  }
  uint32_t u32() { uint32_t v; read(&v, 4); return v; }
  uint64_t u64() { uint64_t v; read(&v, 8); return v; }
  std::string str() {
    const auto n = u64();
    if (n > (1u << 30)) throw std::runtime_error("perth: bad GGUF string");
    std::string s(n, '\0');
    read(s.data(), n);
    return s;
  }
  static uint64_t scalar_size(uint32_t type) {
    switch (type) {
      case 0: case 1: case 7: return 1;
      case 2: case 3: return 2;
      case 4: case 5: case 6: return 4;
      case 10: case 11: case 12: return 8;
      default: throw std::runtime_error("perth: unknown GGUF value type");
    }
  }
  void skip(uint32_t type) {
    if (type == 8) {
      f_.seekg(static_cast<std::streamoff>(u64()), std::ios::cur);
    } else if (type == 9) {
      const auto inner = u32();
      const auto n = u64();
      if (inner == 8) {
        for (uint64_t i = 0; i < n; ++i) f_.seekg(static_cast<std::streamoff>(u64()), std::ios::cur);
      } else {
        f_.seekg(static_cast<std::streamoff>(n * scalar_size(inner)), std::ios::cur);
      }
    } else {
      f_.seekg(static_cast<std::streamoff>(scalar_size(type)), std::ios::cur);
    }
    if (!f_) throw std::runtime_error("perth: truncated GGUF metadata");
  }
};

}  // namespace

bool Perth::load(const std::string& path, std::string* error) {
  error->clear();
  try {
    Gguf g(path);
    const auto* meta_text = g.string("voicecpp.perth");
    if (!meta_text || !g.has("perth.c0_w")) return false;
    vc::json::Value m;
    std::string why;
    if (!vc::json::parse(*meta_text, &m, &why) || !m.is_object()) throw std::runtime_error("perth: bad metadata " + why);
    sr_ = static_cast<int>(m.number_or("sample_rate", 32000));
    n_fft_ = static_cast<int>(m.number_or("n_fft", 2048));
    hop_ = static_cast<int>(m.number_or("hop", 320));
    sub_ = static_cast<int>(m.number_or("subband", 128));
    mag_min_ = static_cast<float>(m.number_or("mag_min", 1e-9));
    headroom_ = static_cast<float>(m.number_or("headroom_db", 15));
    mask_p_ = static_cast<float>(m.number_or("mask_p", 0.05));
    slope_ = static_cast<float>(m.number_or("leaky_slope", 0.01));
    if (static_cast<int>(m.number_or("win", n_fft_)) != n_fft_) throw std::runtime_error("perth: win_length != n_fft");
    if (n_fft_ < 2 || (n_fft_ & (n_fft_ - 1))) throw std::runtime_error("perth: n_fft must be a power of two");
    const auto* acts = m.get("acts");
    for (int i = 0; g.has("perth.c" + std::to_string(i) + "_w"); ++i) {
      const auto p = "perth.c" + std::to_string(i);
      Conv c;
      const auto geom = g.tensor<int32_t>(p + "_g", 26);
      if (geom.size() != 6 || geom[3] != 1) throw std::runtime_error("perth: unsupported conv geometry " + p);
      c.K = geom[0]; c.Ci = geom[1]; c.Co = geom[2]; c.pad = geom[4]; c.dil = geom[5];
      c.w = g.tensor<float>(p + "_w", 0);
      c.b = g.tensor<float>(p + "_b", 0);
      if (c.w.size() != size_t(c.Co) * c.K * c.Ci || c.b.size() != size_t(c.Co)) throw std::runtime_error("perth: conv shape " + p);
      {  // [Co][K][Ci] -> [K][Ci][Co] so the inner loop runs over Co without a reduction (vectorises)
        std::vector<float> t(c.w.size());
        for (int co = 0; co < c.Co; ++co)
          for (int k = 0; k < c.K; ++k)
            for (int ci = 0; ci < c.Ci; ++ci)
              t[(size_t(k) * c.Ci + ci) * c.Co + co] = c.w[(size_t(co) * c.K + k) * c.Ci + ci];
        c.w.swap(t);
      }
      c.act = acts && acts->is_array() && i < static_cast<int>(acts->arr.size()) ? acts->arr[i].b : true;
      if (!convs_.empty() && convs_.back().Co != c.Ci) throw std::runtime_error("perth: conv chain " + p);
      convs_.push_back(std::move(c));
    }
    if (convs_.empty() || convs_.front().Ci != sub_ || convs_.back().Co != sub_) throw std::runtime_error("perth: conv shapes");
  } catch (const std::exception& e) {
    convs_.clear();
    *error = e.what();
    return false;
  }
  win_.resize(n_fft_);
  for (int n = 0; n < n_fft_; ++n) win_[n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * n / n_fft_));
  tw_re_.resize(n_fft_ / 2);
  tw_im_.resize(n_fft_ / 2);
  for (int k = 0; k < n_fft_ / 2; ++k) {
    tw_re_[k] = static_cast<float>(std::cos(2.0 * kPi * k / n_fft_));
    tw_im_[k] = static_cast<float>(-std::sin(2.0 * kPi * k / n_fft_));
  }
  int lg = 0;
  while ((1 << lg) < n_fft_) ++lg;
  rev_.resize(n_fft_);
  for (int i = 0; i < n_fft_; ++i) {
    int x = 0;
    for (int b = 0; b < lg; ++b) x |= ((i >> b) & 1) << (lg - 1 - b);
    rev_[i] = x;
  }
  return true;
}

// In-place radix-2 FFT; the inverse uses conjugate twiddles (no 1/N here).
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
  const double a = (up >= down ? 1.0 : static_cast<double>(up) / down) * rolloff;
  const int nh = static_cast<int>(std::ceil(zc / a));
  const double i0b = bessel_i0(beta);
  std::vector<std::vector<float>> taps(up, std::vector<float>(2 * nh));
  for (int p = 0; p < up; ++p) {
    const double frac = static_cast<double>(p) / up;
    for (int k = -nh + 1; k <= nh; ++k) {
      const double d = k - frac;
      const double u = d / (nh + 1);
      double h = 0.0;
      if (std::fabs(u) < 1.0) {
        const double sx = a * d;
        const double sinc = std::fabs(sx) < 1e-12 ? 1.0 : std::sin(kPi * sx) / (kPi * sx);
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

void Perth::apply(const std::vector<float>& in24, std::vector<float>* out24, int threads) const {
  const int L24 = static_cast<int>(in24.size());
  const int g = std::gcd(sr_, 24000);
  const int up = sr_ / g, down = 24000 / g;
  const int L32 = static_cast<int>((static_cast<int64_t>(L24) * up + down - 1) / down);
  if (L32 < 2) { *out24 = in24; return; }
  std::vector<float> x;
  resample(in24.data(), L24, up, down, L32, &x);
  const int nf = n_fft_ / 2 + 1, pad = n_fft_ / 2;
  const int F = 1 + L32 / hop_;
  std::vector<float> xpad(static_cast<size_t>(L32) + 2 * pad);
  for (int j = 0; j < L32 + 2 * pad; ++j) {  // reflect padding (centred STFT)
    int s = j - pad;
    if (s < 0) s = -s;
    if (s >= L32) s = 2 * (L32 - 1) - s;
    xpad[j] = x[std::clamp(s, 0, L32 - 1)];
  }
  std::vector<float> mag(static_cast<size_t>(F) * nf), ph(static_cast<size_t>(F) * nf);
  const float min_db = 20.0f * std::log10(mag_min_);
  const float scale = -min_db + headroom_;
  pfor(F, threads, [&](int f) {
    std::vector<float> re(n_fft_), im(n_fft_, 0.0f);
    for (int n = 0; n < n_fft_; ++n) re[n] = xpad[static_cast<size_t>(f) * hop_ + n] * win_[n];
    fft(re.data(), im.data(), false);
    for (int k = 0; k < nf; ++k) {
      const float amp = std::hypot(re[k], im[k]);
      const float db = 20.0f * std::log10(std::max(amp, mag_min_));
      mag[static_cast<size_t>(f) * nf + k] = (db - min_db) / scale;
      ph[static_cast<size_t>(f) * nf + k] = std::atan2(im[k], re[k]);
    }
  });
  std::vector<float> energy(F);
  float emax = -INFINITY;
  for (int f = 0; f < F; ++f) {
    float acc = 0.0f;
    for (int k = 0; k < nf; ++k) acc += mag[static_cast<size_t>(f) * nf + k];
    energy[f] = acc;
    emax = std::max(emax, acc);
  }
  const float thr = emax * mask_p_;
  // Encoder on the low subband, time-major [F][C]: y[f][co] = b[co] + sum_k sum_ci w[co][k][ci] * xp[f + k*dil][ci].
  std::vector<float> act(static_cast<size_t>(F) * sub_), next;
  for (int f = 0; f < F; ++f)
    std::memcpy(act.data() + static_cast<size_t>(f) * sub_, mag.data() + static_cast<size_t>(f) * nf, sizeof(float) * sub_);
  for (const auto& c : convs_) {
    std::vector<float> xp(static_cast<size_t>(F + 2 * c.pad) * c.Ci, 0.0f);
    std::memcpy(xp.data() + static_cast<size_t>(c.pad) * c.Ci, act.data(), sizeof(float) * F * c.Ci);
    next.assign(static_cast<size_t>(F) * c.Co, 0.0f);
    pfor(F, threads, [&](int f) {
      float* __restrict y = next.data() + static_cast<size_t>(f) * c.Co;
      std::memcpy(y, c.b.data(), sizeof(float) * c.Co);
      for (int k = 0; k < c.K; ++k) {
        const float* xr = xp.data() + static_cast<size_t>(f + k * c.dil) * c.Ci;
        for (int ci = 0; ci < c.Ci; ++ci) {
          const float xv = xr[ci];
          const float* __restrict wr = c.w.data() + (static_cast<size_t>(k) * c.Ci + ci) * c.Co;
          for (int co = 0; co < c.Co; ++co) y[co] += xv * wr[co];
        }
      }
      if (c.act)
        for (int co = 0; co < c.Co; ++co) y[co] = y[co] < 0.0f ? y[co] * slope_ : y[co];
    });
    std::swap(act, next);
  }
  for (int f = 0; f < F; ++f) {
    const float mk = energy[f] > thr ? 1.0f : 0.0f;
    for (int k = 0; k < sub_; ++k) mag[static_cast<size_t>(f) * nf + k] += act[static_cast<size_t>(f) * sub_ + k] * mk;
  }
  const int Lout = hop_ * (F - 1);
  const int Lfull = n_fft_ + hop_ * (F - 1);
  std::vector<float> frames(static_cast<size_t>(F) * n_fft_);
  pfor(F, threads, [&](int f) {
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

}  // namespace vc::ggml_tts
