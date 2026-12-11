#include "hift.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vc::turbo_cpu {

void Hift::load(const Pack& pk) {
  const Json& m = pk.meta("hift");
  nk_ = m.i("num_kernels", 3);
  n_fft_ = m.i("n_fft", 16);
  hop_ = m.i("hop", 4);
  up_ = m.i("f0_upsample", 480);
  harm_ = m.i("harmonic_num", 8);
  lrelu_ = static_cast<float>(m.num("lrelu_slope", 0.1));
  limit_ = static_cast<float>(m.num("audio_limit", 0.99));
  sine_amp_ = static_cast<float>(m.num("sine_amp", 0.1));
  noise_std_ = static_cast<float>(m.num("noise_std", 0.003));
  vthr_ = static_cast<float>(m.num("voiced_threshold", 10));
  sr_ = static_cast<float>(m.num("sampling_rate", 24000));
  const int n_ups = m.i("n_ups", 3), n_res = m.i("n_res_per_block", 3);
  for (int i = 0; pk.find("hift.f0.c" + std::to_string(i) + "_w"); ++i) f0c_.push_back(make_conv(pk, "hift.f0.c" + std::to_string(i)));
  const Tensor& cw = pk.need("hift.f0.cls_w", "F32");
  f0_cls_w_.assign(cw.f32(), cw.f32() + cw.numel());
  f0_cls_b_ = pk.need("hift.f0.cls_b", "F32", 1).f32()[0];
  const Tensor& sw = pk.need("hift.src.lin_w", "F32", harm_ + 1);
  src_w_.assign(sw.f32(), sw.f32() + sw.numel());
  src_b_ = pk.need("hift.src.lin_b", "F32", 1).f32()[0];
  pre_ = make_conv(pk, "hift.pre");
  post_ = make_conv(pk, "hift.post");
  for (int i = 0; i < n_ups; ++i) {
    const std::string p = "hift.up" + std::to_string(i);
    const Tensor& g = pk.need(p + "_g", "I32", 6);
    Up u;
    u.K = g.i32()[0]; u.Ci = g.i32()[1]; u.Co = g.i32()[2]; u.stride = g.i32()[3]; u.pad = g.i32()[4];
    u.lin = make_lin(pk, p + "_w");
    const Tensor& b = pk.need(p + "_b", "F32", u.Co);
    u.bias.assign(b.f32(), b.f32() + u.Co);
    ups_.push_back(std::move(u));
    sdowns_.push_back(make_conv(pk, "hift.sd" + std::to_string(i)));
  }
  auto rb = [&](const std::string& p) {
    std::vector<RB> v;
    for (int j = 0; j < n_res; ++j) {
      const std::string q = p + "." + std::to_string(j);
      RB x;
      x.c1 = make_conv(pk, q + ".c1");
      x.c2 = make_conv(pk, q + ".c2");
      x.a1 = pk.need(q + ".a1", "F32", x.c1.Ci).f32();
      x.i1 = pk.need(q + ".i1", "F32", x.c1.Ci).f32();
      x.a2 = pk.need(q + ".a2", "F32", x.c2.Ci).f32();
      x.i2 = pk.need(q + ".i2", "F32", x.c2.Ci).f32();
      v.push_back(std::move(x));
    }
    return v;
  };
  for (int i = 0; i < n_ups; ++i) srbs_.push_back(rb("hift.srb" + std::to_string(i)));
  for (int i = 0; i < n_ups * nk_; ++i) rbs_.push_back(rb("hift.rb" + std::to_string(i)));
  const Tensor& w = pk.need("hift.stft_window", "F32", n_fft_);
  window_.assign(w.f32(), w.f32() + n_fft_);
  const Tensor& tf = pk.need("s3.trim_fade", "F32");
  trim_fade_.assign(tf.f32(), tf.f32() + tf.numel());
}

void Hift::conv(vcr* r, const Conv& c, const float* X, int T, float* Y, const float* R) {
  Buf xp(static_cast<size_t>(T + 2 * c.pad) * c.Ci);
  std::memset(xp.data(), 0, sizeof(float) * c.pad * c.Ci);
  std::memcpy(xp.data() + static_cast<size_t>(c.pad) * c.Ci, X, sizeof(float) * T * c.Ci);
  std::memset(xp.data() + static_cast<size_t>(c.pad + T) * c.Ci, 0, sizeof(float) * c.pad * c.Ci);
  vcr_conv1d(r, c.lin.get(), xp.data(), conv_out_len(c, T), c.Ci, c.K, c.dil, c.stride, Y, c.Co, R);
}

// x -> sum over pairs: x = conv2(snake2(conv1(snake1(x)))) + x
void Hift::resblock(vcr* r, std::vector<RB>& rb, const float* xin, int T, int C, float* out) {
  std::memcpy(out, xin, sizeof(float) * T * C);
  Buf xp, xt(static_cast<size_t>(T) * C);
  for (auto& b : rb) {
    xp.resize(static_cast<size_t>(T + 2 * b.c1.pad) * C);
    std::memset(xp.data(), 0, sizeof(float) * b.c1.pad * C);
    std::memset(xp.data() + static_cast<size_t>(b.c1.pad + T) * C, 0, sizeof(float) * b.c1.pad * C);
    vcr_snake(r, out, T, C, C, b.a1, b.i1, xp.data() + static_cast<size_t>(b.c1.pad) * C, C);
    vcr_conv1d(r, b.c1.lin.get(), xp.data(), T, C, b.c1.K, b.c1.dil, 1, xt.data(), C, nullptr);
    xp.resize(static_cast<size_t>(T + 2 * b.c2.pad) * C);
    std::memset(xp.data(), 0, sizeof(float) * b.c2.pad * C);
    std::memset(xp.data() + static_cast<size_t>(b.c2.pad + T) * C, 0, sizeof(float) * b.c2.pad * C);
    vcr_snake(r, xt.data(), T, C, C, b.a2, b.i2, xp.data() + static_cast<size_t>(b.c2.pad) * C, C);
    vcr_conv1d(r, b.c2.lin.get(), xp.data(), T, C, b.c2.K, b.c2.dil, 1, out, C, out);
  }
}

void Hift::infer(vcr* r, const float* mel, int T, Rng* rng, std::vector<float>* wav, const float* src_in,
                 bool det_source, std::vector<float>* f0_out, std::vector<float>* src_out, std::vector<float>* raw_out) {
  const int nf = n_fft_ / 2 + 1;
  Buf X(static_cast<size_t>(T) * 80);
  for (int c = 0; c < 80; ++c)
    for (int t = 0; t < T; ++t) X[static_cast<size_t>(t) * 80 + c] = mel[static_cast<size_t>(c) * T + t];
  const int L = T * up_;
  std::vector<float> src(L);
  if (src_in) {
    std::memcpy(src.data(), src_in, sizeof(float) * L);
  } else {
    // F0 predictor: 5 x (conv k3 p1 -> ELU), classifier, abs
    Buf a(static_cast<size_t>(T) * f0c_[0].Co), b(static_cast<size_t>(T) * f0c_[0].Co);
    const float* in = X.data();
    for (size_t i = 0; i < f0c_.size(); ++i) {
      conv(r, f0c_[i], in, T, a.data());
      const size_t n = static_cast<size_t>(T) * f0c_[i].Co;
      for (size_t k = 0; k < n; ++k) a[k] = a[k] > 0.0f ? a[k] : std::expm1(a[k]);
      std::swap(a, b);
      in = b.data();
    }
    const int C = f0c_.back().Co;
    std::vector<float> f0(T);
    for (int t = 0; t < T; ++t) {
      float acc = 0.0f;
      const float* x = in + static_cast<size_t>(t) * C;
      for (int c = 0; c < C; ++c) acc += x[c] * f0_cls_w_[c];
      f0[t] = std::fabs(acc + f0_cls_b_);
    }
    if (f0_out) *f0_out = f0;
    // SineGen. cumsum in double as torch's CPU cumsum accumulator (sequential, cheap), then the per-sample sines,
    // noise and tanh merge in parallel. Noise is drawn by index from a counter-based stream (thread-invariant).
    const int H = harm_ + 1;
    std::vector<float> phase(H, 0.0f);
    if (!det_source)
      for (int i = 1; i < H; ++i) phase[i] = static_cast<float>(-M_PI + 2.0 * M_PI * rng->uniform());
    const Rng noise_rng = det_source ? Rng(0, 0) : Rng(rng->next(), 7);
    std::vector<float> cf(static_cast<size_t>(H) * L);
    {
      std::vector<double> cum(H, 0.0);
      for (int n = 0; n < L; ++n) {
        const float f = f0[n / up_];
        for (int i = 0; i < H; ++i) {
          cum[i] += f * static_cast<float>(i + 1) / sr_;
          cf[static_cast<size_t>(i) * L + n] = static_cast<float>(cum[i]);
        }
      }
    }
    const float two_pi = static_cast<float>(2.0 * M_PI);
    struct SG { const float* cf; const std::vector<float>* f0; const float* phase; const Rng* nr; float* src;
                const float* w; float b, vthr, nstd, amp, two_pi; int H, L, up; bool det; } sg{
        cf.data(), &f0, phase.data(), &noise_rng, src.data(), src_w_.data(), src_b_, vthr_, noise_std_, sine_amp_, two_pi,
        H, L, up_, det_source};
    const int chunk = 4096, nchunks = (L + chunk - 1) / chunk;
    vcr_parallel_for(r, nchunks, [](void* c, int b, int e, int) {
      const SG& g = *static_cast<SG*>(c);
      for (int ch = b; ch < e; ++ch)
        for (int n = ch * chunk; n < std::min(g.L, (ch + 1) * chunk); ++n) {
          const float f = (*g.f0)[n / g.up];
          const float uvf = f > g.vthr ? 1.0f : 0.0f;
          const float namp = uvf * g.nstd + (1.0f - uvf) * g.amp / 3.0f;
          float acc = 0.0f;
          for (int i = 0; i < g.H; ++i) {
            const float th = g.two_pi * std::fmod(g.cf[static_cast<size_t>(i) * g.L + n], 1.0f);
            float sw = g.amp * std::sin(th + g.phase[i]);
            sw = sw * uvf + (g.det ? 0.0f : namp * g.nr->normal_at(static_cast<uint64_t>(i) * g.L + n));
            acc += sw * g.w[i];
          }
          g.src[n] = std::tanh(acc + g.b);
        }
    }, &sg);
  }
  if (src_out) *src_out = src;
  // STFT of the source (center, reflect pad n_fft/2, periodic Hann), real|imag channels -> S [Ts][2*nf]
  const int pad = n_fft_ / 2, Ts = 1 + L / hop_;
  std::vector<float> xpad(L + 2 * pad);
  for (int j = 0; j < L + 2 * pad; ++j) {
    int s = j - pad;
    if (s < 0) s = -s;
    if (s >= L) s = 2 * (L - 1) - s;
    xpad[j] = src[s];
  }
  std::vector<float> cs(static_cast<size_t>(nf) * n_fft_), sn(static_cast<size_t>(nf) * n_fft_);
  for (int k = 0; k < nf; ++k)
    for (int n = 0; n < n_fft_; ++n) {
      const double a = 2.0 * M_PI * k * n / n_fft_;
      cs[static_cast<size_t>(k) * n_fft_ + n] = static_cast<float>(std::cos(a));
      sn[static_cast<size_t>(k) * n_fft_ + n] = static_cast<float>(std::sin(a));
    }
  Buf S(static_cast<size_t>(Ts) * 2 * nf);
  struct ST { const float* xpad; const float* win; const float* cs; const float* sn; float* S; int nf, nfft, hop; } st{
      xpad.data(), window_.data(), cs.data(), sn.data(), S.data(), nf, n_fft_, hop_};
  vcr_parallel_for(r, Ts, [](void* c, int b, int e, int) {
    const ST& g = *static_cast<ST*>(c);
    for (int f = b; f < e; ++f) {
      float fr[64];
      for (int n = 0; n < g.nfft; ++n) fr[n] = g.xpad[f * g.hop + n] * g.win[n];
      for (int k = 0; k < g.nf; ++k) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < g.nfft; ++n) {
          re += fr[n] * g.cs[static_cast<size_t>(k) * g.nfft + n];
          im -= fr[n] * g.sn[static_cast<size_t>(k) * g.nfft + n];
        }
        g.S[static_cast<size_t>(f) * 2 * g.nf + k] = re;
        g.S[static_cast<size_t>(f) * 2 * g.nf + g.nf + k] = im;
      }
    }
  }, &st);
  // decode
  int Tc = conv_out_len(pre_, T);
  int C = pre_.Co;
  Buf y(static_cast<size_t>(Tc) * C);
  conv(r, pre_, X.data(), T, y.data());
  for (size_t i = 0; i < ups_.size(); ++i) {
    Up& u = ups_[i];
    vcr_leaky(r, y.data(), Tc, C, C, lrelu_, y.data(), C);
    Buf z(static_cast<size_t>(Tc) * u.Co * u.K);
    vcr_linear(r, u.lin.get(), y.data(), Tc, C, z.data(), u.Co * u.K, nullptr, 0);
    int To = (Tc - 1) * u.stride - 2 * u.pad + u.K;
    const bool last = i + 1 == ups_.size();
    Buf yo(static_cast<size_t>(To + (last ? 1 : 0)) * u.Co);
    vcr_col2im_t(r, z.data(), Tc, u.Co, u.K, u.stride, u.pad, u.bias.data(), yo.data() + (last ? u.Co : 0), To);
    if (last) {  // ReflectionPad1d((1, 0))
      std::memcpy(yo.data(), yo.data() + 2 * static_cast<size_t>(u.Co), sizeof(float) * u.Co);
      ++To;
    }
    Tc = To;
    C = u.Co;
    const Conv& sd = sdowns_[i];
    const int Tsd = conv_out_len(sd, Ts);
    if (Tsd != Tc) throw std::runtime_error("hift: source/branch length mismatch");
    Buf si(static_cast<size_t>(Tsd) * C), si2(static_cast<size_t>(Tsd) * C);
    conv(r, sd, S.data(), Ts, si.data());
    resblock(r, srbs_[i], si.data(), Tsd, C, si2.data());
    for (size_t k = 0; k < static_cast<size_t>(Tc) * C; ++k) yo[k] = yo[k] + si2[k];
    Buf xs(static_cast<size_t>(Tc) * C), tmp(static_cast<size_t>(Tc) * C);
    for (int j = 0; j < nk_; ++j) {
      resblock(r, rbs_[i * nk_ + j], yo.data(), Tc, C, j == 0 ? xs.data() : tmp.data());
      if (j > 0)
        for (size_t k = 0; k < static_cast<size_t>(Tc) * C; ++k) xs[k] = xs[k] + tmp[k];
    }
    const float nkf = static_cast<float>(nk_);
    for (size_t k = 0; k < static_cast<size_t>(Tc) * C; ++k) xs[k] = xs[k] / nkf;
    y = std::move(xs);
  }
  vcr_leaky(r, y.data(), Tc, C, C, 0.01f, y.data(), C);
  const int To = conv_out_len(post_, Tc);
  Buf o(static_cast<size_t>(To) * post_.Co);
  conv(r, post_, y.data(), Tc, o.data());
  // iSTFT (center): irfft of each frame, window, overlap-add, divide by the window-square envelope, trim n_fft/2
  const int Lw = hop_ * (To - 1);
  const int Lfull = n_fft_ + hop_ * (To - 1);
  std::vector<float> frames(static_cast<size_t>(To) * n_fft_);
  struct IS { const float* o; int Co, nf, nfft; const float* cs; const float* sn; const float* win; float* fr; } is{
      o.data(), post_.Co, nf, n_fft_, cs.data(), sn.data(), window_.data(), frames.data()};
  vcr_parallel_for(r, To, [](void* c, int b, int e, int) {
    const IS& g = *static_cast<IS*>(c);
    for (int f = b; f < e; ++f) {
      const float* of = g.o + static_cast<size_t>(f) * g.Co;
      float re[64], im[64];
      for (int k = 0; k < g.nf; ++k) {
        const float mag = std::min(std::exp(of[k]), 100.0f);
        const float ph = std::sin(of[g.nf + k]);
        re[k] = mag * std::cos(ph);
        im[k] = mag * std::sin(ph);
      }
      for (int n = 0; n < g.nfft; ++n) {
        double acc = re[0] + ((n & 1) ? -1.0 : 1.0) * re[g.nf - 1];
        for (int k = 1; k < g.nf - 1; ++k)
          acc += 2.0 * (static_cast<double>(re[k]) * g.cs[static_cast<size_t>(k) * g.nfft + n] -
                        static_cast<double>(im[k]) * g.sn[static_cast<size_t>(k) * g.nfft + n]);
        g.fr[static_cast<size_t>(f) * g.nfft + n] = static_cast<float>(acc / g.nfft) * g.win[n];
      }
    }
  }, &is);
  std::vector<double> ola(Lfull, 0.0), env(Lfull, 0.0);
  for (int f = 0; f < To; ++f)
    for (int n = 0; n < n_fft_; ++n) {
      ola[f * hop_ + n] += frames[static_cast<size_t>(f) * n_fft_ + n];
      env[f * hop_ + n] += static_cast<double>(window_[n]) * window_[n];
    }
  std::vector<float> w(Lw);
  for (int i = 0; i < Lw; ++i) {
    const int j = i + pad;
    float v = env[j] > 1e-11 ? static_cast<float>(ola[j] / env[j]) : 0.0f;
    w[i] = std::max(-limit_, std::min(limit_, v));
  }
  if (raw_out) *raw_out = w;
  for (size_t i = 0; i < trim_fade_.size() && i < w.size(); ++i) w[i] = w[i] * trim_fade_[i];
  wav->swap(w);
}

}  // namespace vc::turbo_cpu
