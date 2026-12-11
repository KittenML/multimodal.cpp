#include "mimi.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../../../../kernels/cpu/kyutai/gemm_nt_f32_avx2.h"

namespace mm_kyutai {

namespace vk = mm_kyutai_cpu;

namespace {
constexpr int64_t kD = 512, kH = 8, kHD = 64, kCap = 250, kFF = 2048, kLayers = 8, kCb = 256;

const float* f32_of(const SafeTensors& st, const std::string& name, std::vector<int64_t> shape) {
  const auto& t = st.get(name);
  if (t.shape != shape) throw std::runtime_error("mimi: unexpected shape for " + name);
  return t.f32();
}

inline float elu(float x) { return x > 0.f ? x : std::expm1(x); }
}  // namespace

Mimi::Mimi(const SafeTensors& w, const SafeTensors& aux, Pool* pool, int64_t max_slots, int64_t n_q)
    : pool_(pool), max_slots_(max_slots), n_q_(n_q) {
  for (int64_t i = 0; i < n_q_; ++i) codebooks_.push_back(f32_of(aux, "mimi.codebook." + std::to_string(i), {2048, kCb}));
  proj_first_ = f32_of(w, "quantizer.rvq_first.output_proj.weight", {kD, kCb, 1});
  proj_rest_ = f32_of(w, "quantizer.rvq_rest.output_proj.weight", {kD, kCb, 1});
  up_w_ = f32_of(w, "upsample.convtr.convtr.convtr.weight", {kD, 1, 4});
  for (int64_t l = 0; l < kLayers; ++l) {
    const std::string p = "decoder_transformer.transformer.layers." + std::to_string(l) + ".";
    TLayer t;
    t.ln1w = f32_of(w, p + "norm1.weight", {kD});
    t.ln1b = f32_of(w, p + "norm1.bias", {kD});
    t.ln2w = f32_of(w, p + "norm2.weight", {kD});
    t.ln2b = f32_of(w, p + "norm2.bias", {kD});
    t.ls1 = f32_of(w, p + "layer_scale_1.scale", {kD});
    t.ls2 = f32_of(w, p + "layer_scale_2.scale", {kD});
    t.in_proj = f32_of(w, p + "self_attn.in_proj_weight", {3 * kD, kD});
    t.out_proj = f32_of(w, p + "self_attn.out_proj.weight", {kD, kD});
    t.lin1 = f32_of(w, p + "linear1.weight", {kFF, kD});
    t.lin2 = f32_of(w, p + "linear2.weight", {kD, kFF});
    tl_.push_back(std::move(t));
  }
  auto mkconv = [&](Conv& c, const std::string& p, int64_t cin, int64_t cout, int64_t k, int64_t dil) {
    const float* W = f32_of(w, p + ".conv.conv.weight", {cout, cin, k});
    c.b = f32_of(w, p + ".conv.conv.bias", {cout});
    c.cin = cin; c.cout = cout; c.k = k; c.dil = dil; c.tp = (k - 1) * dil;
    c.a.resize(static_cast<size_t>(cout * k * cin));  // [cout][kk][ci]: im2col rows are k contiguous input frames
    for (int64_t co = 0; co < cout; ++co)
      for (int64_t ci = 0; ci < cin; ++ci)
        for (int64_t kk = 0; kk < k; ++kk) c.a[(co * k + kk) * cin + ci] = W[(co * cin + ci) * k + kk];
  };
  auto mkconvtr = [&](ConvTr& c, const std::string& p, int64_t cin, int64_t cout, int64_t k, int64_t s) {
    const float* W = f32_of(w, p + ".convtr.convtr.weight", {cin, cout, k});
    c.b = f32_of(w, p + ".convtr.convtr.bias", {cout});
    c.cin = cin; c.cout = cout; c.k = k; c.s = s;
    c.a.resize(static_cast<size_t>(cout * k * cin));
    for (int64_t ci = 0; ci < cin; ++ci)
      for (int64_t co = 0; co < cout; ++co)
        for (int64_t kk = 0; kk < k; ++kk) c.a[(co * k + kk) * cin + ci] = W[(ci * cout + co) * k + kk];
  };
  // SEANet decoder: model.0 conv(512->1024,k7); [ELU, convtr, resblock] x 4 at indices 2/3, 5/6, 8/9, 11/12; ELU;
  // model.14 conv(64->1, k3)
  mkconv(conv0_, "decoder.model.0", kD, 1024, 7, 1);
  const int64_t ratios[4] = {8, 6, 5, 4};
  int64_t ch = 1024;
  for (int i = 0; i < 4; ++i) {
    const int64_t ti = 2 + 3 * i, ri = 3 + 3 * i;
    mkconvtr(tr_[i], "decoder.model." + std::to_string(ti), ch, ch / 2, 2 * ratios[i], ratios[i]);
    ch /= 2;
    mkconv(res_a_[i], "decoder.model." + std::to_string(ri) + ".block.1", ch, ch / 2, 3, 1);
    mkconv(res_b_[i], "decoder.model." + std::to_string(ri) + ".block.3", ch / 2, ch, 1, 1);
  }
  mkconv(convf_, "decoder.model.14", 64, 1, 3, 1);

  // state
  up_partial_.assign(static_cast<size_t>(max_slots_ * kD * 2), 0.f);
  for (auto& t : tl_) {
    t.kc.assign(static_cast<size_t>(max_slots_ * kCap * kD), 0.f);
    t.vc.assign(static_cast<size_t>(max_slots_ * kCap * kD), 0.f);
  }
  t_offset_.assign(max_slots_, 0);
  auto prev_alloc = [&](Conv& c) { c.prev.assign(static_cast<size_t>(max_slots_ * c.cin * c.tp), 0.f); };
  auto part_alloc = [&](ConvTr& c) { c.partial.assign(static_cast<size_t>(max_slots_ * c.cout * (c.k - c.s)), 0.f); };
  prev_alloc(conv0_);
  prev_alloc(convf_);
  for (int i = 0; i < 4; ++i) {
    part_alloc(tr_[i]);
    prev_alloc(res_a_[i]);
    prev_alloc(res_b_[i]);
  }
  prof_on_ = std::getenv("MM_MIMI_PROF") != nullptr;
  rope_freq_.resize(kHD / 2);
  const float c = static_cast<float>(-std::log(10000.0) * 2.0 / static_cast<double>(kHD));
  for (int64_t i = 0; i < kHD / 2; ++i) rope_freq_[i] = std::exp(static_cast<float>(i) * c);
}

Mimi::~Mimi() {
  if (!prof_on_ || !prof_calls_) return;
  const char* names[12] = {"rvq", "upsample", "transformer", "conv0", "tr0+res0", "tr1+res1", "tr2+res2", "tr3+res3", "final", "", "", ""};
  std::fprintf(stderr, "MM_MIMI_PROF calls=%lld", (long long)prof_calls_);
  for (int i = 0; i < 9; ++i) std::fprintf(stderr, " %s=%.2fms", names[i], prof_[i] / 1e6 / prof_calls_);
  std::fprintf(stderr, "\n");
}

void Mimi::reset_slot(int64_t s) {
  std::fill(up_partial_.begin() + s * kD * 2, up_partial_.begin() + (s + 1) * kD * 2, 0.f);
  t_offset_[s] = 0;  // ring entries of older positions are masked out by position (pos_k < 0 never read)
  auto zp = [&](Conv& c) {
    std::fill(c.prev.begin() + s * c.cin * c.tp, c.prev.begin() + (s + 1) * c.cin * c.tp, 0.f);
  };
  auto zt = [&](ConvTr& c) {
    const int64_t pt = c.k - c.s;
    std::fill(c.partial.begin() + s * c.cout * pt, c.partial.begin() + (s + 1) * c.cout * pt, 0.f);
  };
  zp(conv0_);
  zp(convf_);
  for (int i = 0; i < 4; ++i) {
    zt(tr_[i]);
    zp(res_a_[i]);
    zp(res_b_[i]);
  }
}

// Y[N][M] = X[N][K] . W[M][K]^T. Threads split M (weight rows) when there are enough, else N (activation rows);
// either way each output is computed whole by one thread with the same instruction sequence.
void Mimi::gemm(const float* W, int64_t M, int64_t K, const float* X, int64_t N, float* Y) {
  pool_->run([&](int tid, int nt) {
    if (M >= 8 * nt) {
      int64_t m0, m1;
      split(M, tid, nt, 4, m0, m1);
      if (m0 < m1) vk::nt::gemm_nt_range(W, K, X, K, Y, M, m0, m1, 0, N);
    } else {
      int64_t n0, n1;
      split(N, tid, nt, 2, n0, n1);
      if (n0 < n1) vk::nt::gemm_nt_range(W, K, X, K, Y, M, 0, M, n0, n1);
    }
  });
}

// x: [n*T][cin] token-major -> y: [n*T][cout]. im2col row j = (r, t) is k frames of [prev | x] (dilated).
void Mimi::conv_fwd(Conv& c, const float* x, int64_t T, const int64_t* slots, int64_t n, float* y) {
  const int64_t cin = c.cin, k = c.k, tp = c.tp, N = n * T, KK = k * cin;
  const float* X = x;
  if (k > 1) {
    s_col_.resize(static_cast<size_t>(N * KK));
    for (int64_t r = 0; r < n; ++r) {
      const float* pv = c.prev.data() + slots[r] * tp * cin;
      for (int64_t t = 0; t < T; ++t) {
        float* dst = s_col_.data() + (r * T + t) * KK;
        for (int64_t kk = 0; kk < k; ++kk) {
          const int64_t u = t + kk * c.dil;  // frame index into [prev (tp) | x (T)]
          const float* src = u < tp ? pv + u * cin : x + (r * T + u - tp) * cin;
          std::memcpy(dst + kk * cin, src, cin * sizeof(float));
        }
      }
    }
    X = s_col_.data();
  }
  gemm(c.a.data(), c.cout, KK, X, N, y);
  for (int64_t j = 0; j < N; ++j) {
    float* yr = y + j * c.cout;
    for (int64_t co = 0; co < c.cout; ++co) yr[co] += c.b[co];
  }
  if (tp > 0) {  // previous <- last tp frames of [prev | x]
    std::vector<float> tmp(static_cast<size_t>(tp * cin));
    for (int64_t r = 0; r < n; ++r) {
      float* pv = c.prev.data() + slots[r] * tp * cin;
      for (int64_t i = 0; i < tp; ++i) {
        const int64_t q = T + i;
        const float* src = q < tp ? pv + q * cin : x + (r * T + q - tp) * cin;
        std::memcpy(tmp.data() + i * cin, src, cin * sizeof(float));
      }
      std::memcpy(pv, tmp.data(), tp * cin * sizeof(float));
    }
  }
}

// x: [n*T][cin] -> y: [n*T*s][cout]. cols[j][co*k + kk] = sum_ci W[ci][co][kk] x[j][ci]; overlap-add with stride s
// (t ascending), + bias, + the row's partial from the previous call; the last k-s frames (minus bias) become the
// new partial (moshi StreamingConvTranspose1d).
void Mimi::convtr_fwd(ConvTr& c, const float* x, int64_t T, const int64_t* slots, int64_t n, float* y) {
  const int64_t cout = c.cout, k = c.k, s = c.s, pt = k - s, N = n * T, Ts = T * s, L = Ts + pt, CK = cout * k;
  s_col_.resize(static_cast<size_t>(N * CK));
  gemm(c.a.data(), CK, c.cin, x, N, s_col_.data());
  std::vector<float> full(static_cast<size_t>(L * cout));
  for (int64_t r = 0; r < n; ++r) {
    std::fill(full.begin(), full.end(), 0.f);
    for (int64_t t = 0; t < T; ++t) {
      const float* cr = s_col_.data() + (r * T + t) * CK;
      for (int64_t kk = 0; kk < k; ++kk) {
        float* fp = full.data() + (t * s + kk) * cout;
        for (int64_t co = 0; co < cout; ++co) fp[co] += cr[co * k + kk];
      }
    }
    for (int64_t p = 0; p < L; ++p)
      for (int64_t co = 0; co < cout; ++co) full[p * cout + co] += c.b[co];
    float* part = c.partial.data() + slots[r] * pt * cout;
    for (int64_t i = 0; i < pt * cout; ++i) full[i] += part[i];
    for (int64_t p = 0; p < pt; ++p)
      for (int64_t co = 0; co < cout; ++co) part[p * cout + co] = full[(Ts + p) * cout + co] - c.b[co];
    std::memcpy(y + r * Ts * cout, full.data(), Ts * cout * sizeof(float));
  }
}

void Mimi::resblock(Conv& a, Conv& b, float* x, int64_t C, int64_t T, const int64_t* slots, int64_t n) {
  const int64_t N = n * T;
  s_c_.assign(x, x + C * N);
  elu_inplace(s_c_.data(), C * N);
  s_d_.resize(static_cast<size_t>((C / 2) * N));
  std::vector<float> e(s_c_);  // conv_fwd uses s_col_ only; keep the input separate from its output
  conv_fwd(a, e.data(), T, slots, n, s_d_.data());
  elu_inplace(s_d_.data(), (C / 2) * N);
  conv_fwd(b, s_d_.data(), T, slots, n, s_c_.data());
  for (int64_t i = 0; i < C * N; ++i) x[i] = x[i] + s_c_[i];
}

void Mimi::transformer(float* xt, const int64_t* slots, int64_t n) {
  const int64_t T = 2, N = n * T;
  std::vector<float> ht(N * kD), qt(N * 3 * kD), att(N * kD), oc(N * kD), f1(N * kFF);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
  for (auto& L : tl_) {
    for (int64_t j = 0; j < N; ++j) layer_norm(xt + j * kD, L.ln1w, L.ln1b, 1e-5f, kD, ht.data() + j * kD);
    gemm(L.in_proj, 3 * kD, kD, ht.data(), N, qt.data());
    // RoPE on q, k (interleaved pairs), then write k, v into the ring at their positions
    for (int64_t r = 0; r < n; ++r) {
      const int64_t sl = slots[r], off = t_offset_[sl];
      for (int64_t t = 0; t < T; ++t) {
        const int64_t j = r * T + t, pos = off + t;
        float* q = qt.data() + j * 3 * kD;
        float* k = q + kD;
        const float* v = q + 2 * kD;
        const float tf = static_cast<float>(off) + static_cast<float>(t);
        for (int64_t h = 0; h < kH; ++h)
          for (int64_t i = 0; i < kHD / 2; ++i) {
            const float ang = rope_freq_[i] * tf;
            const float cr = std::cos(ang), ci = std::sin(ang);
            float* qp = q + h * kHD + 2 * i;
            float* kp = k + h * kHD + 2 * i;
            const float qr = qp[0], qi = qp[1], kr = kp[0], ki = kp[1];
            qp[0] = qr * cr - qi * ci;
            qp[1] = qr * ci + qi * cr;
            kp[0] = kr * cr - ki * ci;
            kp[1] = kr * ci + ki * cr;
          }
        const int64_t ring = pos % kCap;
        std::memcpy(L.kc.data() + (sl * kCap + ring) * kD, k, kD * sizeof(float));
        std::memcpy(L.vc.data() + (sl * kCap + ring) * kD, v, kD * sizeof(float));
      }
    }
    par_blocks(*pool_, N * kH, [&](int64_t a0, int64_t a1) {
      std::vector<float> sc;
      std::vector<int32_t> idx;
      for (int64_t a = a0; a < a1; ++a) {
        const int64_t j = a / kH, h = a % kH, r = j / T, t = j % T, sl = slots[r];
        const int64_t pos = t_offset_[sl] + t, end = t_offset_[sl] + T;
        const int64_t lo = std::max<int64_t>({0, end - kCap, pos - kCap + 1});
        idx.clear();
        for (int64_t p = lo; p <= pos; ++p) idx.push_back(static_cast<int32_t>(p % kCap));
        attend(qt.data() + j * 3 * kD + h * kHD, L.kc.data() + sl * kCap * kD + h * kHD,
               L.vc.data() + sl * kCap * kD + h * kHD, kD, idx.data(), static_cast<int64_t>(idx.size()), kHD, scale,
               att.data() + j * kD + h * kHD, sc);
      }
    });
    gemm(L.out_proj, kD, kD, att.data(), N, oc.data());
    for (int64_t j = 0; j < N; ++j)
      for (int64_t c = 0; c < kD; ++c) xt[j * kD + c] = xt[j * kD + c] + L.ls1[c] * oc[j * kD + c];
    for (int64_t j = 0; j < N; ++j) layer_norm(xt + j * kD, L.ln2w, L.ln2b, 1e-5f, kD, ht.data() + j * kD);
    gemm(L.lin1, kFF, kD, ht.data(), N, f1.data());
    for (int64_t i = 0; i < kFF * N; ++i) f1[i] = gelu_erf(f1[i]);
    gemm(L.lin2, kD, kFF, f1.data(), N, oc.data());
    for (int64_t j = 0; j < N; ++j)
      for (int64_t c = 0; c < kD; ++c) xt[j * kD + c] = xt[j * kD + c] + L.ls2[c] * oc[j * kD + c];
  }
  for (int64_t r = 0; r < n; ++r) t_offset_[slots[r]] += T;
}

void Mimi::decode(const int64_t* codes, const int64_t* slots, int64_t n, float* pcm) {
  int64_t tp0 = now_ns();
  auto mark = [&](int i) { if (prof_on_) { const int64_t t = now_ns(); prof_[i] += t - tp0; tp0 = t; } };
  ++prof_calls_;
  // 1. RVQ decode (token-major [n][256]) and the two 1x1 output projections
  std::vector<float> q0(n * kCb), qr(n * kCb), lat(n * kD), tmp(n * kD);
  for (int64_t r = 0; r < n; ++r) {
    const int64_t* cr = codes + r * n_q_;
    for (int64_t q = 0; q < n_q_; ++q)
      if (cr[q] < 0 || cr[q] >= 2048) throw std::runtime_error("mimi: code out of range");
    std::memcpy(q0.data() + r * kCb, codebooks_[0] + cr[0] * kCb, kCb * sizeof(float));
    float* acc = qr.data() + r * kCb;
    std::memcpy(acc, codebooks_[1] + cr[1] * kCb, kCb * sizeof(float));
    for (int64_t q = 2; q < n_q_; ++q) {
      const float* e = codebooks_[q] + cr[q] * kCb;
      for (int64_t c = 0; c < kCb; ++c) acc[c] = acc[c] + e[c];
    }
  }
  gemm(proj_first_, kD, kCb, q0.data(), n, lat.data());
  gemm(proj_rest_, kD, kCb, qr.data(), n, tmp.data());
  for (int64_t i = 0; i < n * kD; ++i) lat[i] += tmp[i];
  mark(0);
  // 2. depthwise ConvTranspose upsample (k=4, s=2, no bias) with its streaming partial
  std::vector<float> x(2 * n * kD);
  for (int64_t r = 0; r < n; ++r) {
    float* p = up_partial_.data() + slots[r] * 2 * kD;
    for (int64_t c = 0; c < kD; ++c) {
      const float v = lat[r * kD + c];
      const float* w = up_w_ + c * 4;
      x[(r * 2 + 0) * kD + c] = v * w[0] + p[c];
      x[(r * 2 + 1) * kD + c] = v * w[1] + p[kD + c];
      p[c] = v * w[2];
      p[kD + c] = v * w[3];
    }
  }
  mark(1);
  // 3. decoder transformer
  transformer(x.data(), slots, n);
  mark(2);
  // 4. SEANet decoder
  int64_t T = 2;
  s_a_.resize(static_cast<size_t>(n * T * 1024));
  conv_fwd(conv0_, x.data(), T, slots, n, s_a_.data());
  mark(3);
  int64_t ch = 1024;
  for (int i = 0; i < 4; ++i) {
    elu_inplace(s_a_.data(), static_cast<int64_t>(s_a_.size()));
    const int64_t To = T * tr_[i].s;
    s_b_.resize(static_cast<size_t>(n * To * (ch / 2)));
    convtr_fwd(tr_[i], s_a_.data(), T, slots, n, s_b_.data());
    ch /= 2;
    T = To;
    resblock(res_a_[i], res_b_[i], s_b_.data(), ch, T, slots, n);
    s_a_.swap(s_b_);
    mark(4 + i);
  }
  elu_inplace(s_a_.data(), static_cast<int64_t>(s_a_.size()));
  conv_fwd(convf_, s_a_.data(), T, slots, n, pcm);  // [n*1920][1] == [n][1920]
  mark(8);
}

}  // namespace mm_kyutai
