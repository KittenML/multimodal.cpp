#include "flow.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace vc::turbo_cpu {
namespace {

constexpr int kD = 512;     // conformer width
constexpr int kH = 8;       // heads
constexpr int kMel = 80;
constexpr float kXscale = 22.627416997969522f;  // sqrt(512), as the reference's xscale (python float -> fp32)

template <class F>
void pfor(vcr* r, int n, F&& f) {
  struct Ctx { F* f; } ctx{&f};
  vcr_parallel_for(r, n, [](void* c, int b, int e, int) { auto* x = static_cast<Ctx*>(c); for (int i = b; i < e; ++i) (*x->f)(i); }, &ctx);
}

}  // namespace

void Flow::load(const Pack& pk) {
  const Json& mf = pk.meta("flow");
  const int n_enc = mf.i("n_enc", 6), n_up = mf.i("n_up", 4);
  const Tensor& emb = pk.need("flow.input_embedding", "F32");
  vocab_ = static_cast<int>(emb.shape[0]);
  if (emb.shape.size() != 2 || emb.shape[1] != kD) throw std::runtime_error("flow.input_embedding shape");
  emb_ = emb.f32();
  const Tensor& pt = pk.need("flow.prompt_token", "I32");
  prompt_tok_.assign(pt.i32(), pt.i32() + pt.numel());
  n_prompt_ = static_cast<int>(pt.numel());
  const Tensor& pf = pk.need("flow.prompt_feat", "F32");
  mel_len1_ = static_cast<int>(pf.shape[0]);
  if (pf.shape[1] != kMel) throw std::runtime_error("prompt_feat shape");
  prompt_feat_ = pf.f32();
  spks_ = pk.need("flow.spks", "F32", kMel).f32();
  const Tensor& pe = pk.need("enc.pe", "F32");
  pe_ = pe.f32();
  pe_rows_ = static_cast<int>(pe.shape[0]);
  proj_ = make_lin(pk, "flow.proj_w", "flow.proj_b");
  embed_lin_ = make_lin(pk, "enc.embed.lin_w", "enc.embed.lin_b");
  embed_ln_w_ = pk.need("enc.embed.ln_w", "F32", kD).f32();
  embed_ln_b_ = pk.need("enc.embed.ln_b", "F32", kD).f32();
  pre1_ = make_lin(pk, "enc.pre.c1_w", "enc.pre.c1_b");
  pre2_ = make_lin(pk, "enc.pre.c2_w", "enc.pre.c2_b");
  auto layer = [&](const std::string& p) {
    Layer L;
    L.nmha_w = pk.need(p + ".nmha_w", "F32", kD).f32();
    L.nmha_b = pk.need(p + ".nmha_b", "F32", kD).f32();
    L.nff_w = pk.need(p + ".nff_w", "F32", kD).f32();
    L.nff_b = pk.need(p + ".nff_b", "F32", kD).f32();
    L.pbu = pk.need(p + ".pbu", "F32", kD).f32();
    L.pbv = pk.need(p + ".pbv", "F32", kD).f32();
    L.qkv = make_lin(pk, p + ".qkv_w", p + ".qkv_b");
    L.pos = make_lin(pk, p + ".pos_w");
    L.out = make_lin(pk, p + ".out_w", p + ".out_b");
    L.w1 = make_lin(pk, p + ".w1_w", p + ".w1_b");
    L.w2 = make_lin(pk, p + ".w2_w", p + ".w2_b");
    return L;
  };
  for (int i = 0; i < n_enc; ++i) enc_.push_back(layer("enc.e" + std::to_string(i)));
  upconv_ = make_lin(pk, "enc.up.conv_w", "enc.up.conv_b");
  upembed_lin_ = make_lin(pk, "enc.upembed.lin_w", "enc.upembed.lin_b");
  upembed_ln_w_ = pk.need("enc.upembed.ln_w", "F32", kD).f32();
  upembed_ln_b_ = pk.need("enc.upembed.ln_b", "F32", kD).f32();
  for (int i = 0; i < n_up; ++i) up_.push_back(layer("enc.u" + std::to_string(i)));
  after_w_ = pk.need("enc.after_w", "F32", kD).f32();
  after_b_ = pk.need("enc.after_b", "F32", kD).f32();

  // estimator
  const Json& me = pk.meta("est");
  const int n_mid = me.i("n_mid", 12), n_t = me.i("n_t", 4);
  int tv_off = 0;
  auto res = [&](const std::string& p) {
    Res R;
    R.c1 = make_lin(pk, p + ".c1_w", p + ".c1_b");
    R.c2 = make_lin(pk, p + ".c2_w", p + ".c2_b");
    R.res = make_lin(pk, p + ".res_w", p + ".res_b");
    R.cout = vcr_lin_n(R.c1.get());
    R.cin = vcr_lin_k(R.res.get());
    R.ln1_w = pk.need(p + ".ln1_w", "F32", R.cout).f32();
    R.ln1_b = pk.need(p + ".ln1_b", "F32", R.cout).f32();
    R.ln2_w = pk.need(p + ".ln2_w", "F32", R.cout).f32();
    R.ln2_b = pk.need(p + ".ln2_b", "F32", R.cout).f32();
    R.tv_off = tv_off;
    tv_off += R.cout;
    return R;
  };
  auto tb = [&](const std::string& p) {
    TBlock B;
    const Tensor& n1 = pk.need(p + ".n1_w", "F32");
    const int64_t C = n1.numel();
    B.n1_w = n1.f32();
    B.n1_b = pk.need(p + ".n1_b", "F32", C).f32();
    B.n3_w = pk.need(p + ".n3_w", "F32", C).f32();
    B.n3_b = pk.need(p + ".n3_b", "F32", C).f32();
    B.qkv = make_lin(pk, p + ".qkv_w");
    B.out = make_lin(pk, p + ".out_w", p + ".out_b");
    B.ff1 = make_lin(pk, p + ".ff1_w", p + ".ff1_b");
    B.ff2 = make_lin(pk, p + ".ff2_w", p + ".ff2_b");
    return B;
  };
  down_res_ = res("est.down.res");
  for (int j = 0; j < n_t; ++j) down_t_.push_back(tb("est.down.t" + std::to_string(j)));
  ds_ = make_lin(pk, "est.down.ds_w", "est.down.ds_b");
  for (int m = 0; m < n_mid; ++m) {
    mid_res_.push_back(res("est.mid" + std::to_string(m) + ".res"));
    std::vector<TBlock> v;
    for (int j = 0; j < n_t; ++j) v.push_back(tb("est.mid" + std::to_string(m) + ".t" + std::to_string(j)));
    mid_t_.push_back(std::move(v));
  }
  up_res_ = res("est.up.res");
  for (int j = 0; j < n_t; ++j) up_t_.push_back(tb("est.up.t" + std::to_string(j)));
  us_ = make_lin(pk, "est.up.us_w", "est.up.us_b");
  final_c_ = make_lin(pk, "est.final.c_w", "est.final.c_b");
  final_ln_w_ = pk.need("est.final.ln_w", "F32").f32();
  final_ln_b_ = pk.need("est.final.ln_b", "F32").f32();
  est_proj_ = make_lin(pk, "est.proj_w", "est.proj_b");
  const Tensor& tv = pk.need("est.tv", "F32");
  tv_total_ = static_cast<int>(tv.numel() / 2);
  if (tv_total_ != tv_off) throw std::runtime_error("est.tv size does not match the resnet widths");
  tv_ = tv.f32();
}

// Causal conv (left pad k-1), weight packed [Co][k*C]: same bits as im2col_causal + GEMM.
void Flow::conv3(vcr* r, const vcr_lin* l, int k, const float* X, int T, int C, float* Y) {
  Buf xp(static_cast<size_t>(T + k - 1) * C);
  std::memset(xp.data(), 0, sizeof(float) * (k - 1) * C);
  std::memcpy(xp.data() + static_cast<size_t>(k - 1) * C, X, sizeof(float) * T * C);
  vcr_conv1d(r, l, xp.data(), T, C, k, 1, 1, Y, vcr_lin_n(l), nullptr);
}

void Flow::conformer(vcr* r, Layer& L, Buf& x, int T, const Buf& pos) {
  Buf y(static_cast<size_t>(T) * kD), qkv(static_cast<size_t>(T) * 3 * kD), pp(static_cast<size_t>(2 * T - 1) * kD),
      a(static_cast<size_t>(T) * kD), f(static_cast<size_t>(T) * 2048);
  vcr_layernorm_eps(r, x.data(), T, kD, L.nmha_w, L.nmha_b, 1e-12f, y.data());
  vcr_linear(r, L.qkv.get(), y.data(), T, kD, qkv.data(), 3 * kD, nullptr, 0);
  vcr_linear(r, L.pos.get(), pos.data(), 2 * T - 1, kD, pp.data(), kD, nullptr, 0);
  vcr_relpos_attention(r, qkv.data(), pp.data(), L.pbu, L.pbv, T, kH, a.data());
  vcr_linear(r, L.out.get(), a.data(), T, kD, x.data(), kD, x.data(), 0);
  vcr_layernorm_eps(r, x.data(), T, kD, L.nff_w, L.nff_b, 1e-12f, y.data());
  const int ff = vcr_lin_n(L.w1.get());
  f.resize(static_cast<size_t>(T) * ff);
  vcr_linear(r, L.w1.get(), y.data(), T, kD, f.data(), ff, nullptr, 3);
  vcr_linear(r, L.w2.get(), f.data(), T, ff, x.data(), kD, x.data(), 0);
}

void Flow::encoder(vcr* r, const int32_t* tok, int T, Buf* out) {
  if (2 * (2 * T) - 1 > pe_rows_) throw std::runtime_error("flow: input longer than the positional table");
  const int center = pe_rows_ / 2;
  Buf x(static_cast<size_t>(T) * kD), h(static_cast<size_t>(T) * kD);
  for (int t = 0; t < T; ++t) {
    const int id = tok[t];
    if (id < 0 || id >= vocab_) throw std::runtime_error("flow: token out of range");
    std::memcpy(x.data() + static_cast<size_t>(t) * kD, emb_ + static_cast<size_t>(id) * kD, sizeof(float) * kD);
  }
  // embed: Linear -> LayerNorm(1e-5) -> * xscale
  vcr_linear(r, embed_lin_.get(), x.data(), T, kD, h.data(), kD, nullptr, 0);
  vcr_layernorm_eps(r, h.data(), T, kD, embed_ln_w_, embed_ln_b_, 1e-5f, h.data());
  for (size_t i = 0; i < static_cast<size_t>(T) * kD; ++i) h[i] = h[i] * kXscale;
  Buf pos(static_cast<size_t>(2 * T - 1) * kD);
  std::memcpy(pos.data(), pe_ + static_cast<size_t>(center - T + 1) * kD, sizeof(float) * (2 * T - 1) * kD);
  // pre-lookahead: conv1 (k=4, right pad 3) -> leaky_relu -> left pad 2 -> conv2 (k=3) -> + input
  {
    Buf xp(static_cast<size_t>(T + 3) * kD), y1(static_cast<size_t>(T + 2) * kD);
    std::memcpy(xp.data(), h.data(), sizeof(float) * T * kD);
    std::memset(xp.data() + static_cast<size_t>(T) * kD, 0, sizeof(float) * 3 * kD);
    std::memset(y1.data(), 0, sizeof(float) * 2 * kD);
    vcr_conv1d(r, pre1_.get(), xp.data(), T, kD, 4, 1, 1, y1.data() + 2 * kD, kD, nullptr);
    vcr_leaky(r, y1.data() + 2 * kD, T, kD, kD, 0.01f, y1.data() + 2 * kD, kD);
    vcr_conv1d(r, pre2_.get(), y1.data(), T, kD, 3, 1, 1, h.data(), kD, h.data());
  }
  for (auto& L : enc_) conformer(r, L, h, T, pos);
  // up layer: nearest x2 -> left pad 4 -> conv k=5
  const int T2 = 2 * T;
  Buf up(static_cast<size_t>(T2 + 4) * kD), h2(static_cast<size_t>(T2) * kD), g(static_cast<size_t>(T2) * kD);
  std::memset(up.data(), 0, sizeof(float) * 4 * kD);
  for (int t = 0; t < T2; ++t)
    std::memcpy(up.data() + static_cast<size_t>(t + 4) * kD, h.data() + static_cast<size_t>(t / 2) * kD, sizeof(float) * kD);
  vcr_conv1d(r, upconv_.get(), up.data(), T2, kD, 5, 1, 1, h2.data(), kD, nullptr);
  vcr_linear(r, upembed_lin_.get(), h2.data(), T2, kD, g.data(), kD, nullptr, 0);
  vcr_layernorm_eps(r, g.data(), T2, kD, upembed_ln_w_, upembed_ln_b_, 1e-5f, g.data());
  for (size_t i = 0; i < static_cast<size_t>(T2) * kD; ++i) g[i] = g[i] * kXscale;
  Buf pos2(static_cast<size_t>(2 * T2 - 1) * kD);
  std::memcpy(pos2.data(), pe_ + static_cast<size_t>(center - T2 + 1) * kD, sizeof(float) * (2 * T2 - 1) * kD);
  for (auto& L : up_) conformer(r, L, g, T2, pos2);
  vcr_layernorm_eps(r, g.data(), T2, kD, after_w_, after_b_, 1e-5f, g.data());
  out->resize(static_cast<size_t>(T2) * kMel);
  vcr_linear(r, proj_.get(), g.data(), T2, kD, out->data(), kMel, nullptr, 0);
}

void Flow::resnet(vcr* r, Res& p, const float* X, int T, const float* tv, Buf* out) {
  Buf h(static_cast<size_t>(T) * p.cout);
  out->resize(static_cast<size_t>(T) * p.cout);
  conv3(r, p.c1.get(), 3, X, T, p.cin, h.data());
  vcr_layernorm(r, h.data(), T, p.cout, p.ln1_w, p.ln1_b, h.data(), 2, tv + p.tv_off);
  conv3(r, p.c2.get(), 3, h.data(), T, p.cout, out->data());
  vcr_layernorm(r, out->data(), T, p.cout, p.ln2_w, p.ln2_b, out->data(), 2, nullptr);
  vcr_linear(r, p.res.get(), X, T, p.cin, out->data(), p.cout, out->data(), 0);
}

namespace {
struct Prof { double ln = 0, qkv = 0, attn = 0, out = 0, ff = 0, res = 0; };
Prof g_prof;
inline double pclk() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

void Flow::tblock(vcr* r, TBlock& p, Buf& h, int T) {
  static const bool prof = std::getenv("MM_TURBO_PROFILE2") != nullptr;
  double t0 = prof ? pclk() : 0, t1;
  const int C = vcr_lin_k(p.qkv.get());
  const int inner = vcr_lin_n(p.qkv.get()) / 3;
  const int ffw = vcr_lin_n(p.ff1.get());
  Buf n(static_cast<size_t>(T) * C), qkv(static_cast<size_t>(T) * 3 * inner), a(static_cast<size_t>(T) * inner),
      f(static_cast<size_t>(T) * ffw);
  vcr_layernorm(r, h.data(), T, C, p.n1_w, p.n1_b, n.data(), 0, nullptr);
  if (prof) { t1 = pclk(); g_prof.ln += t1 - t0; t0 = t1; }
  vcr_linear(r, p.qkv.get(), n.data(), T, C, qkv.data(), 3 * inner, nullptr, 0);
  if (prof) { t1 = pclk(); g_prof.qkv += t1 - t0; t0 = t1; }
  vcr_attention(r, qkv.data(), T, inner / 64, 64, a.data());
  if (prof) { t1 = pclk(); g_prof.attn += t1 - t0; t0 = t1; }
  vcr_linear(r, p.out.get(), a.data(), T, inner, h.data(), C, h.data(), 0);
  if (prof) { t1 = pclk(); g_prof.out += t1 - t0; t0 = t1; }
  vcr_layernorm(r, h.data(), T, C, p.n3_w, p.n3_b, n.data(), 0, nullptr);
  if (prof) { t1 = pclk(); g_prof.ln += t1 - t0; t0 = t1; }
  vcr_linear(r, p.ff1.get(), n.data(), T, C, f.data(), ffw, nullptr, 1);
  vcr_linear(r, p.ff2.get(), f.data(), T, ffw, h.data(), C, h.data(), 0);
  if (prof) { t1 = pclk(); g_prof.ff += t1 - t0; }
}

void Flow::estimator(vcr* r, const float* X, int T, int step, float* dxdt) {
  static const bool prof = std::getenv("MM_TURBO_PROFILE2") != nullptr;
  const double te0 = prof ? pclk() : 0;
  g_prof = Prof{};
  struct Done { bool on; double t0; int T; ~Done() { if (on) std::fprintf(stderr, "{\"est_ms\":%.1f,\"T\":%d,\"ln\":%.1f,\"qkv\":%.1f,\"attn\":%.1f,\"out\":%.1f,\"ff\":%.1f}\n", (pclk() - t0) * 1e3, T, g_prof.ln * 1e3, g_prof.qkv * 1e3, g_prof.attn * 1e3, g_prof.out * 1e3, g_prof.ff * 1e3); } } done{prof, te0, T};
  const float* tv = tv_ + static_cast<size_t>(step) * tv_total_;
  Buf h, h2;
  resnet(r, down_res_, X, T, tv, &h);
  for (auto& b : down_t_) tblock(r, b, h, T);
  const int C = down_res_.cout;
  Buf skip(static_cast<size_t>(T) * C);
  std::memcpy(skip.data(), h.data(), sizeof(float) * T * C);
  h2.resize(static_cast<size_t>(T) * C);
  conv3(r, ds_.get(), 3, h.data(), T, C, h2.data());
  std::swap(h, h2);
  for (size_t m = 0; m < mid_res_.size(); ++m) {
    resnet(r, mid_res_[m], h.data(), T, tv, &h2);
    std::swap(h, h2);
    for (auto& b : mid_t_[m]) tblock(r, b, h, T);
  }
  Buf cat(static_cast<size_t>(T) * 2 * C);
  for (int t = 0; t < T; ++t) {
    std::memcpy(cat.data() + static_cast<size_t>(t) * 2 * C, h.data() + static_cast<size_t>(t) * C, sizeof(float) * C);
    std::memcpy(cat.data() + static_cast<size_t>(t) * 2 * C + C, skip.data() + static_cast<size_t>(t) * C, sizeof(float) * C);
  }
  resnet(r, up_res_, cat.data(), T, tv, &h);
  for (auto& b : up_t_) tblock(r, b, h, T);
  h2.resize(static_cast<size_t>(T) * C);
  conv3(r, us_.get(), 3, h.data(), T, C, h2.data());
  conv3(r, final_c_.get(), 3, h2.data(), T, C, h.data());
  vcr_layernorm(r, h.data(), T, C, final_ln_w_, final_ln_b_, h.data(), 2, nullptr);
  vcr_linear(r, est_proj_.get(), h.data(), T, C, dxdt, kMel, nullptr, 0);
}

int Flow::infer(vcr* r, const int32_t* tokens, int n, const float* z, Rng* rng, std::vector<float>* mel,
                std::vector<float>* mu_out) {
  const int Tt = n_prompt_ + n;
  std::vector<int32_t> tok(prompt_tok_);
  tok.insert(tok.end(), tokens, tokens + n);
  Buf mu;  // [T][80]
  static const bool prof = std::getenv("MM_TURBO_PROFILE") != nullptr;
  auto clk = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const double t0 = prof ? clk() : 0.0;
  encoder(r, tok.data(), Tt, &mu);
  if (prof) std::fprintf(stderr, "{\"flow_encoder_ms\":%.1f,\"tokens\":%d}\n", (clk() - t0) * 1e3, Tt);
  const int T = 2 * Tt;
  if (T <= mel_len1_) return -1;
  if (mu_out) {
    mu_out->resize(static_cast<size_t>(kMel) * T);
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < kMel; ++c) (*mu_out)[static_cast<size_t>(c) * T + t] = mu[static_cast<size_t>(t) * kMel + c];
  }
  // x (time-major) <- z
  Buf x(static_cast<size_t>(T) * kMel);
  if (z) {
    for (int c = 0; c < kMel; ++c)
      for (int t = 0; t < T; ++t) x[static_cast<size_t>(t) * kMel + c] = z[static_cast<size_t>(c) * T + t];
  } else {
    std::vector<float> zz(static_cast<size_t>(kMel) * T);
    rng->normals(zz.data(), zz.size());  // [80][T] order, as randn_like(mu)
    for (int c = 0; c < kMel; ++c)
      for (int t = 0; t < T; ++t) x[static_cast<size_t>(t) * kMel + c] = zz[static_cast<size_t>(c) * T + t];
  }
  Buf X(static_cast<size_t>(T) * 4 * kMel), v(static_cast<size_t>(T) * kMel);
  for (int t = 0; t < T; ++t) {
    float* row = X.data() + static_cast<size_t>(t) * 4 * kMel;
    std::memcpy(row + kMel, mu.data() + static_cast<size_t>(t) * kMel, sizeof(float) * kMel);
    std::memcpy(row + 2 * kMel, spks_, sizeof(float) * kMel);
    if (t < mel_len1_) std::memcpy(row + 3 * kMel, prompt_feat_ + static_cast<size_t>(t) * kMel, sizeof(float) * kMel);
    else std::memset(row + 3 * kMel, 0, sizeof(float) * kMel);
  }
  const float ts[3] = {0.0f, 0.5f, 1.0f};
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < T; ++t)
      std::memcpy(X.data() + static_cast<size_t>(t) * 4 * kMel, x.data() + static_cast<size_t>(t) * kMel, sizeof(float) * kMel);
    estimator(r, X.data(), T, s, v.data());
    const float dt = ts[s + 1] - ts[s];
    for (size_t i = 0; i < static_cast<size_t>(T) * kMel; ++i) x[i] = x[i] + dt * v[i];
  }
  const int T2 = T - mel_len1_;
  mel->resize(static_cast<size_t>(kMel) * T2);
  for (int c = 0; c < kMel; ++c)
    for (int t = 0; t < T2; ++t) (*mel)[static_cast<size_t>(c) * T2 + t] = x[static_cast<size_t>(t + mel_len1_) * kMel + c];
  return T2;
}

}  // namespace vc::turbo_cpu
