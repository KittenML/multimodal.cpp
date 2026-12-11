// Chatterbox Turbo S3Gen render on HIP (see s3gen.h). Linear layers, im2col convs and attention matmuls run in
// rocBLAS SGEMM (FP32, atomics off: deterministic); HiFT convs run in the core vck conv family (implementation,
// FP32 FFMA, fixed reduction order); everything else is in kernels/hip/turbo/render_kernels.cuh.
#include "gpu_compat.h"
#include "s3gen.h"
#include "pack.h"
#include "../../../kernels/hip/turbo/render_kernels.cuh"
#include "vck/vck.h"

#if defined(MM_HIP)
#include <rocblas/rocblas.h>
#else
#include "cublas_shim.h"  // CUDA dev/parity build only
#endif

#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

using namespace vcr;

namespace tth {

namespace {
constexpr int SIL = 4299;  // S3GEN_SIL
constexpr int NEST_TB = 4;
constexpr int NMID = 12;

inline unsigned nb(long long n, int bs = 256) { return (unsigned)((n + bs - 1) / bs); }

struct Lin {
  const float* w = nullptr;  // [N][K]
  const uint8_t* wq = nullptr;  // or GGUF Q8_0 [N][K], dequantised into the renderer's wdq before each GEMM
  const float* b = nullptr;  // [N] or null
  int N = 0, K = 0;
};
struct LN {
  const float* w = nullptr;
  const float* b = nullptr;
};
struct Conformer {
  LN nm, nf;
  Lin qkv, out, pos, w1, w2;
  const float *pbu = nullptr, *pbv = nullptr;
};
struct ResnetW {
  Lin c1, c2, res;  // c1/c2: im2col convs [Co][3*Ci]
  LN ln1, ln2;
  int cin = 0, tv_off = 0;
};
struct TBlockW {
  LN n1, n3;
  Lin qkv, out, ff1, ff2;
};
struct VConv {  // vck-packed conv
  const float* wp = nullptr;
  const float* b = nullptr;
  int cin = 0, cout = 0, K = 0, dil = 1, pad = 0, transposed = 0;
};
struct HResBlock {
  int C = 0, K = 0, dil[3] = {1, 3, 5};
  VConv c1[3], c2[3];
  const float *a1[3] = {}, *a2[3] = {}, *i1[3] = {}, *i2[3] = {};
};
}  // namespace

struct S3Weights {
  std::vector<void*> allocs;
  size_t q8_max = 0;  // largest Q8_0 linear (elements): the renderer's dequant scratch
  // flow
  const float *input_embedding = nullptr, *prompt_feat = nullptr, *spks = nullptr, *pe = nullptr;
  std::vector<int> prompt_token;
  Lin enc_proj;
  Lin emb_lin, upemb_lin, pre_c1, pre_c2, up_conv;
  LN emb_ln, upemb_ln, after_norm;
  Conformer L[6], U[4];
  // estimator
  ResnetW down_rn, mid_rn[NMID], up_rn;
  TBlockW down_tb[NEST_TB], mid_tb[NMID][NEST_TB], up_tb[NEST_TB];
  Lin ds, us, fin_c, proj;
  LN fin_ln;
  const float* tv[2] = {};
  float dt[2] = {0.5f, 0.5f};
  // hift
  Lin f0c[5], f0cls;
  const float *src_w = nullptr, *src_b = nullptr;
  float src_w_host[9] = {}, src_b_host = 0;
  VConv conv_pre, ups[3], conv_post;
  int ups_k[3] = {}, ups_s[3] = {}, ups_p[3] = {};
  const float* sd_w[3] = {};
  const float* sd_b[3] = {};
  int sd_cout[3] = {}, sd_k[3] = {}, sd_s[3] = {}, sd_p[3] = {};
  HResBlock srb[3], rb[9];
  const float *window = nullptr, *trim_fade = nullptr;
  int n_trim_fade = 0;
  float sine_amp = 0.1f, noise_std = 0.003f, vthr = 10.f, sr = 24000.f;
  int harmonics = 9;
};

S3GenModel::S3GenModel() : w_(std::make_unique<S3Weights>()) {}
S3GenModel::~S3GenModel() {
  for (void* p : w_->allocs) cudaFree(p);
}

namespace {

struct Loader {
  Pack& pk;
  S3Weights& W;
  std::string err;
  const float* up(const std::string& name, std::vector<int64_t> shape = {}) {
    if (!err.empty()) return nullptr;
    const PackTensor* t = pk.get(name, shape);
    if (!t) { err = pk.error(); return nullptr; }
    if (t->dtype != 0) { err = name + " is not f32"; return nullptr; }
    return upload(t->data, t->nbytes, name);
  }
  const float* upload(const void* host, size_t bytes, const std::string& what) {
    void* d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) { err = "device alloc failed for " + what; return nullptr; }
    W.allocs.push_back(d);
    if (hipMemcpy(d, host, bytes, hipMemcpyHostToDevice) != hipSuccess) { err = "upload failed for " + what; return nullptr; }
    return (const float*)d;
  }
  Lin lin(const std::string& p, int N, int K, bool bias = true) {
    Lin l;
    l.N = N; l.K = K;
    const PackTensor* q = err.empty() ? pk.find(p + ".w") : nullptr;
    if (q && q->dtype == 3) {  // GGUF Q8_0 (pack_gguf.cc): stays Q8_0 on the device
      if (q->dims != std::vector<int64_t>{N, K}) { err = p + ".w: bad Q8_0 shape"; return l; }
      l.wq = (const uint8_t*)upload(q->data, q->nbytes, p + ".w");
      W.q8_max = std::max(W.q8_max, (size_t)N * K);
    } else {
      l.w = up(p + ".w", {N, K});
    }
    if (bias) l.b = up(p + ".b", {N});
    return l;
  }
  // conv stored [Co][K][Ci] -> as an im2col linear [Co][K*Ci]
  Lin conv(const std::string& p, int Co, int K, int Ci) {
    Lin l;
    l.N = Co; l.K = K * Ci;
    l.w = up(p + ".w", {Co, K, Ci});
    l.b = up(p + ".b", {Co});
    return l;
  }
  LN ln(const std::string& p, int C) { return {up(p + ".w", {C}), up(p + ".b", {C})}; }
  const PackTensor* host(const std::string& name, std::vector<int64_t> shape = {}) {
    if (!err.empty()) return nullptr;
    const PackTensor* t = pk.get(name, shape);
    if (!t) err = pk.error();
    return t;
  }
  // vck conv from the pack's [Co][K][Ci] layout (back to torch [Co][Ci][K] for vck_conv1d_pack)
  VConv vconv(const std::string& p, int Co, int Ci, int K, int dil, int pad) {
    VConv v;
    v.cin = Ci; v.cout = Co; v.K = K; v.dil = dil; v.pad = pad;
    const PackTensor* t = host(p + ".w", {Co, K, Ci});
    if (!t) return v;
    const float* src = (const float*)t->data;
    std::vector<float> w((size_t)Co * Ci * K);
    for (int o = 0; o < Co; ++o)
      for (int k = 0; k < K; ++k)
        for (int i = 0; i < Ci; ++i) w[((size_t)o * Ci + i) * K + k] = src[((size_t)o * K + k) * Ci + i];
    std::vector<float> packed(vck_conv1d_packed_floats(Ci, Co, K));
    vck_conv1d_pack(w.data(), Ci, Co, K, packed.data());
    v.wp = upload(packed.data(), packed.size() * 4, p);
    v.b = up(p + ".b", {Co});
    return v;
  }
  VConv vconvt(const std::string& p, int Ci, int Co, int K, int stride, int pad) {
    VConv v;
    v.cin = Ci; v.cout = Co; v.K = K; v.dil = stride; v.pad = pad; v.transposed = 1;
    const PackTensor* t = host(p + ".w", {Ci, Co, K});
    if (!t) return v;
    std::vector<float> packed(vck_convt1d_packed_floats(Ci, Co, K, stride));
    vck_convt1d_pack((const float*)t->data, Ci, Co, K, stride, packed.data());
    v.wp = upload(packed.data(), packed.size() * 4, p);
    v.b = up(p + ".b", {Co});
    return v;
  }
  void alpha(const std::string& name, int C, const float** a, const float** inv) {
    const PackTensor* t = host(name, {C});
    if (!t) return;
    const float* al = (const float*)t->data;
    std::vector<float> iv(C);
    for (int c = 0; c < C; ++c) {
      const float s = al[c] + 1e-9f;  // reference: 1.0 / (alpha + no_div_by_zero), fp32
      iv[c] = 1.0f / s;
    }
    *a = upload(al, C * 4, name);
    *inv = upload(iv.data(), C * 4, name + ".inv");
  }
  void hres(const std::string& p, HResBlock* r, int C, int K) {
    r->C = C; r->K = K;
    for (int d = 0; d < 3; ++d) {
      const int dl = r->dil[d];
      r->c1[d] = vconv(p + "d" + std::to_string(d) + ".c1", C, C, K, dl, (K * dl - dl) / 2);
      r->c2[d] = vconv(p + "d" + std::to_string(d) + ".c2", C, C, K, 1, (K - 1) / 2);
      alpha(p + "d" + std::to_string(d) + ".a1", C, &r->a1[d], &r->i1[d]);
      alpha(p + "d" + std::to_string(d) + ".a2", C, &r->a2[d], &r->i2[d]);
    }
  }
};

}  // namespace

bool S3GenModel::load(Pack& pk, std::string* err) {
  Loader L{pk, *w_, {}};
  S3Weights& W = *w_;
  // ---- flow ----
  W.input_embedding = L.up("flow.input_embedding", {6561, 512});
  if (const PackTensor* t = L.host("flow.prompt_token")) {
    const int32_t* p = (const int32_t*)t->data;
    W.prompt_token.assign(p, p + t->numel());
    n_prompt_tok_ = (int)t->numel();
  }
  if (const PackTensor* t = L.host("flow.prompt_feat")) n_prompt_mel_ = (int)t->dims[0];
  W.prompt_feat = L.up("flow.prompt_feat", {n_prompt_mel_, 80});
  W.spks = L.up("flow.spks", {80});
  W.enc_proj = L.lin("flow.encoder_proj", 80, 512);
  W.emb_lin = L.lin("enc.embed.lin", 512, 512);
  W.emb_ln = L.ln("enc.embed.ln", 512);
  W.pe = L.up("enc.pe", {9999, 512});
  W.pre_c1 = L.conv("enc.pre.c1", 512, 4, 512);
  W.pre_c2 = L.conv("enc.pre.c2", 512, 3, 512);
  auto conformer = [&](const std::string& p, Conformer* c) {
    c->nm = L.ln(p + "nm", 512);
    c->qkv = L.lin(p + "qkv", 1536, 512);
    c->out = L.lin(p + "out", 512, 512);
    c->pos = L.lin(p + "pos", 512, 512, false);
    c->pbu = L.up(p + "pbu", {8, 64});
    c->pbv = L.up(p + "pbv", {8, 64});
    c->nf = L.ln(p + "nf", 512);
    c->w1 = L.lin(p + "w1", 2048, 512);
    c->w2 = L.lin(p + "w2", 512, 2048);
  };
  for (int i = 0; i < 6; ++i) conformer("enc.L" + std::to_string(i) + ".", &W.L[i]);
  W.up_conv = L.conv("enc.up", 512, 5, 512);
  W.upemb_lin = L.lin("enc.up_embed.lin", 512, 512);
  W.upemb_ln = L.ln("enc.up_embed.ln", 512);
  for (int i = 0; i < 4; ++i) conformer("enc.U" + std::to_string(i) + ".", &W.U[i]);
  W.after_norm = L.ln("enc.after_norm", 512);
  // ---- estimator ----
  int tv_off = 0;
  auto resnet = [&](const std::string& p, ResnetW* r, int cin) {
    r->cin = cin;
    r->c1 = L.conv(p + "c1", 256, 3, cin);
    r->ln1 = L.ln(p + "ln1", 256);
    r->c2 = L.conv(p + "c2", 256, 3, 256);
    r->ln2 = L.ln(p + "ln2", 256);
    r->res = L.lin(p + "res", 256, cin);
    r->tv_off = tv_off;
    tv_off += 256;
  };
  auto tblock = [&](const std::string& p, TBlockW* t) {
    t->n1 = L.ln(p + "n1", 256);
    t->qkv = L.lin(p + "qkv", 1536, 256, false);
    t->out = L.lin(p + "out", 256, 512);
    t->n3 = L.ln(p + "n3", 256);
    t->ff1 = L.lin(p + "ff1", 1024, 256);
    t->ff2 = L.lin(p + "ff2", 256, 1024);
  };
  resnet("est.down.rn.", &W.down_rn, 320);
  for (int j = 0; j < NEST_TB; ++j) tblock("est.down.tb" + std::to_string(j) + ".", &W.down_tb[j]);
  W.ds = L.conv("est.down.ds", 256, 3, 256);
  for (int i = 0; i < NMID; ++i) {
    resnet("est.mid" + std::to_string(i) + ".rn.", &W.mid_rn[i], 256);
    for (int j = 0; j < NEST_TB; ++j) tblock("est.mid" + std::to_string(i) + ".tb" + std::to_string(j) + ".", &W.mid_tb[i][j]);
  }
  resnet("est.up.rn.", &W.up_rn, 512);
  for (int j = 0; j < NEST_TB; ++j) tblock("est.up.tb" + std::to_string(j) + ".", &W.up_tb[j]);
  W.us = L.conv("est.up.us", 256, 3, 256);
  W.fin_c = L.conv("est.final.c", 256, 3, 256);
  W.fin_ln = L.ln("est.final.ln", 256);
  W.proj = L.lin("est.proj", 80, 256);
  W.tv[0] = L.up("est.tv0", {tv_off});
  W.tv[1] = L.up("est.tv1", {tv_off});
  // ---- hift ----
  for (int k = 0; k < 5; ++k) W.f0c[k] = L.conv("hift.f0.c" + std::to_string(k), 512, 3, k == 0 ? 80 : 512);
  W.f0cls = L.lin("hift.f0.cls", 1, 512);
  if (const PackTensor* t = L.host("hift.src.lin.w", {1, 9})) std::memcpy(W.src_w_host, t->data, 36);
  if (const PackTensor* t = L.host("hift.src.lin.b", {1})) std::memcpy(&W.src_b_host, t->data, 4);
  W.src_w = L.up("hift.src.lin.w", {1, 9});
  W.src_b = L.up("hift.src.lin.b", {1});
  W.conv_pre = L.vconv("hift.conv_pre", 512, 80, 7, 1, 3);
  const int ups_k[3] = {16, 11, 7}, ups_s[3] = {8, 5, 3};
  for (int i = 0; i < 3; ++i) {
    const int ci = 512 >> i, co = 256 >> i;
    W.ups_k[i] = ups_k[i]; W.ups_s[i] = ups_s[i]; W.ups_p[i] = (ups_k[i] - ups_s[i]) / 2;
    W.ups[i] = L.vconvt("hift.ups" + std::to_string(i), ci, co, ups_k[i], ups_s[i], W.ups_p[i]);
  }
  const int sd_u[3] = {15, 3, 1};
  for (int i = 0; i < 3; ++i) {
    const int co = 256 >> i, u = sd_u[i];
    W.sd_cout[i] = co;
    W.sd_k[i] = u == 1 ? 1 : u * 2;
    W.sd_s[i] = u;
    W.sd_p[i] = u == 1 ? 0 : u / 2;
    W.sd_w[i] = L.up("hift.sd" + std::to_string(i) + ".w", {co, W.sd_k[i], 18});
    W.sd_b[i] = L.up("hift.sd" + std::to_string(i) + ".b", {co});
  }
  const int srb_k[3] = {7, 7, 11};
  for (int i = 0; i < 3; ++i) L.hres("hift.srb" + std::to_string(i) + ".", &W.srb[i], 256 >> i, srb_k[i]);
  const int rb_k[3] = {3, 7, 11};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) L.hres("hift.rb" + std::to_string(3 * i + j) + ".", &W.rb[3 * i + j], 256 >> i, rb_k[j]);
  W.conv_post = L.vconv("hift.conv_post", 18, 64, 7, 1, 3);
  W.window = L.up("hift.window", {16});
  if (const PackTensor* t = L.host("s3.trim_fade")) W.n_trim_fade = (int)t->numel();
  W.trim_fade = L.up("s3.trim_fade");
  if (!L.err.empty()) {
    *err = L.err;
    return false;
  }
  if (n_prompt_mel_ != 2 * n_prompt_tok_) {
    *err = "prompt mel length is not 2x the prompt token count";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------------

struct Renderer::Impl {
  const S3Weights* W = nullptr;
  cudaStream_t st = nullptr;
  rocblas_handle blas = nullptr;
  int Ttok_max = 0, Tm_max = 0, Tg_max = 0;
  float* wdq = nullptr;          // dequantised Q8_0 weight of the current linear (W->q8_max floats)
  int gen_max = 0, gen_cap = 0;  // T3 cap on generated tokens; tokens the scratch below is sized for (reserve)
  std::vector<void*> allocs;     // scratch
  // encoder / estimator (time-major)
  float *ex, *exn, *eqkv, *equ, *eqv, *epos, *eatt, *eff, *ecol, *eS, *eBD, *mu;
  float *xs, *Xin, *h, *h2, *skip, *cat, *n1, *tmp, *dxdt;
  int* d_tok;
  // hift
  float *mel_t, *mel_c, *f0a, *f0b, *f0, *src, *sstft, *hx0, *bx, *bxs, *br, *bt1, *bt2, *by, *post, *wav;
  double* cum;
  float* phase;
  float* h_phase;  // pinned
  float* inj_noise = nullptr;  // [9][L] injected SineGen draws (parity only), allocated on first use
  // MM_TTH_PROFILE=1: synchronising section timers (debug attribution only; never in serving)
  bool prof_on = false;
  std::map<std::string, double> prof_ms;
  std::chrono::steady_clock::time_point prof_t;
  void prof(const char* tag) {
    if (!prof_on) return;
    cudaStreamSynchronize(st);
    const auto now = std::chrono::steady_clock::now();
    prof_ms[tag] += std::chrono::duration<double, std::milli>(now - prof_t).count();
    prof_t = now;
  }
  void prof_start() {
    if (!prof_on) return;
    cudaStreamSynchronize(st);
    prof_t = std::chrono::steady_clock::now();
  }
  const RenderInject* inj = nullptr;
  std::string err;

  float* alloc(size_t floats) {
    void* p = nullptr;
    if (cudaMalloc(&p, floats * 4 + 256) != cudaSuccess) {
      err = "render scratch alloc failed";
      return nullptr;
    }
    allocs.push_back(p);
    return (float*)p;
  }

  bool ok(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) {
      err = std::string("rocblas ") + what + " failed: " + rocblas_status_to_string(s);
      return false;
    }
    return true;
  }
  bool ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
      err = std::string(what) + ": " + cudaGetErrorString(e);
      return false;
    }
    return true;
  }

  // Y[M][N] (ldy) = X[M][K] (ldx) . W^T  (+ epilogue: bias, act, residual) -> out (ldo)
  bool linear(const float* X, int M, int ldx, const Lin& l, float* Y, int ldy, int act = ACT_NONE, float slope = 0.f,
              const float* res = nullptr, int ldr = 0, float* out = nullptr, int ldo = 0) {
    const float one = 1.f, zero = 0.f;
    const float* w = l.w;
    if (l.wq) {  // same FP32 values as the host-dequantised weight, so the GEMM output is bit-identical
      const long long n = (long long)l.N * l.K;
      hipLaunchKernelGGL(k_dequant_q8, dim3(nb(n)), dim3(256), 0, st, l.wq, n, wdq);
      w = wdq;
    }
    if (!ok(rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none, l.N, M, l.K, &one, w, l.K, X,
                          ldx, &zero, Y, ldy), "sgemm"))
      return false;
    if (!out) { out = Y; ldo = ldy; }
    if (l.b || act || res || out != Y) {
      hipLaunchKernelGGL(k_epilogue2, dim3(nb((long long)M * l.N)), dim3(256), 0, st, Y, M, l.N, ldy, l.b, act, slope,
                         res, ldr, out, ldo);
    }
    return true;
  }

  bool layernorm(const float* x, int M, int C, const LN& n, float eps, float* y, int act = 0, const float* addv = nullptr) {
    hipLaunchKernelGGL(k_layernorm, dim3(M), dim3(256), 0, st, x, C, C, n.w, n.b, eps, y, C, act, addv);
    return true;
  }

  // conv as im2col + GEMM (time-major); K taps, dilation 1, left pad padl, Tout outputs; optional nearest upsample.
  bool conv(const float* x, int T, int C, const Lin& l, int K, int padl, int Tout, float* y, int act = 0, float slope = 0.f,
            int up = 1) {
    hipLaunchKernelGGL(k_im2col, dim3(nb((long long)Tout * K * C)), dim3(256), 0, st, x, T, C, C, K, 1, padl, up, Tout,
                       ecol);
    return linear(ecol, Tout, K * C, l, y, l.N, act, slope);
  }

  // full multi-head attention over qkv [T][1536] (8 heads x 64, scale 1/8) -> out [T][512]
  bool attn_fused_on = true;
  bool attn_full(const float* qkv, int T, float* out) {
    if (attn_fused_on) {  // one kernel, online softmax: no 8 x T x T score matrix round trips
      hipLaunchKernelGGL(k_attn_fused, dim3((T + VCR_FA_BM - 1) / VCR_FA_BM, 8), dim3(128),
                         kFaSmemFloats * sizeof(float), st, qkv, T, out);
      return ck("attn_fused");
    }
    const float sc = 0.125f, one = 1.f, zero = 0.f;
    if (!ok(rocblas_sgemm_strided_batched(blas, rocblas_operation_transpose, rocblas_operation_none, T, T, 64, &sc,
                                          qkv + 512, 1536, 64, qkv, 1536, 64, &zero, eS, T, (rocblas_stride)T * T, 8),
            "attn qk"))
      return false;
    hipLaunchKernelGGL(k_softmax, dim3(8 * T), dim3(256), 0, st, eS, T);
    return ok(rocblas_sgemm_strided_batched(blas, rocblas_operation_none, rocblas_operation_none, 64, T, T, &one,
                                            qkv + 1024, 1536, 64, eS, T, (rocblas_stride)T * T, &zero, out, 512, 64, 8),
              "attn pv");
  }

  // espnet rel-pos attention; x [T][512] in/out (pre-norm residual block + FFN)
  bool conformer(const Conformer& c, float* x, int T) {
    layernorm(x, T, 512, c.nm, 1e-12f, exn);
    if (!linear(exn, T, 512, c.qkv, eqkv, 1536)) return false;
    hipLaunchKernelGGL(k_posbias, dim3(nb(T * 512)), dim3(256), 0, st, eqkv, T, 1536, c.pbu, c.pbv, equ, eqv);
    // p = linear_pos(pe[4999-T+1 .. 4999+T-1])
    if (!linear(W->pe + (size_t)(5000 - T) * 512, 2 * T - 1, 512, c.pos, epos, 512)) return false;
    const float one = 1.f, zero = 0.f;
    // One head at a time: the score matrices (T x T and T x 2T) are 1/8 of the all-heads size.
    for (int hh = 0; hh < 8; ++hh) {
      const int o = 64 * hh;
      if (!ok(rocblas_sgemm_strided_batched(blas, rocblas_operation_transpose, rocblas_operation_none, T, T, 64, &one,
                                            eqkv + 512 + o, 1536, 64, equ + o, 512, 64, &zero, eS, T,
                                            (rocblas_stride)T * T, 1),
              "relpos ac"))
        return false;
      if (!ok(rocblas_sgemm_strided_batched(blas, rocblas_operation_transpose, rocblas_operation_none, 2 * T - 1, T, 64,
                                            &one, epos + o, 512, 64, eqv + o, 512, 64, &zero, eBD, 2 * T - 1,
                                            (rocblas_stride)T * (2 * T - 1), 1),
              "relpos bd"))
        return false;
      hipLaunchKernelGGL(k_relpos_combine, dim3(nb(1LL * T * T)), dim3(256), 0, st, eS, eBD, 1, T);
      hipLaunchKernelGGL(k_softmax, dim3(T), dim3(256), 0, st, eS, T);
      if (!ok(rocblas_sgemm_strided_batched(blas, rocblas_operation_none, rocblas_operation_none, 64, T, T, &one,
                                            eqkv + 1024 + o, 1536, 64, eS, T, (rocblas_stride)T * T, &zero, eatt + o, 512,
                                            64, 1),
              "relpos pv"))
        return false;
    }
    if (!linear(eatt, T, 512, c.out, eqkv, 512, ACT_NONE, 0.f, x, 512, x, 512)) return false;
    layernorm(x, T, 512, c.nf, 1e-12f, exn);
    if (!linear(exn, T, 512, c.w1, eff, 2048, ACT_SILU)) return false;
    return linear(eff, T, 2048, c.w2, eqkv, 512, ACT_NONE, 0.f, x, 512, x, 512);
  }

  bool encoder(const int* toks, int Ttok) {
    const int Tm = 2 * Ttok;
    const float xscale = (float)std::sqrt(512.0);
    hipMemcpyAsync(d_tok, toks, Ttok * 4, hipMemcpyHostToDevice, st);
    hipLaunchKernelGGL(k_gather_rows, dim3(nb((long long)Ttok * 512)), dim3(256), 0, st, d_tok, Ttok, W->input_embedding,
                       512, eatt);
    if (!linear(eatt, Ttok, 512, W->emb_lin, ex, 512)) return false;
    layernorm(ex, Ttok, 512, W->emb_ln, 1e-5f, ex);
    hipLaunchKernelGGL(k_scale, dim3(nb((long long)Ttok * 512)), dim3(256), 0, st, ex, (long long)Ttok * 512, xscale);
    // pre-lookahead: conv1 (k=4 over t..t+3, zero right pad) + leaky, conv2 (k=3 causal) + residual
    if (!conv(ex, Ttok, 512, W->pre_c1, 4, 0, Ttok, eff, ACT_LEAKY, 0.01f)) return false;
    hipLaunchKernelGGL(k_im2col, dim3(nb((long long)Ttok * 3 * 512)), dim3(256), 0, st, eff, Ttok, 512, 512, 3, 1, 2, 1,
                       Ttok, ecol);
    if (!linear(ecol, Ttok, 3 * 512, W->pre_c2, eatt, 512, ACT_NONE, 0.f, ex, 512, ex, 512)) return false;
    for (int i = 0; i < 6; ++i)
      if (!conformer(W->L[i], ex, Ttok)) return false;
    // up: nearest x2, left pad 4, conv k=5
    if (!conv(ex, Ttok, 512, W->up_conv, 5, 4, Tm, eff, ACT_NONE, 0.f, 2)) return false;
    if (!linear(eff, Tm, 512, W->upemb_lin, ex, 512)) return false;
    layernorm(ex, Tm, 512, W->upemb_ln, 1e-5f, ex);
    hipLaunchKernelGGL(k_scale, dim3(nb((long long)Tm * 512)), dim3(256), 0, st, ex, (long long)Tm * 512, xscale);
    for (int i = 0; i < 4; ++i)
      if (!conformer(W->U[i], ex, Tm)) return false;
    layernorm(ex, Tm, 512, W->after_norm, 1e-5f, exn);
    return linear(exn, Tm, 512, W->enc_proj, mu, 80);
  }

  bool resnet(const ResnetW& r, const float* X, int T, int s, float* out) {
    // block1: conv3 causal -> LN -> mish ; + tv
    if (!conv(X, T, r.cin, r.c1, 3, 2, T, h2)) return false;
    layernorm(h2, T, 256, r.ln1, 1e-5f, h2, ACT_MISH, W->tv[s] + r.tv_off);
    if (!conv(h2, T, 256, r.c2, 3, 2, T, tmp)) return false;
    layernorm(tmp, T, 256, r.ln2, 1e-5f, tmp, ACT_MISH);
    // out = h + res_conv(x). The GEMM writes h2 (free by now), never `out`: callers pass out == X (in place).
    const bool ok2 = linear(X, T, r.cin, r.res, h2, 256, ACT_NONE, 0.f, tmp, 256, out, 256);
    prof("est.resnet");
    return ok2;
  }

  bool tblock(const TBlockW& t, float* hh, int T) {
    layernorm(hh, T, 256, t.n1, 1e-5f, n1);
    if (!linear(n1, T, 256, t.qkv, eqkv, 1536)) return false;
    prof("est.tb.ln+qkv");
    if (!attn_full(eqkv, T, eatt)) return false;
    prof("est.tb.attn");
    if (!linear(eatt, T, 512, t.out, tmp, 256, ACT_NONE, 0.f, hh, 256, hh, 256)) return false;
    layernorm(hh, T, 256, t.n3, 1e-5f, n1);
    if (!linear(n1, T, 256, t.ff1, eff, 1024, ACT_GELU)) return false;
    const bool r = linear(eff, T, 1024, t.ff2, tmp, 256, ACT_NONE, 0.f, hh, 256, hh, 256);
    prof("est.tb.out+ffn");
    return r;
  }

  bool estimator(int T, int Tp, int s) {
    prof_start();
    hipLaunchKernelGGL(k_est_input, dim3(nb(T * 320)), dim3(256), 0, st, xs, mu, W->spks, W->prompt_feat, T, Tp, Xin);
    if (!resnet(W->down_rn, Xin, T, s, h)) return false;
    for (int j = 0; j < NEST_TB; ++j)
      if (!tblock(W->down_tb[j], h, T)) return false;
    hipMemcpyAsync(skip, h, (size_t)T * 256 * 4, hipMemcpyDeviceToDevice, st);
    if (!conv(h, T, 256, W->ds, 3, 2, T, h)) return false;  // im2col copies h first, so in place is safe
    for (int i = 0; i < NMID; ++i) {
      if (!resnet(W->mid_rn[i], h, T, s, h)) return false;  // in place: the res GEMM writes h2, the epilogue h
      for (int j = 0; j < NEST_TB; ++j)
        if (!tblock(W->mid_tb[i][j], h, T)) return false;
    }
    hipLaunchKernelGGL(k_concat, dim3(nb(T * 512)), dim3(256), 0, st, h, 256, skip, 256, T, cat);
    if (!resnet(W->up_rn, cat, T, s, h)) return false;
    for (int j = 0; j < NEST_TB; ++j)
      if (!tblock(W->up_tb[j], h, T)) return false;
    if (!conv(h, T, 256, W->us, 3, 2, T, h)) return false;
    if (!conv(h, T, 256, W->fin_c, 3, 2, T, h)) return false;
    layernorm(h, T, 256, W->fin_ln, 1e-5f, h, ACT_MISH);
    if (!linear(h, T, 256, W->proj, dxdt, 80)) return false;
    hipLaunchKernelGGL(k_euler, dim3(nb(T * 80)), dim3(256), 0, st, xs, dxdt, W->dt[s], T * 80);
    return ck("estimator");
  }

  // ---- HiFT (channel-major) ----
  bool vck(const VConv& c, const float* x, int lin, float* y, int lout, int pre, float slope, const float* alpha,
           const float* inv, const float* res, long long ycs = 0) {
    vck_conv1d_args a{};
    a.x = x; a.x_bstride = (long long)c.cin * lin;
    a.y = y; a.y_bstride = (long long)c.cout * lout;
    a.wp = c.wp; a.bias = c.b; a.res = res; a.res_bstride = (long long)c.cout * lout; a.out_scale = 1.0f;
    a.B = 1; a.cin = c.cin; a.cout = c.cout; a.lin = lin; a.lout = lout;
    a.K = c.K; a.dil = c.dil; a.pad = c.pad; a.transposed = c.transposed;
    a.pre = pre; a.slope = slope; a.alpha = alpha; a.inv_alpha = inv;
    a.y_cstride = ycs; a.y_tstride = ycs ? 1 : 0;
    const int rc = vck_conv1d(&a, (void*)st);
    if (rc != 0) {
      err = "vck_conv1d failed (" + std::to_string(rc) + ")";
      return false;
    }
    return true;
  }

  // ResBlock: x [C][L] (kept) -> out [C][L]
  bool hres(const HResBlock& r, const float* x, int L, float* out, float* t1, float* t2) {
    const float* cur = x;
    float* dst[3] = {out, t2, out};
    for (int d = 0; d < 3; ++d) {
      if (!vck(r.c1[d], cur, L, t1, L, VCK_PRE_SNAKE, 0.f, r.a1[d], r.i1[d], nullptr)) return false;
      if (!vck(r.c2[d], t1, L, dst[d], L, VCK_PRE_SNAKE, 0.f, r.a2[d], r.i2[d], cur)) return false;
      cur = dst[d];
    }
    return true;
  }

  bool hift(int Tg, uint64_t seed, std::vector<float>* wav) {
    const S3Weights& w = *W;
    // f0 predictor (time-major): mel [Tg][80] = mel_t
    const int up = 480, L = Tg * up;
    if (inj && inj->source) {
      hipMemcpyAsync(src, inj->source, (size_t)L * 4, hipMemcpyHostToDevice, st);
    } else if (!f0_source(Tg, seed)) {
      return false;
    }
    return hift_decode(Tg, wav);
  }

  bool f0_source(int Tg, uint64_t seed) {
    const S3Weights& w = *W;
    const float* in = mel_t;
    int cin = 80;
    float* bufs[2] = {f0a, f0b};
    for (int k = 0; k < 5; ++k) {
      if (!conv(in, Tg, cin, w.f0c[k], 3, 1, Tg, bufs[k & 1], ACT_ELU)) return false;
      in = bufs[k & 1];
      cin = 512;
    }
    if (!linear(in, Tg, 512, w.f0cls, f0, 1, ACT_ABS)) return false;
    // source: SineGen + linear + tanh at 24 kHz (480 samples per frame)
    const int up = 480, L = Tg * up;
    (void)L;
    // phase_vec: harmonic 0 -> 0, others ~ U(-pi, pi) from (seed, stream 0x2000)
    uint64_t z = seed ^ 0x9E3779B97F4A7C15ull ^ 0x2000;
    h_phase[0] = 0.f;
    for (int i = 1; i < w.harmonics; ++i) {
      z += 0x9E3779B97F4A7C15ull;
      uint64_t q = z;
      q = (q ^ (q >> 30)) * 0xBF58476D1CE4E5B9ull;
      q = (q ^ (q >> 27)) * 0x94D049BB133111EBull;
      q ^= q >> 31;
      const float u = (float)(q >> 40) * (1.0f / 16777216.0f);
      h_phase[i] = -3.14159265358979f + 6.28318530717959f * u;
    }
    if (inj && inj->phase) std::memcpy(h_phase, inj->phase, w.harmonics * 4);
    hipMemcpyAsync(phase, h_phase, w.harmonics * 4, hipMemcpyHostToDevice, st);
    const float* ext = nullptr;
    if (inj && inj->sine_noise) {
      if (!inj_noise) {
        if (cudaMalloc((void**)&inj_noise, (size_t)w.harmonics * Tg_max * 480 * 4) != cudaSuccess) {
          err = "inject alloc failed";
          return false;
        }
        allocs.push_back(inj_noise);
      }
      hipMemcpyAsync(inj_noise, inj->sine_noise, (size_t)w.harmonics * L * 4, hipMemcpyHostToDevice, st);
      ext = inj_noise;
    }
    hipLaunchKernelGGL(k_sine_cum, dim3(1), dim3(32), 0, st, f0, Tg, up, w.sr, w.harmonics, cum);
    hipLaunchKernelGGL(k_sinegen, dim3(nb(L)), dim3(256), 0, st, f0, Tg, up, w.sr, w.harmonics, cum, phase, w.sine_amp,
                       w.noise_std, w.vthr, w.src_w, w.src_b, seed, ext, src);
    return ck("source");
  }

  bool hift_decode(int Tg, std::vector<float>* wav) {
    const S3Weights& w = *W;
    const int up = 480, L = Tg * up;
    const int F = L / 4 + 1;
    prof_start();
    hipLaunchKernelGGL(k_stft16, dim3(nb(F * 9)), dim3(256), 0, st, src, L, w.window, F, sstft);
    prof("hift.stft");
    // decode
    hipLaunchKernelGGL(k_transpose, dim3(nb(Tg * 80)), dim3(256), 0, st, mel_t, Tg, 80, mel_c, Tg);
    if (!vck(w.conv_pre, mel_c, Tg, hx0, Tg, VCK_PRE_NONE, 0.f, nullptr, nullptr, nullptr)) return false;
    prof("hift.conv_pre");
    float* x = hx0;
    int Lc = Tg;
    for (int i = 0; i < 3; ++i) {
      const int Lup = (Lc - 1) * w.ups_s[i] - 2 * w.ups_p[i] + w.ups_k[i];
      const int Lo = i == 2 ? Lup + 1 : Lup;
      const int C = w.ups[i].cout;
      float* y = by;
      if (i == 2) {
        // ConvT writes columns 1..Lup of a [C][Lup+1] buffer; column 0 = column 2 (ReflectionPad1d((1, 0)))
        if (!vck(w.ups[i], x, Lc, y + 1, Lup, VCK_PRE_LEAKY, 0.1f, nullptr, nullptr, nullptr, Lo)) return false;
        hipLaunchKernelGGL(k_fix_reflect, dim3(nb(C)), dim3(256), 0, st, y, C, Lo);
      } else {
        if (!vck(w.ups[i], x, Lc, y, Lup, VCK_PRE_LEAKY, 0.1f, nullptr, nullptr, nullptr)) return false;
      }
      // source branch: strided conv over the STFT channels, then its ResBlock; x = y + si
      const int Lsd = (F + 2 * w.sd_p[i] - w.sd_k[i]) / w.sd_s[i] + 1;
      if (Lsd != Lo) {
        err = "HiFT source length mismatch";
        return false;
      }
      prof("hift.ups");
      hipLaunchKernelGGL(k_conv_small_cin, dim3(nb((long long)C * Lo)), dim3(256), 0, st, sstft, 18, F, w.sd_w[i],
                         w.sd_b[i], C, w.sd_k[i], w.sd_s[i], w.sd_p[i], Lo, br);
      prof("hift.source_down");
      if (!hres(w.srb[i], br, Lo, bxs, bt1, bt2)) return false;
      prof("hift.source_resblock");
      hipLaunchKernelGGL(k_add, dim3(nb((long long)C * Lo)), dim3(256), 0, st, y, bxs, (long long)C * Lo);
      // xs = mean of the 3 ResBlocks of y
      if (!hres(w.rb[3 * i + 0], y, Lo, bxs, bt1, bt2)) return false;
      if (!hres(w.rb[3 * i + 1], y, Lo, br, bt1, bt2)) return false;
      hipLaunchKernelGGL(k_branch_acc, dim3(nb((long long)C * Lo)), dim3(256), 0, st, bxs, br, (long long)C * Lo, 0);
      if (!hres(w.rb[3 * i + 2], y, Lo, br, bt1, bt2)) return false;
      hipLaunchKernelGGL(k_branch_acc, dim3(nb((long long)C * Lo)), dim3(256), 0, st, bxs, br, (long long)C * Lo, 1);
      prof(i == 0 ? "hift.resblocks.s0" : i == 1 ? "hift.resblocks.s1" : "hift.resblocks.s2");
      // next stage input: swap bx <-> bxs roles
      std::swap(bx, bxs);
      x = bx;
      Lc = Lo;
    }
    if (Lc != F) {
      err = "HiFT frame count mismatch";
      return false;
    }
    if (!vck(w.conv_post, x, Lc, post, Lc, VCK_PRE_LEAKY, 0.01f, nullptr, nullptr, nullptr)) return false;
    prof("hift.conv_post");
    const long long N = 4LL * (F - 1);
    hipLaunchKernelGGL(k_istft16, dim3(nb(N)), dim3(256), 0, st, post, F, w.window, 0.99f, w.trim_fade, w.n_trim_fade,
                       this->wav);
    prof("hift.istft");
    if (!ck("hift")) return false;
    wav->resize(N);
    hipMemcpyAsync(wav->data(), this->wav, N * 4, hipMemcpyDeviceToHost, st);
    return true;
  }

  // Size the scratch for requests of up to `gen` generated tokens (rounded up to 128, capped at gen_max). Grows only:
  // frees the old scratch after the stream drains, then allocates the larger set. False (err set) on failure.
  bool reserve(int gen) {
    if (gen <= gen_cap) return true;
    gen = std::min(gen_max, (gen + 127) / 128 * 128);
    cudaStreamSynchronize(st);
    for (void* q : allocs) cudaFree(q);
    allocs.clear();
    inj_noise = nullptr;
    gen_cap = 0;
    Impl& I = *this;
    I.Ttok_max = W->prompt_token.size() + gen + 3;
    I.Tm_max = 2 * I.Ttok_max;
    I.Tg_max = 2 * (gen + 3);
    const size_t T = I.Tm_max;
    I.ex = I.alloc(T * 512); I.exn = I.alloc(T * 512); I.eqkv = I.alloc(T * 1536);
    I.equ = I.alloc(T * 512); I.eqv = I.alloc(T * 512); I.epos = I.alloc((2 * T) * 512);
    I.eatt = I.alloc(T * 512); I.eff = I.alloc(T * 2048); I.ecol = I.alloc(T * 5 * 512);
    I.eS = I.alloc((attn_fused_on ? 1 : 8) * T * T); I.eBD = I.alloc(T * (2 * T));  // 8 heads only for MM_TTH_ATTN=blas
    I.mu = I.alloc(T * 80); I.xs = I.alloc(T * 80); I.Xin = I.alloc(T * 320); I.h = I.alloc(T * 256);
    I.h2 = I.alloc(T * 256); I.skip = I.alloc(T * 256); I.cat = I.alloc(T * 512); I.n1 = I.alloc(T * 256);
    I.tmp = I.alloc(T * 256); I.dxdt = I.alloc(T * 80);
    void* dt = nullptr;
    cudaMalloc(&dt, I.Ttok_max * 4 + 256);
    I.allocs.push_back(dt);
    I.d_tok = (int*)dt;
    const size_t G = I.Tg_max;
    I.mel_t = I.alloc(G * 80); I.mel_c = I.alloc(G * 80); I.f0a = I.alloc(G * 512); I.f0b = I.alloc(G * 512);
    I.f0 = I.alloc(G); I.src = I.alloc(G * 480); I.sstft = I.alloc(18 * (G * 120 + 2));
    I.hx0 = I.alloc(G * 512);
    const size_t big = std::max(std::max((size_t)256 * 8 * G, (size_t)128 * 40 * G), (size_t)64 * (120 * G + 1)) + 64;
    I.bx = I.alloc(big); I.bxs = I.alloc(big); I.br = I.alloc(big); I.bt1 = I.alloc(big); I.bt2 = I.alloc(big);
    I.by = I.alloc(big);
    I.post = I.alloc(18 * (G * 120 + 2)); I.wav = I.alloc(G * 480);
    void* c = nullptr;
    cudaMalloc(&c, 9 * (G + 1) * 8 + 256);
    I.allocs.push_back(c);
    I.cum = (double*)c;
    I.phase = I.alloc(16);
    if (!err.empty()) return false;
    gen_cap = gen;
    if (std::getenv("MM_TTH_MEMLOG")) {
      size_t fr = 0, tot = 0;
      if (hipMemGetInfo(&fr, &tot) == hipSuccess) std::fprintf(stderr, "TTH_MEM render scratch %d tokens: used %zu MiB\n", gen, (tot - fr) >> 20);
    }
    return true;
  }
};

Renderer::Renderer() : p_(std::make_unique<Impl>()) {}
Renderer::~Renderer() {
  if (p_->prof_on)
    for (auto& kv : p_->prof_ms) std::fprintf(stderr, "TTH_PROFILE %s %.3f ms\n", kv.first.c_str(), kv.second);
  for (void* q : p_->allocs) cudaFree(q);
  if (p_->wdq) cudaFree(p_->wdq);
  if (p_->h_phase) cudaFreeHost(p_->h_phase);
  if (p_->blas) rocblas_destroy_handle(p_->blas);
  if (p_->st) cudaStreamDestroy(p_->st);
}
void* Renderer::stream() const { return (void*)p_->st; }

bool Renderer::init(const S3GenModel* model, int max_gen, std::string* err) {
  Impl& I = *p_;
  I.W = model->w();
  if (cudaStreamCreateWithFlags(&I.st, cudaStreamNonBlocking) != cudaSuccess) { *err = "stream create failed"; return false; }
  I.prof_on = std::getenv("MM_TTH_PROFILE") != nullptr;
  if (const char* a = std::getenv("MM_TTH_ATTN")) I.attn_fused_on = std::string(a) != "blas";
#if !defined(MM_HIP)
  cudaFuncSetAttribute(k_attn_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, kFaSmemFloats * sizeof(float));
#else
  hipFuncSetAttribute((const void*)k_attn_fused, hipFuncAttributeMaxDynamicSharedMemorySize, kFaSmemFloats * sizeof(float));
#endif
  if (rocblas_create_handle(&I.blas) != rocblas_status_success) { *err = "rocblas handle failed"; return false; }
  rocblas_set_stream(I.blas, I.st);
  rocblas_set_atomics_mode(I.blas, rocblas_atomics_not_allowed);  // deterministic
  I.gen_max = max_gen;
  if (I.W->q8_max && cudaMalloc((void**)&I.wdq, I.W->q8_max * 4) != cudaSuccess) { *err = "dequant scratch alloc failed"; return false; }
  cudaHostAlloc((void**)&I.h_phase, 64, cudaHostAllocDefault);
  // Scratch grows with the longest request served (reserve), as the baselines' allocators do; 128 tokens (~5 s) up front.
  if (!I.reserve(std::min(max_gen, 128))) { *err = I.err; return false; }
  return true;
}

bool Renderer::render(const int* tokens, int n, uint64_t seed, std::vector<float>* wav, std::string* err,
                      RenderTimes* times, const RenderInject* inject) {
  Impl& I = *p_;
  I.inj = inject;
  const S3Weights& W = *I.W;
  I.err.clear();
  if (n < 0 || n > I.gen_max) { *err = "too many speech tokens"; return false; }
  if (!I.reserve(n)) { *err = I.err; return false; }
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> toks;
  toks.reserve(W.prompt_token.size() + n + 3);
  toks.insert(toks.end(), W.prompt_token.begin(), W.prompt_token.end());
  for (int i = 0; i < n; ++i) toks.push_back(tokens[i]);
  for (int i = 0; i < 3; ++i) toks.push_back(SIL);
  const int Ttok = (int)toks.size(), Tm = 2 * Ttok, Tp = (int)W.prompt_token.size() * 2;
  const int Tg = Tm - Tp;
  bool ok = I.encoder(toks.data(), Ttok);
  if (ok && keep_debug) {
    last_mu.resize((size_t)Tm * 80);
    hipMemcpyAsync(last_mu.data(), I.mu, last_mu.size() * 4, hipMemcpyDeviceToHost, I.st);
  }
  auto sync_ms = [&](std::chrono::steady_clock::time_point a) {
    cudaStreamSynchronize(I.st);
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - a).count();
  };
  float t_enc = times ? sync_ms(t0) : 0.f;
  auto t1 = std::chrono::steady_clock::now();
  // noise z over all mel frames (prompt + generated), [Tm][80]
  if (ok && inject && inject->z)
    hipMemcpyAsync(I.xs, inject->z, (size_t)Tm * 80 * 4, hipMemcpyHostToDevice, I.st);
  else if (ok)
    hipLaunchKernelGGL(k_randn, dim3(nb(Tm * 80)), dim3(256), 0, I.st, I.xs, (long long)Tm * 80, seed, 1u, 1.0f);
  for (int s = 0; ok && s < 2; ++s) ok = I.estimator(Tm, Tp, s);
  // generated mel frames -> mel_t [Tg][80]
  if (ok) hipMemcpyAsync(I.mel_t, I.xs + (size_t)Tp * 80, (size_t)Tg * 80 * 4, hipMemcpyDeviceToDevice, I.st);
  if (ok && keep_debug) {
    last_mel.resize((size_t)Tg * 80);
    hipMemcpyAsync(last_mel.data(), I.mel_t, last_mel.size() * 4, hipMemcpyDeviceToHost, I.st);
  }
  float t_est = times ? sync_ms(t1) : 0.f;
  auto t2 = std::chrono::steady_clock::now();
  if (ok) ok = I.hift(Tg, seed, wav);
  if (ok && keep_debug) {
    last_f0.resize(Tg);
    hipMemcpyAsync(last_f0.data(), I.f0, Tg * 4, hipMemcpyDeviceToHost, I.st);
  }
  const cudaError_t e = cudaStreamSynchronize(I.st);
  if (ok && e != cudaSuccess) { I.err = std::string("render: ") + cudaGetErrorString(e); ok = false; }
  if (!ok) { *err = I.err; return false; }
  if (times) {
    times->encoder_ms = t_enc;
    times->estimator_ms = t_est;
    times->hift_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t2).count();
    times->total_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
}

}  // namespace tth
