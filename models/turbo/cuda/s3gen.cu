// Chatterbox Turbo S3Gen render, CUDA, X tier. See s3gen.h. Reference modules (chatterbox-tts 0.1.7, pinned in the
// board's adapters/requirements-turbo.lock.txt): s3gen/flow.py CausalMaskedDiffWithXvec.inference,
// transformer/upsample_encoder.py, flow_matching.py CausalConditionalCFM.basic_euler, decoder.py ConditionalDecoder,
// matcha/transformer.py BasicTransformerBlock, hifigan.py HiFTGenerator.inference/decode, f0_predictor.py.
#include "s3gen.h"

#include <cuda_runtime.h>
#include <mutex>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#include "ops.h"
#include "pack.h"
#include "vck/vck.h"

namespace turbo {

namespace {

constexpr int kVocab = 6561;
constexpr int kSil = 4299;
constexpr int kD = 512;      // encoder width
constexpr int kH = 8;        // heads (encoder and estimator)
constexpr int kFF = 2048;    // encoder FFN
constexpr int kC = 256;      // estimator width
constexpr int kTE = 1024;    // time embedding width
constexpr int kMel = 80;
constexpr int kUp = 480;     // HiFT samples per mel frame (8*5*3 * hop 4)
constexpr int kNH = 9;       // harmonics + fundamental

// ------------------------------------------------------------------ small kernels local to the renderer
__global__ void k_add_cbias(float* x, const float* __restrict__ v, int C, int T, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)((i / T) % C);
    x[i] = x[i] + v[c];
  }
}
__global__ void k_div(float* x, float d, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = x[i] / d;
}
__global__ void k_zero_rows_from(float* x, int T, int C, const int* __restrict__ lens, size_t total) {
  // x [B, T, C]: rows t >= len[b] -> 0
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const size_t row = i / C;
    const int b = (int)(row / T), t = (int)(row % T);
    if (t >= lens[b]) x[i] = 0.f;
  }
}
// x[t, :] *= s  (EspnetRelPositionalEncoding: x * sqrt(d_model))
__global__ void k_scale_n(float* x, float s, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = x[i] * s;
}
// rel-pos table: pe[k, :] for k = 0..2T-2 <-> relative position T-1-k; interleaved sin/cos (espnet)
__global__ void k_relpos_table(float* pe, int T, int D) {
  const int k = blockIdx.x;
  const float pos = (float)(T - 1 - k);
  for (int d = threadIdx.x; d < D / 2; d += blockDim.x) {
    const float div = expf((float)(2 * d) * -(logf(10000.0f) / (float)D));
    const float a = pos * div;
    pe[(size_t)k * D + 2 * d] = sinf(a);
    pe[(size_t)k * D + 2 * d + 1] = cosf(a);
  }
}
// cond[b, c, t] = prompt_feat[t, c] for t < Fp, else 0. ([B,80,T]); prompt_feat is [Fp][80]
__global__ void k_cond(float* cond, const float* __restrict__ pf, int Fp, int T, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i % T);
    const int c = (int)((i / T) % kMel);
    cond[i] = t < Fp ? pf[(size_t)t * kMel + c] : 0.f;
  }
}
// f0[t] = |sum_c w[c] x[c, t] + b|   x [C, T]
__global__ void k_f0_head(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                          float* f0, int C, int T) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  float s = 0.f;
  for (int c = 0; c < C; ++c) s = fmaf(x[(size_t)c * T + t], w[c], s);
  f0[t] = fabsf(s + b[0]);
}
// prefix sums of f0 over frames (double), one thread
__global__ void k_f0_prefix(const float* __restrict__ f0, double* pre, int Tm) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  double s = 0.0;
  for (int t = 0; t < Tm; ++t) {
    pre[t] = s;
    s += (double)f0[t];
  }
  pre[Tm] = s;
}
// Philox4x32-10, as ops.cu (counter-based)
__device__ __forceinline__ uint4 philox4(uint4 c, uint2 k) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const unsigned long long p0 = (unsigned long long)0xD2511F53u * c.x;
    const unsigned long long p1 = (unsigned long long)0xCD9E8D57u * c.z;
    c = make_uint4((uint32_t)(p1 >> 32) ^ c.y ^ k.x, (uint32_t)p1, (uint32_t)(p0 >> 32) ^ c.w ^ k.y, (uint32_t)p0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
__device__ __forceinline__ float philox_normal(uint64_t seed, uint32_t stream, uint64_t ctr) {
  const uint4 r = philox4(make_uint4((uint32_t)ctr, (uint32_t)(ctr >> 32), stream, 0u),
                          make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
  const float u1 = ((float)(r.x >> 8) + 1.0f) * (1.0f / 16777217.0f);
  const float u2 = (float)(r.y >> 8) * (1.0f / 16777216.0f);
  return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}
// SourceModuleHnNSF + SineGen (harmonic_num 8, sine_amp 0.1, noise_std 0.003, voiced threshold 10) fused:
// s[n] = tanh(sum_i w_i * sine_i[n] + b), sine_i = 0.1 sin(2 pi frac(cumsum f0_up*(i+1)/sr) + phase_i) * uv + noise
__global__ void k_source(const float* __restrict__ f0, const double* __restrict__ pre, const float* __restrict__ phases,
                         const float* __restrict__ lw, const float* __restrict__ lb, float* s, int Tm, uint64_t seed,
                         int no_noise) {
  const int L = Tm * kUp;
  for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < L; n += gridDim.x * blockDim.x) {
    const int fr = n / kUp, j = n % kUp;
    const float f = f0[fr];
    const float uv = f > 10.0f ? 1.f : 0.f;
    const float namp = uv * 0.003f + (1.f - uv) * (0.1f / 3.f);
    // cumulative cycles of the fundamental up to and including sample n
    const double cyc = (pre[fr] * (double)kUp + (double)(j + 1) * (double)f) / 24000.0;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kNH; ++i) {
      double c = cyc * (double)(i + 1);
      c = c - floor(c);
      const float theta = (float)(2.0 * 3.14159265358979323846 * c);
      float sw = 0.1f * sinf(theta + phases[i]);
      const float nz = no_noise ? 0.f : namp * philox_normal(seed, 0x736e6f69u + i, (uint64_t)n);
      sw = sw * uv + nz;
      acc = fmaf(lw[i], sw, acc);
    }
    s[n] = tanhf(acc + lb[0]);
  }
}
// torch.stft(x, 16, 4, 16, hann periodic, center=True, reflect) -> [18, F] (real rows 0..8, imag rows 9..17)
__global__ void k_stft16(const float* __restrict__ x, float* __restrict__ out, int L, int F) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= F) return;
  float buf[16];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    int j = m * 4 + n - 8;  // index into x with reflect padding of 8
    if (j < 0) j = -j;
    if (j >= L) j = 2 * (L - 1) - j;
    const float w = 0.5f - 0.5f * cospif((float)n / 8.0f);
    buf[n] = x[j] * w;
  }
#pragma unroll
  for (int f = 0; f <= 8; ++f) {
    float re = 0.f, im = 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int k = (f * n) & 15;
      const float c = cospif((float)k / 8.0f), s = sinpif((float)k / 8.0f);
      re = fmaf(buf[n], c, re);
      im = fmaf(-buf[n], s, im);
    }
    out[(size_t)f * F + m] = re;
    out[(size_t)(9 + f) * F + m] = im;
  }
}
// HiFT tail: mag = exp(x[0:9]) clip 100, phase = sin(x[9:18]); istft(16, 4, hann, center) ; clamp +-0.99; trim fade
__global__ void k_istft16(const float* __restrict__ x, float* __restrict__ y, int F, const float* __restrict__ fade,
                          int nfade) {
  const int N = 4 * (F - 1);
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N) return;
  const int tp = t + 8;
  float acc = 0.f, env = 0.f;
  int m0 = (tp - 15 + 3) / 4;
  if (tp - 15 < 0) m0 = 0;
  const int m1 = min(tp / 4, F - 1);
  for (int m = m0; m <= m1; ++m) {
    const int n = tp - 4 * m;
    if (n < 0 || n > 15) continue;
    // irfft of the onesided spectrum at sample n (imag of DC and Nyquist ignored)
    float v = 0.f;
#pragma unroll
    for (int f = 0; f <= 8; ++f) {
      float mag = expf(x[(size_t)f * F + m]);
      mag = mag > 100.0f ? 100.0f : mag;  // unlike fminf, keeps NaN for the check in engine.cc
      const float ph = sinf(x[(size_t)(9 + f) * F + m]);
      const float re = mag * cosf(ph), im = mag * sinf(ph);
      const int k = (f * n) & 15;
      const float c = cospif((float)k / 8.0f), s = sinpif((float)k / 8.0f);
      const float term = re * c - im * s;
      v += (f == 0 || f == 8) ? (f == 0 ? re : re * c) : 2.f * term;
    }
    v *= (1.0f / 16.0f);
    const float w = 0.5f - 0.5f * cospif((float)n / 8.0f);
    acc = fmaf(v, w, acc);
    env = fmaf(w, w, env);
  }
  float o = env > 1e-11f ? acc / env : 0.f;
  o = o > 0.99f ? 0.99f : o < -0.99f ? -0.99f : o;  // keeps NaN
  if (t < nfade) o = o * fade[t];
  y[t] = o;
}
// [C, T] -> [C, T+1] with ReflectionPad1d((1, 0))
__global__ void k_reflect_left1(const float* __restrict__ x, float* __restrict__ y, int C, int T) {
  const size_t total = (size_t)C * (T + 1);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(i / (T + 1)), t = (int)(i % (T + 1));
    y[i] = x[(size_t)c * T + (t == 0 ? 1 : t - 1)];
  }
}
inline int nb(size_t n) {
  size_t b = (n + 255) / 256;
  return (int)(b > 65535u * 8u ? 65535u * 8u : (b ? b : 1));
}

// ------------------------------------------------------------------ weights
struct Lin {
  const float* w = nullptr;  // [N, K] (nn.Linear)
  const float* b = nullptr;
  int n = 0, k = 0;
};
struct Conv1 {
  const float* w = nullptr;
  const float* b = nullptr;
  ConvSpec s;
};
struct LN {
  const float* g = nullptr;
  const float* b = nullptr;
};
struct EncLayer {
  Lin q, k, v, out, pos, w1, w2;
  const float* pbu = nullptr;  // pos_bias_u [8, 64]
  const float* pbv = nullptr;
  LN norm_mha, norm_ff;
};
struct Resnet {
  Conv1 c1, c2, res;
  LN ln1, ln2;
  Lin mlp;  // Mish -> Linear(1024, dout)
  int din = 0, dout = 0;
  float* tvec[2] = {nullptr, nullptr};  // mlp(t_emb) per Euler step, precomputed
};
struct TBlock {
  LN n1, n3;
  float* wqkv = nullptr;  // [1536, 256] = to_q;to_k;to_v (owned)
  Lin out, ff1, ff2;
};
struct EstBlock {
  Resnet rn;
  TBlock tb[4];
  Conv1 post;  // downsample / upsample CausalConv1d(256,256,3) (down/up blocks only)
};
// A conv on the shared vck FFMA kernels (core-gpu-kernels implementation): packed weights, fused prologue/epilogue.
struct VConv {
  float* wp = nullptr;  // packed (owned)
  const float* b = nullptr;
  int cin = 0, cout = 0, K = 0, dil = 1, pad = 0;
  bool transposed = false;
  Conv1 fb;             // the same layer on cuDNN (fallback when vck refuses a geometry)
};
struct ResBlockW {
  Conv1 c1[3], c2[3];
  VConv v1[3], v2[3];
  const float* a1[3];
  const float* a2[3];
  float* ia1[3];  // 1 / (alpha + 1e-9), the reference's op order, precomputed (owned)
  float* ia2[3];
};

std::string ks(const std::string& a, int i, const std::string& b) { return a + std::to_string(i) + b; }

}  // namespace

struct S3Gen::Impl {
  const Pack& pk;
  Gpu g;
  Conv conv;
  // encoder
  const float* emb = nullptr;  // input_embedding [6561, 512]
  Lin embed_lin, up_embed_lin, enc_proj;
  LN embed_ln, up_embed_ln, after_norm;
  Conv1 pl1, pl2, upconv;
  std::vector<EncLayer> enc, upenc;
  // estimator
  std::vector<EstBlock> blocks;  // 0 = down, 1..12 = mid, 13 = up
  Conv1 fin_conv, fin_proj;
  LN fin_ln;
  // voice
  std::vector<int> prompt_tok;
  int Fp = 0;
  const float* prompt_feat = nullptr;  // [Fp][80]
  const float* spk = nullptr;          // [80]
  // hift
  Conv1 f0c[5];
  Lin f0cls;
  const float* l_w = nullptr;
  const float* l_b = nullptr;
  Conv1 conv_pre, ups[3], sdown[3], conv_post;
  VConv vconv_pre, vups[3], vsdown2, vconv_post;
  ResBlockW srb[3], rb[9];
  std::vector<float> fade;  // 960
  float* d_fade = nullptr;
  // workspaces
  DBuf w[24];
  int* d_lens = nullptr;
  int* d_lens2 = nullptr;
  int* d_tok = nullptr;
  size_t tok_cap = 0;
  double* d_pre = nullptr;
  size_t pre_cap = 0;
  float* d_phase = nullptr;

  explicit Impl(const Pack& p) : pk(p) {}

  Lin lin(const std::string& n, bool bias = true) {
    Lin l;
    const HostTensor& t = pk.f32(n + ".weight");
    TB_CHECK(t.shape.size() == 2, n + ".weight is not 2-D");
    l.n = (int)t.shape[0];
    l.k = (int)t.shape[1];
    l.w = pk.dev(n + ".weight");
    if (bias) l.b = pk.dev(n + ".bias");
    return l;
  }
  Conv1 cv(const std::string& n, int stride, int pad, int dil, bool transposed = false, bool bias = true) {
    Conv1 c;
    const HostTensor& t = pk.f32(n + ".weight");
    TB_CHECK(t.shape.size() == 3, n + ".weight is not 3-D");
    c.s.cin = (int)(transposed ? t.shape[0] : t.shape[1]);
    c.s.cout = (int)(transposed ? t.shape[1] : t.shape[0]);
    c.s.k = (int)t.shape[2];
    c.s.stride = stride;
    c.s.pad = pad;
    c.s.dil = dil;
    c.s.transposed = transposed;
    c.w = pk.dev(n + ".weight");
    if (bias) c.b = pk.dev(n + ".bias");
    return c;
  }
  LN ln(const std::string& n) { return LN{pk.dev(n + ".weight"), pk.dev(n + ".bias")}; }
  std::vector<float*> owned;
  VConv vpack(const Conv1& c, const std::string& n) {
    VConv v;
    v.cin = c.s.cin; v.cout = c.s.cout; v.K = c.s.k; v.pad = c.s.pad; v.b = c.b; v.transposed = c.s.transposed;
    v.dil = c.s.transposed ? c.s.stride : c.s.dil;
    v.fb = c;
    const HostTensor& t = pk.f32(n + ".weight");
    const float* w = reinterpret_cast<const float*>(t.data);
    const size_t nf = v.transposed ? vck_convt1d_packed_floats(v.cin, v.cout, v.K, v.dil)
                                   : vck_conv1d_packed_floats(v.cin, v.cout, v.K);
    std::vector<float> hp(nf);
    if (v.transposed) vck_convt1d_pack(w, v.cin, v.cout, v.K, v.dil, hp.data());
    else vck_conv1d_pack(w, v.cin, v.cout, v.K, hp.data());
    TB_CUDA(cudaMalloc(&v.wp, nf * 4));
    TB_CUDA(cudaMemcpy(v.wp, hp.data(), nf * 4, cudaMemcpyHostToDevice));
    owned.push_back(v.wp);
    return v;
  }
  float* inv_alpha(const std::string& n) {
    const HostTensor& t = pk.f32(n);
    const float* a = reinterpret_cast<const float*>(t.data);
    std::vector<float> h(t.numel());
    for (size_t i = 0; i < h.size(); ++i) h[i] = 1.0f / (a[i] + 1e-9f);
    float* d = nullptr;
    TB_CUDA(cudaMalloc(&d, h.size() * 4));
    TB_CUDA(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    owned.push_back(d);
    return d;
  }
  bool use_vck = true;
  // y[cout][lout] = epi(conv(pre(x[cin][lin])));  res may alias y (read before write, same thread)
  void vconv(const VConv& v, const float* x, int lin, float* y, int lout, int pre, float slope = 0.f,
             const float* alpha = nullptr, const float* ia = nullptr, const float* res = nullptr) {
    vck_conv1d_args a{};
    a.x = x; a.x_bstride = (long long)v.cin * lin; a.y = y; a.y_bstride = (long long)v.cout * lout;
    a.wp = v.wp; a.bias = v.b; a.res = res; a.res_bstride = (long long)v.cout * lout; a.out_scale = 1.f;
    a.B = 1; a.cin = v.cin; a.cout = v.cout; a.lin = lin; a.lout = lout; a.K = v.K; a.dil = v.dil; a.pad = v.pad;
    a.transposed = v.transposed ? 1 : 0; a.pre = pre; a.slope = slope; a.alpha = alpha; a.inv_alpha = ia;
    const int rc = vck_conv1d(&a, g.st);
    if (rc == -3) {
      // vck refused this geometry (-3 = no kernel for the tile/tap mode it picked; seen with core-gpu-kernels c55c883
      // when a 16-column tile wins for a CONTIG-mode conv, cin <= 96). Same layer on the cuDNN path, as with
      // TURBO_VCK=0: pre-activation into scratch, conv + bias, then + residual.
      static std::once_flag once;
      std::call_once(once, [] { std::fprintf(stderr, "turbo: vck_conv1d -3, cuDNN fallback for refused shapes\n"); });
      ++vck_fallbacks;
      const float* xin = x;
      if (pre != VCK_PRE_NONE) {
        float* t = w[22].get((size_t)v.cin * lin);
        if (pre == VCK_PRE_SNAKE) {
          snake(g.st, x, t, alpha, v.cin, lin);
        } else {
          TB_CUDA(cudaMemcpyAsync(t, x, (size_t)v.cin * lin * 4, cudaMemcpyDeviceToDevice, g.st));
          act_inplace(g.st, t, (size_t)v.cin * lin, ACT_LEAKY, slope);
        }
        xin = t;
      }
      const size_t n = (size_t)v.cout * lout;
      float* out = res ? w[23].get(n) : y;
      conv.run(g, v.fb.s, v.fb.w, v.fb.b, xin, 1, lin, out);
      if (res) {
        if (res != y) TB_CUDA(cudaMemcpyAsync(y, res, n * 4, cudaMemcpyDeviceToDevice, g.st));
        add_inplace(g.st, y, out, n);
      }
      return;
    }
    TB_CHECK(rc == 0, "vck_conv1d failed: " + std::to_string(rc));
  }
  long long vck_fallbacks = 0;

  EncLayer enc_layer(const std::string& p) {
    EncLayer L;
    L.q = lin(p + "self_attn.linear_q");
    L.k = lin(p + "self_attn.linear_k");
    L.v = lin(p + "self_attn.linear_v");
    L.out = lin(p + "self_attn.linear_out");
    L.pos = lin(p + "self_attn.linear_pos", false);
    L.pbu = pk.dev(p + "self_attn.pos_bias_u");
    L.pbv = pk.dev(p + "self_attn.pos_bias_v");
    L.w1 = lin(p + "feed_forward.w_1");
    L.w2 = lin(p + "feed_forward.w_2");
    L.norm_mha = ln(p + "norm_mha");
    L.norm_ff = ln(p + "norm_ff");
    return L;
  }
  Resnet resnet(const std::string& p) {
    Resnet r;
    r.c1 = cv(p + "block1.block.0", 1, 0, 1);
    r.ln1 = ln(p + "block1.block.2");
    r.c2 = cv(p + "block2.block.0", 1, 0, 1);
    r.ln2 = ln(p + "block2.block.2");
    r.res = cv(p + "res_conv", 1, 0, 1);
    r.mlp = lin(p + "mlp.1");
    r.din = r.c1.s.cin;
    r.dout = r.c1.s.cout;
    return r;
  }
  TBlock tblock(const std::string& p) {
    TBlock t;
    t.n1 = ln(p + "norm1");
    t.n3 = ln(p + "norm3");
    const HostTensor& q = pk.f32(p + "attn1.to_q.weight", {512, kC});
    const HostTensor& k = pk.f32(p + "attn1.to_k.weight", {512, kC});
    const HostTensor& v = pk.f32(p + "attn1.to_v.weight", {512, kC});
    TB_CHECK(!pk.has(p + "attn1.to_q.bias"), "estimator attention has a q bias (unexpected)");
    TB_CUDA(cudaMalloc(&t.wqkv, (size_t)1536 * kC * 4));
    TB_CUDA(cudaMemcpy(t.wqkv, q.data, q.bytes, cudaMemcpyHostToDevice));
    TB_CUDA(cudaMemcpy(t.wqkv + 512 * kC, k.data, k.bytes, cudaMemcpyHostToDevice));
    TB_CUDA(cudaMemcpy(t.wqkv + 1024 * kC, v.data, v.bytes, cudaMemcpyHostToDevice));
    t.out = lin(p + "attn1.to_out.0");
    t.ff1 = lin(p + "ff.net.0.proj");
    t.ff2 = lin(p + "ff.net.2");
    return t;
  }
  ResBlockW resblock(const std::string& p, int k) {
    ResBlockW r;
    const int dil[3] = {1, 3, 5};
    for (int j = 0; j < 3; ++j) {
      r.c1[j] = cv(ks(p + "convs1.", j, ""), 1, (k * dil[j] - dil[j]) / 2, dil[j]);
      r.c2[j] = cv(ks(p + "convs2.", j, ""), 1, (k - 1) / 2, 1);
      r.a1[j] = pk.dev(ks(p + "activations1.", j, ".alpha"));
      r.a2[j] = pk.dev(ks(p + "activations2.", j, ".alpha"));
      r.v1[j] = vpack(r.c1[j], ks(p + "convs1.", j, ""));
      r.v2[j] = vpack(r.c2[j], ks(p + "convs2.", j, ""));
      r.ia1[j] = inv_alpha(ks(p + "activations1.", j, ".alpha"));
      r.ia2[j] = inv_alpha(ks(p + "activations2.", j, ".alpha"));
    }
    return r;
  }

  int prio = 0;
  int role = 0;  // 0 = flow + vocoder, 1 = flow only, 2 = vocoder only (skips the other stage's device state)
  void load() {
    g.init(64u << 20, prio);
    const std::string F = "s3.flow.", E = "s3.flow.encoder.", D = "s3.flow.decoder.estimator.", M = "s3.mel2wav.";
    if (role != 2) load_flow(F, E, D);
    if (role != 1) load_hift(M);
    TB_CUDA(cudaMalloc(&d_lens, 256 * sizeof(int)));
    TB_CUDA(cudaMalloc(&d_lens2, 256 * sizeof(int)));
    TB_CUDA(cudaMalloc(&d_phase, 16 * sizeof(float)));
    g.sync();
  }
  void load_flow(const std::string& F, const std::string& E, const std::string& D) {
    emb = pk.dev(F + "input_embedding.weight");
    TB_CHECK(pk.f32(F + "input_embedding.weight").shape[0] == kVocab, "speech vocab != 6561");
    embed_lin = lin(E + "embed.out.0");
    embed_ln = ln(E + "embed.out.1");
    pl1 = cv(E + "pre_lookahead_layer.conv1", 1, 0, 1);
    pl2 = cv(E + "pre_lookahead_layer.conv2", 1, 0, 1);
    for (int i = 0; i < 6; ++i) enc.push_back(enc_layer(ks(E + "encoders.", i, ".")));
    upconv = cv(E + "up_layer.conv", 1, 0, 1);
    up_embed_lin = lin(E + "up_embed.out.0");
    up_embed_ln = ln(E + "up_embed.out.1");
    for (int i = 0; i < 4; ++i) upenc.push_back(enc_layer(ks(E + "up_encoders.", i, ".")));
    after_norm = ln(E + "after_norm");
    enc_proj = lin(F + "encoder_proj");
    // estimator
    {
      EstBlock b;
      b.rn = resnet(D + "down_blocks.0.0.");
      for (int j = 0; j < 4; ++j) b.tb[j] = tblock(ks(D + "down_blocks.0.1.", j, "."));
      b.post = cv(D + "down_blocks.0.2", 1, 0, 1);
      blocks.push_back(b);
    }
    for (int i = 0; i < 12; ++i) {
      EstBlock b;
      b.rn = resnet(ks(D + "mid_blocks.", i, ".0."));
      for (int j = 0; j < 4; ++j) b.tb[j] = tblock(ks(D + "mid_blocks.", i, ".1.") + std::to_string(j) + ".");
      blocks.push_back(b);
    }
    {
      EstBlock b;
      b.rn = resnet(D + "up_blocks.0.0.");
      for (int j = 0; j < 4; ++j) b.tb[j] = tblock(ks(D + "up_blocks.0.1.", j, "."));
      b.post = cv(D + "up_blocks.0.2", 1, 0, 1);
      blocks.push_back(b);
    }
    TB_CHECK(blocks[0].rn.din == 320 && blocks[13].rn.din == 512, "estimator channel layout differs from 320/256/512");
    fin_conv = cv(D + "final_block.block.0", 1, 0, 1);
    fin_ln = ln(D + "final_block.block.2");
    fin_proj = cv(D + "final_proj", 1, 0, 1);
    precompute_time();
    // voice
    const HostTensor& pt = pk.get("voice.prompt_token");
    TB_CHECK(pt.dtype == "I32", "voice.prompt_token must be I32");
    prompt_tok.assign(reinterpret_cast<const int*>(pt.data), reinterpret_cast<const int*>(pt.data) + pt.numel());
    const HostTensor& pf = pk.f32("voice.prompt_feat");
    TB_CHECK(pf.shape.size() == 2 && pf.shape[1] == kMel, "voice.prompt_feat must be [F, 80]");
    Fp = (int)pf.shape[0];
    prompt_feat = pk.dev("voice.prompt_feat");
    spk = pk.dev("voice.spk_cond");
  }
  void load_hift(const std::string& M) {
    for (int i = 0; i < 5; ++i) f0c[i] = cv(ks(M + "f0_predictor.condnet.", 2 * i, ""), 1, 1, 1);
    f0cls = lin(M + "f0_predictor.classifier");
    l_w = pk.dev(M + "m_source.l_linear.weight");
    l_b = pk.dev(M + "m_source.l_linear.bias");
    conv_pre = cv(M + "conv_pre", 1, 3, 1);
    const int ur[3] = {8, 5, 3}, uk[3] = {16, 11, 7};
    for (int i = 0; i < 3; ++i) ups[i] = cv(ks(M + "ups.", i, ""), ur[i], (uk[i] - ur[i]) / 2, 1, true);
    sdown[0] = cv(M + "source_downs.0", 15, 7, 1);
    sdown[1] = cv(M + "source_downs.1", 3, 1, 1);
    sdown[2] = cv(M + "source_downs.2", 1, 0, 1);
    const int sk[3] = {7, 7, 11}, rk[3] = {3, 7, 11};
    for (int i = 0; i < 3; ++i) srb[i] = resblock(ks(M + "source_resblocks.", i, "."), sk[i]);
    for (int i = 0; i < 9; ++i) rb[i] = resblock(ks(M + "resblocks.", i, "."), rk[i % 3]);
    conv_post = cv(M + "conv_post", 1, 3, 1);
    {
      const char* e = std::getenv("TURBO_VCK");
      use_vck = !(e && e[0] == '0');
    }
    vconv_pre = vpack(conv_pre, M + "conv_pre");
    for (int i = 0; i < 3; ++i) vups[i] = vpack(ups[i], ks(M + "ups.", i, ""));
    vsdown2 = vpack(sdown[2], M + "source_downs.2");
    vconv_post = vpack(conv_post, M + "conv_post");
    const HostTensor& tf = pk.f32("s3.trim_fade");
    fade.assign(reinterpret_cast<const float*>(tf.data), reinterpret_cast<const float*>(tf.data) + tf.numel());
    d_fade = const_cast<float*>(pk.dev("s3.trim_fade"));
  }

  // t/r time embeddings of the two meanflow Euler steps, mixed, then every resnet's mlp(t) (constant per step).
  void precompute_time() {
    const float ts[3] = {0.f, 0.5f, 1.f};
    Lin l1 = lin("s3.flow.decoder.estimator.time_mlp.linear_1");
    Lin l2 = lin("s3.flow.decoder.estimator.time_mlp.linear_2");
    const float* mix = pk.dev("s3.flow.decoder.estimator.time_embed_mixer.weight");
    float* d_sin = nullptr;
    float* d_h = nullptr;
    float* d_te = nullptr;
    float* d_cat = nullptr;
    float* d_mixed = nullptr;
    float* d_mish = nullptr;
    TB_CUDA(cudaMalloc(&d_sin, 2 * 320 * 4));
    TB_CUDA(cudaMalloc(&d_h, 2 * kTE * 4));
    TB_CUDA(cudaMalloc(&d_te, 2 * kTE * 4));
    TB_CUDA(cudaMalloc(&d_cat, 2 * kTE * 4));
    TB_CUDA(cudaMalloc(&d_mixed, kTE * 4));
    TB_CUDA(cudaMalloc(&d_mish, kTE * 4));
    // cudaMemcpy of the weights may return before their last bytes are on the card, and g.st does not wait for them.
    TB_CUDA(cudaStreamSynchronize(nullptr));
    for (int step = 0; step < 2; ++step) {
      float host[2 * 320];
      for (int which = 0; which < 2; ++which) {  // 0 = t, 1 = r
        const float tv = ts[step + which];
        const float e = (float)(std::log(10000.0) / (160 - 1));
        for (int k = 0; k < 160; ++k) {
          const float fr = std::exp((float)k * -e);
          const float a = 1000.0f * tv * fr;
          host[which * 320 + k] = std::sin(a);
          host[which * 320 + 160 + k] = std::cos(a);
        }
      }
      // On the stream that reads it. A plain cudaMemcpy is not ordered with g.st: step 1's table could land before step
      // 0 had read its own, or after step 1 had read, and every sound of this load was then wrong or near silent.
      TB_CUDA(cudaMemcpyAsync(d_sin, host, sizeof host, cudaMemcpyHostToDevice, g.st));
      linear(g, d_sin, 2, 320, l1.w, kTE, l1.b, d_h, ACT_SILU);
      linear(g, d_h, 2, kTE, l2.w, kTE, l2.b, d_te);
      // cat([t_emb, r_emb]) is exactly d_te viewed as one row of 2048
      linear(g, d_te, 1, 2 * kTE, mix, kTE, nullptr, d_mixed);
      TB_CUDA(cudaMemcpyAsync(d_mish, d_mixed, kTE * 4, cudaMemcpyDeviceToDevice, g.st));
      act_inplace(g.st, d_mish, kTE, ACT_MISH);
      for (auto& b : blocks) {
        Resnet& r = b.rn;
        if (!r.tvec[step]) TB_CUDA(cudaMalloc(&r.tvec[step], r.dout * 4));
        linear(g, d_mish, 1, kTE, r.mlp.w, r.dout, r.mlp.b, r.tvec[step]);
      }
    }
    g.sync();
    cudaFree(d_sin); cudaFree(d_h); cudaFree(d_te); cudaFree(d_cat); cudaFree(d_mixed); cudaFree(d_mish);
  }

  // ---------------------------------------------------------------- encoder (one row; T tokens)
  // x [T, 512] in/out
  void enc_layer_fwd(const EncLayer& L, float* x, int T, const float* pe /*[2T-1, 512]*/) {
    cudaStream_t st = g.st;
    float* n = w[0].get((size_t)T * kD);
    float* q = w[1].get((size_t)T * kD);
    float* k = w[2].get((size_t)T * kD);
    float* v = w[3].get((size_t)T * kD);
    float* p = w[4].get((size_t)(2 * T - 1) * kD);
    float* qu = w[5].get((size_t)T * kD);
    float* qv = w[6].get((size_t)T * kD);
    float* ac = w[7].get((size_t)kH * T * T);
    float* bd = w[8].get((size_t)kH * T * (2 * T - 1));
    float* o = w[9].get((size_t)T * kD);
    float* ff = w[10].get((size_t)T * kFF);
    layernorm_rows(st, x, n, T, kD, L.norm_mha.g, L.norm_mha.b, 1e-12f);
    linear(g, n, T, kD, L.q.w, kD, L.q.b, q);
    linear(g, n, T, kD, L.k.w, kD, L.k.b, k);
    linear(g, n, T, kD, L.v.w, kD, L.v.b, v);
    linear(g, pe, 2 * T - 1, kD, L.pos.w, kD, nullptr, p);
    add_head_bias(st, q, L.pbu, qu, T, kH, kD);
    add_head_bias(st, q, L.pbv, qv, T, kH, kD);
    // ac[h] = qu_h k_h^T  [T, T];  bd[h] = qv_h p_h^T  [T, 2T-1]
    gemm_rm(g, false, true, T, T, 64, qu, kD, 64, k, kD, 64, ac, T, (long long)T * T, kH);
    gemm_rm(g, false, true, T, 2 * T - 1, 64, qv, kD, 64, p, kD, 64, bd, 2 * T - 1, (long long)T * (2 * T - 1), kH);
    relpos_softmax(st, ac, bd, kH, T, 2 * T - 1, T, 0.125f);
    // o[:, h] = probs_h v_h
    gemm_rm(g, false, false, T, 64, T, ac, T, (long long)T * T, v, kD, 64, o, kD, 64, kH);
    linear_residual(g, o, T, kD, L.out.w, kD, L.out.b, x);
    layernorm_rows(st, x, n, T, kD, L.norm_ff.g, L.norm_ff.b, 1e-12f);
    linear(g, n, T, kD, L.w1.w, kFF, L.w1.b, ff, ACT_SILU);
    linear_residual(g, ff, T, kFF, L.w2.w, kD, L.w2.b, x);
  }

  // tokens (prompt + generated + SIL) -> mu [T2 = 2T, 80] time-major
  void encoder_row(const int* d_tokens, int T, float* mu) {
    cudaStream_t st = g.st;
    float* x = w[11].get((size_t)T * kD);
    float* x2 = w[12].get((size_t)T * kD);
    float* xt = w[13].get((size_t)(T + 3) * kD);
    float* yt = w[14].get((size_t)(2 * T + 4) * kD);
    float* pe = w[15].get((size_t)(4 * T) * kD);
    embed_rows(st, d_tokens, emb, x2, 1, T, kD, nullptr);   // input_embedding(token) * mask (mask = 1 here)
    linear(g, x2, T, kD, embed_lin.w, kD, embed_lin.b, x);   // embed.out.0
    layernorm_rows(st, x, x, T, kD, embed_ln.g, embed_ln.b, 1e-5f);
    k_scale_n<<<nb((size_t)T * kD), 256, 0, st>>>(x, std::sqrt((float)kD), (size_t)T * kD);
    // pre-lookahead: transpose -> pad right 3 -> conv1 (k4) -> leaky -> pad left 2 -> conv2 (k3) -> transpose -> + x
    transpose_btc_bct(st, x, x2, 1, T, kD);                   // [512, T]
    pad_mask_bct(st, x2, xt, 1, kD, T, 0, 3, nullptr);        // [512, T+3]
    conv.run(g, pl1.s, pl1.w, pl1.b, xt, 1, T + 3, x2);       // [512, T]
    act_inplace(st, x2, (size_t)T * kD, ACT_LEAKY, 0.01f);
    pad_mask_bct(st, x2, xt, 1, kD, T, 2, 0, nullptr);        // [512, T+2]
    conv.run(g, pl2.s, pl2.w, pl2.b, xt, 1, T + 2, x2);       // [512, T]
    transpose_bct_btc(st, x2, xt, 1, kD, T);                  // [T, 512]
    add_inplace(st, x, xt, (size_t)T * kD);                   // outputs + inputs  (== inputs + outputs)
    // rel-pos table for T
    k_relpos_table<<<2 * T - 1, 128, 0, st>>>(pe, T, kD);
    for (auto& L : enc) enc_layer_fwd(L, x, T, pe);
    // up layer: [T,512] -> [512,T] -> nearest x2 -> pad left 4 -> conv k5 -> [512, 2T] -> [2T, 512]
    const int T2 = 2 * T;
    transpose_btc_bct(st, x, x2, 1, T, kD);
    upsample2_pad_bct(st, x2, yt, 1, kD, T, 4);               // [512, 2T+4]
    float* u = w[16].get((size_t)T2 * kD);
    float* u2 = w[17].get((size_t)T2 * kD);
    conv.run(g, upconv.s, upconv.w, upconv.b, yt, 1, T2 + 4, u);  // [512, 2T]
    transpose_bct_btc(st, u, u2, 1, kD, T2);                  // [2T, 512]
    linear(g, u2, T2, kD, up_embed_lin.w, kD, up_embed_lin.b, u);
    layernorm_rows(st, u, u, T2, kD, up_embed_ln.g, up_embed_ln.b, 1e-5f);
    k_scale_n<<<nb((size_t)T2 * kD), 256, 0, st>>>(u, std::sqrt((float)kD), (size_t)T2 * kD);
    k_relpos_table<<<2 * T2 - 1, 128, 0, st>>>(pe, T2, kD);
    for (auto& L : upenc) enc_layer_fwd(L, u, T2, pe);
    layernorm_rows(st, u, u2, T2, kD, after_norm.g, after_norm.b, 1e-5f);
    linear(g, u2, T2, kD, enc_proj.w, kMel, enc_proj.b, mu);  // [2T, 80]
  }

  // ---------------------------------------------------------------- estimator (batched, [B, C, T] / [B, T, C])
  // CausalBlock1D: y = mish(LN_c(conv3(pad_left2(x * mask)))) * mask
  void causal_block(const Conv1& c, const LN& l, const float* x, float* y, int B, int Cin, int T, const int* lens) {
    float* xp = w[18].get((size_t)B * Cin * (T + 2));
    pad_mask_bct(g.st, x, xp, B, Cin, T, 2, 0, lens);
    conv.run(g, c.s, c.w, c.b, xp, B, T + 2, y);
    ln_ch_mish_mask(g.st, y, y, B, c.s.cout, T, l.g, l.b, 1e-5f, lens);
  }
  // out = block2(block1(x) + mlp(t)) + res_conv(x * mask)      x [B, din, T] -> out [B, dout, T]
  void resnet_fwd(const Resnet& r, int step, const float* x, float* out, int B, int T, const int* lens) {
    float* h = w[19].get((size_t)B * r.dout * T);
    float* h2 = w[20].get((size_t)B * r.dout * T);
    float* xm = w[21].get((size_t)B * r.din * T);
    causal_block(r.c1, r.ln1, x, h, B, r.din, T, lens);
    const size_t n = (size_t)B * r.dout * T;
    k_add_cbias<<<nb(n), 256, 0, g.st>>>(h, r.tvec[step], r.dout, T, n);
    causal_block(r.c2, r.ln2, h, h2, B, r.dout, T, lens);
    pad_mask_bct(g.st, x, xm, B, r.din, T, 0, 0, lens);
    conv.run(g, r.res.s, r.res.w, r.res.b, xm, B, T, out);
    add_inplace(g.st, out, h2, n);  // res + h  (== h + res)
  }
  // x [B*T, 256] time-major, in place
  void tblock_fwd(const TBlock& tb, float* x, int B, int T, const int* lens) {
    const int M = B * T;
    float* n = w[22].get((size_t)M * kC);
    float* qkv = w[23].get((size_t)M * 1536);
    float* o = w[0].get((size_t)M * 512);
    float* ff = w[1].get((size_t)M * 1024);
    layernorm_rows(g.st, x, n, M, kC, tb.n1.g, tb.n1.b, 1e-5f);
    linear(g, n, M, kC, tb.wqkv, 1536, nullptr, qkv);
    const long sb = (long)T * 1536;
    attn_simt(g.st, qkv, qkv + 512, qkv + 1024, o, lens, B, kH, T, sb, 64, 1536, sb, 64, 1536, sb, 64, 1536,
              (long)T * 512, 64, 512);
    linear_residual(g, o, M, 512, tb.out.w, kC, tb.out.b, x);
    layernorm_rows(g.st, x, n, M, kC, tb.n3.g, tb.n3.b, 1e-5f);
    linear(g, n, M, kC, tb.ff1.w, 1024, tb.ff1.b, ff, ACT_GELU_ERF);
    linear_residual(g, ff, M, 1024, tb.ff2.w, kC, tb.ff2.b, x);
  }
  // dxdt [B, 80, T] = estimator(x, mask, mu, t, spks, cond, r)
  void estimator(int step, const float* xin, const float* mu, const float* spkb, const float* cond, float* dxdt,
                 int B, int T, const int* lens) {
    cudaStream_t st = g.st;
    float* a = w[2].get((size_t)B * 512 * T);
    float* bbuf = w[3].get((size_t)B * 512 * T);
    float* skip = w[4].get((size_t)B * kC * T);
    float* tm = w[5].get((size_t)B * kC * T);
    concat_xmsc(st, xin, mu, spkb, cond, a, B, T);  // [B, 320, T]
    for (int bi = 0; bi < 14; ++bi) {
      const EstBlock& blk = blocks[bi];
      const float* in = a;
      if (bi == 13) {  // up block: cat([x, skip]) on channels
        concat2_bct(st, a, skip, bbuf, B, kC, T);
        in = bbuf;
      }
      resnet_fwd(blk.rn, step, in, tm, B, T, lens);           // tm [B, 256, T]
      float* xt = (bi == 13) ? a : bbuf;
      transpose_bct_btc(st, tm, xt, B, kC, T);                // [B, T, 256]
      for (int j = 0; j < 4; ++j) tblock_fwd(blk.tb[j], xt, B, T, lens);
      transpose_btc_bct(st, xt, tm, B, T, kC);                // [B, 256, T]
      if (bi == 0) {
        TB_CUDA(cudaMemcpyAsync(skip, tm, (size_t)B * kC * T * 4, cudaMemcpyDeviceToDevice, st));
      }
      if (bi == 0 || bi == 13) {  // CausalConv1d(256,256,3) on x * mask
        float* xp = w[18].get((size_t)B * kC * (T + 2));
        pad_mask_bct(st, tm, xp, B, kC, T, 2, 0, lens);
        conv.run(g, blk.post.s, blk.post.w, blk.post.b, xp, B, T + 2, a);
      } else {
        TB_CUDA(cudaMemcpyAsync(a, tm, (size_t)B * kC * T * 4, cudaMemcpyDeviceToDevice, st));
      }
    }
    causal_block(fin_conv, fin_ln, a, tm, B, kC, T, lens);
    pad_mask_bct(st, tm, bbuf, B, kC, T, 0, 0, lens);
    conv.run(g, fin_proj.s, fin_proj.w, fin_proj.b, bbuf, B, T, dxdt);
    mask_bct(st, dxdt, B, kMel, T, lens);
  }

  // ---------------------------------------------------------------- HiFT (one row)
  void resblock_fwd(const ResBlockW& r, float* x, int C, int T) {
    float* t1 = w[19].get((size_t)C * T);
    float* t2 = w[20].get((size_t)C * T);
    if (use_vck) {
      // xt = conv1(snake1(x)) + b1 ; x = (conv2(snake2(xt)) + b2) + x   (Snake fused as the conv prologue)
      for (int j = 0; j < 3; ++j) {
        vconv(r.v1[j], x, T, t2, T, VCK_PRE_SNAKE, 0.f, r.a1[j], r.ia1[j]);
        vconv(r.v2[j], t2, T, x, T, VCK_PRE_SNAKE, 0.f, r.a2[j], r.ia2[j], x);
      }
      return;
    }
    for (int j = 0; j < 3; ++j) {
      snake(g.st, x, t1, r.a1[j], C, T);
      conv.run(g, r.c1[j].s, r.c1[j].w, r.c1[j].b, t1, 1, T, t2);
      snake(g.st, t2, t1, r.a2[j], C, T);
      conv.run(g, r.c2[j].s, r.c2[j].w, r.c2[j].b, t1, 1, T, t2);
      add_inplace(g.st, x, t2, (size_t)C * T);  // xt + x
    }
  }
  void hift_row(const float* mel /*[80, Tm]*/, int Tm, RenderJob& job) {
    cudaStream_t st = g.st;
    // f0 predictor
    float* fa = w[0].get((size_t)512 * Tm);
    float* fb = w[1].get((size_t)512 * Tm);
    conv.run(g, f0c[0].s, f0c[0].w, f0c[0].b, mel, 1, Tm, fa);
    act_inplace(st, fa, (size_t)512 * Tm, ACT_ELU);
    for (int i = 1; i < 5; ++i) {
      conv.run(g, f0c[i].s, f0c[i].w, f0c[i].b, fa, 1, Tm, fb);
      act_inplace(st, fb, (size_t)512 * Tm, ACT_ELU);
      std::swap(fa, fb);
    }
    float* f0 = w[2].get(Tm + 16);
    k_f0_head<<<(Tm + 127) / 128, 128, 0, st>>>(fa, f0cls.w, f0cls.b, f0, 512, Tm);
    if ((size_t)Tm + 1 > pre_cap) {
      if (d_pre) cudaFree(d_pre);
      pre_cap = (size_t)Tm + 1024;
      TB_CUDA(cudaMalloc(&d_pre, pre_cap * sizeof(double)));
    }
    k_f0_prefix<<<1, 1, 0, st>>>(f0, d_pre, Tm);
    // phases: harmonic 0 fixed at 0, others U(-pi, pi) per request
    float ph[16] = {0};
    if (!job.inject_no_source_noise) {
      uint64_t s = job.seed * 0x9E3779B97F4A7C15ull + 0x5851F42D4C957F2Dull;
      for (int i = 1; i < kNH; ++i) {
        s ^= s >> 33; s *= 0xff51afd7ed558ccdull; s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ull; s ^= s >> 33;
        const double u = (double)(s >> 11) * (1.0 / 9007199254740992.0);
        ph[i] = (float)(-3.14159265358979323846 + u * 2.0 * 3.14159265358979323846);
        s += 0x632BE59BD9B4E019ull;
      }
    }
    TB_CUDA(cudaMemcpyAsync(d_phase, ph, sizeof ph, cudaMemcpyHostToDevice, st));
    const int L = Tm * kUp;
    float* src = w[3].get(L);
    k_source<<<std::min(nb(L), 4096), 256, 0, st>>>(f0, d_pre, d_phase, l_w, l_b, src, Tm, job.seed,
                                                   job.inject_no_source_noise ? 1 : 0);
    const int Fs = L / 4 + 1;
    float* sst = w[4].get((size_t)18 * Fs);
    k_stft16<<<(Fs + 127) / 128, 128, 0, st>>>(src, sst, L, Fs);
    // decode
    float* x = w[5].get((size_t)512 * Tm);
    if (use_vck) vconv(vconv_pre, mel, Tm, x, Tm, VCK_PRE_NONE);
    else conv.run(g, conv_pre.s, conv_pre.w, conv_pre.b, mel, 1, Tm, x);
    int C = 512, T = Tm;
    float* xa = w[6].get((size_t)256 * (Tm * 8 + 8));
    float* xb = w[7].get((size_t)128 * (Tm * 40 + 8));
    float* xc = w[8].get((size_t)64 * (Tm * 120 + 8));
    float* bufs[3] = {xa, xb, xc};
    for (int i = 0; i < 3; ++i) {
      if (!use_vck) act_inplace(st, x, (size_t)C * T, ACT_LEAKY, 0.1f);
      const int To = Conv::out_len(ups[i].s, T);
      float* y = bufs[i];
      auto up = [&](float* dst) {
        if (use_vck) vconv(vups[i], x, T, dst, To, VCK_PRE_LEAKY, 0.1f);
        else conv.run(g, ups[i].s, ups[i].w, ups[i].b, x, 1, T, dst);
      };
      if (i == 2) {
        float* tmp = w[9].get((size_t)ups[i].s.cout * To);
        up(tmp);
        k_reflect_left1<<<nb((size_t)ups[i].s.cout * (To + 1)), 256, 0, st>>>(tmp, y, ups[i].s.cout, To);
        T = To + 1;
      } else {
        up(y);
        T = To;
      }
      C = ups[i].s.cout;
      // source branch
      float* si = w[10].get((size_t)C * T);
      const int Ts = Conv::out_len(sdown[i].s, Fs);
      TB_CHECK(Ts == T, "HiFT source length mismatch");
      if (use_vck && i == 2) vconv(vsdown2, sst, Fs, si, Ts, VCK_PRE_NONE);
      else conv.run(g, sdown[i].s, sdown[i].w, sdown[i].b, sst, 1, Fs, si);
      resblock_fwd(srb[i], si, C, T);
      add_inplace(st, y, si, (size_t)C * T);  // x + si
      // xs = sum of the 3 resblocks, / 3
      float* xs = w[11].get((size_t)C * T);
      float* tmp = w[12].get((size_t)C * T);
      for (int j = 0; j < 3; ++j) {
        float* dst = j == 0 ? xs : tmp;
        TB_CUDA(cudaMemcpyAsync(dst, y, (size_t)C * T * 4, cudaMemcpyDeviceToDevice, st));
        resblock_fwd(rb[i * 3 + j], dst, C, T);
        if (j > 0) add_inplace(st, xs, tmp, (size_t)C * T);
      }
      k_div<<<nb((size_t)C * T), 256, 0, st>>>(xs, 3.0f, (size_t)C * T);
      x = xs;
      // keep x alive: copy into the stage buffer for the next iteration's input
      TB_CUDA(cudaMemcpyAsync(y, xs, (size_t)C * T * 4, cudaMemcpyDeviceToDevice, st));
      x = y;
    }
    float* post = w[13].get((size_t)18 * T);
    if (use_vck) {
      vconv(vconv_post, x, T, post, T, VCK_PRE_LEAKY, 0.01f);
    } else {
      act_inplace(st, x, (size_t)C * T, ACT_LEAKY, 0.01f);
      conv.run(g, conv_post.s, conv_post.w, conv_post.b, x, 1, T, post);
    }
    const int N = 4 * (T - 1);
    TB_CHECK(N == L, "HiFT output length mismatch");
    float* wav = w[14].get(N);
    k_istft16<<<(N + 255) / 256, 256, 0, st>>>(post, wav, T, d_fade, (int)fade.size());
    job.wav.resize(N);
    TB_CUDA(cudaMemcpyAsync(job.wav.data(), wav, (size_t)N * 4, cudaMemcpyDeviceToHost, st));
    if (job.want_debug) {
      job.dbg_f0.resize(Tm);
      TB_CUDA(cudaMemcpyAsync(job.dbg_f0.data(), f0, (size_t)Tm * 4, cudaMemcpyDeviceToHost, st));
    }
    g.sync();
  }

  // ---------------------------------------------------------------- whole render
  void flow(std::vector<RenderJob*>& jobs, RenderStats* stats) {
    const int B = (int)jobs.size();
    if (B == 0) return;
    TB_CHECK(B <= 64, "render batch too large");
    cudaStream_t st = g.st;
    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0, st);
    const int Np = (int)prompt_tok.size();
    std::vector<int> T(B), T2(B), lens(B);
    int Tmax = 0;
    for (int b = 0; b < B; ++b) {
      T[b] = Np + (int)jobs[b]->tokens.size() + 3;
      T2[b] = 2 * T[b];
      TB_CHECK(T2[b] > Fp, "render: no generated frames");
      Tmax = std::max(Tmax, T2[b]);
    }
    // tokens
    size_t ntok = 0;
    for (int b = 0; b < B; ++b) ntok += T[b];
    if (ntok > tok_cap) {
      if (d_tok) cudaFree(d_tok);
      tok_cap = ntok + 4096;
      TB_CUDA(cudaMalloc(&d_tok, tok_cap * sizeof(int)));
    }
    std::vector<int> htok;
    htok.reserve(ntok);
    for (int b = 0; b < B; ++b) {
      htok.insert(htok.end(), prompt_tok.begin(), prompt_tok.end());
      for (int t : jobs[b]->tokens) {
        TB_CHECK(t >= 0 && t < kVocab, "render: token out of range");
        htok.push_back(t);
      }
      for (int i = 0; i < 3; ++i) htok.push_back(kSil);
    }
    TB_CUDA(cudaMemcpyAsync(d_tok, htok.data(), ntok * sizeof(int), cudaMemcpyHostToDevice, st));
    // encoder per row -> mu_bct [B, 80, Tmax] (zero padded)
    static thread_local DBuf mu_btc, mu_bct, z, xbuf, dx, cond, spkb;
    float* mbct = mu_bct.get((size_t)B * kMel * Tmax);
    TB_CUDA(cudaMemsetAsync(mbct, 0, (size_t)B * kMel * Tmax * 4, st));
    size_t off = 0;
    for (int b = 0; b < B; ++b) {
      float* mrow = mu_btc.get((size_t)T2[b] * kMel);
      encoder_row(d_tok + off, T[b], mrow);
      off += T[b];
      // [T2, 80] -> [80, T2] into the padded row (ld Tmax): transpose then pad copy
      float* tr = xbuf.get((size_t)kMel * T2[b]);
      transpose_btc_bct(st, mrow, tr, 1, T2[b], kMel);
      TB_CUDA(cudaMemcpy2DAsync(mbct + (size_t)b * kMel * Tmax, Tmax * 4, tr, T2[b] * 4, T2[b] * 4, kMel,
                                cudaMemcpyDeviceToDevice, st));
      if (jobs[b]->want_debug) {
        jobs[b]->dbg_mu.resize((size_t)T2[b] * kMel);
        TB_CUDA(cudaMemcpyAsync(jobs[b]->dbg_mu.data(), mrow, (size_t)T2[b] * kMel * 4, cudaMemcpyDeviceToHost, st));
      }
    }
    cudaEventRecord(e1, st);
    // CFM: z ~ N(0,1) [B, 80, Tmax] (per row Philox keyed by the seed), 2 Euler steps, t = 0, 0.5, 1
    for (int b = 0; b < B; ++b) lens[b] = T2[b];
    TB_CUDA(cudaMemcpyAsync(d_lens, lens.data(), B * sizeof(int), cudaMemcpyHostToDevice, st));
    float* x = z.get((size_t)B * kMel * Tmax);
    for (int b = 0; b < B; ++b) {
      float* xr = x + (size_t)b * kMel * Tmax;
      if (!jobs[b]->inject_z.empty()) {
        TB_CHECK(jobs[b]->inject_z.size() == (size_t)kMel * T2[b], "inject_z has the wrong size");
        TB_CUDA(cudaMemcpy2DAsync(xr, Tmax * 4, jobs[b]->inject_z.data(), T2[b] * 4, T2[b] * 4, kMel,
                                  cudaMemcpyHostToDevice, st));
      } else {
        normal_fill(st, xr, (size_t)kMel * Tmax, jobs[b]->seed, 0x7a00000000ull);
      }
    }
    mask_bct(st, x, B, kMel, Tmax, d_lens);
    float* cnd = cond.get((size_t)B * kMel * Tmax);
    k_cond<<<nb((size_t)B * kMel * Tmax), 256, 0, st>>>(cnd, prompt_feat, Fp, Tmax, (size_t)B * kMel * Tmax);
    float* sp = spkb.get((size_t)B * kMel);
    for (int b = 0; b < B; ++b)
      TB_CUDA(cudaMemcpyAsync(sp + (size_t)b * kMel, spk, kMel * 4, cudaMemcpyDeviceToDevice, st));
    float* d = dx.get((size_t)B * kMel * Tmax);
    for (int step = 0; step < 2; ++step) {
      estimator(step, x, mbct, sp, cnd, d, B, Tmax, d_lens);
      axpy_inplace(st, x, d, 0.5f, (size_t)B * kMel * Tmax);  // x = x + dt * dxdt, dt = 0.5
    }
    cudaEventRecord(e2, st);
    g.sync();
    float ms_enc = 0, ms_est = 0;
    cudaEventElapsedTime(&ms_enc, e0, e1);
    cudaEventElapsedTime(&ms_est, e1, e2);
    // generated mel x[:, :, Fp:T2] per row -> host (the vocoder stage may run on another thread / stream)
    for (int b = 0; b < B; ++b) {
      const int Tm = T2[b] - Fp;
      jobs[b]->mel.resize((size_t)kMel * Tm);
      TB_CUDA(cudaMemcpy2DAsync(jobs[b]->mel.data(), Tm * 4, x + (size_t)b * kMel * Tmax + Fp, Tmax * 4, Tm * 4, kMel,
                                cudaMemcpyDeviceToHost, st));
    }
    g.sync();
    for (int b = 0; b < B; ++b)
      if (jobs[b]->want_debug) jobs[b]->dbg_mel = jobs[b]->mel;
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    if (stats) {
      stats->encoder_ms += ms_enc;
      stats->estimator_ms += ms_est;
      stats->rows += B;
    }
  }

  // HiFT + trim fade for one row whose mel is in job.mel ([80][Tm] host)
  void vocode(RenderJob& job, RenderStats* stats) {
    const double h0 = now_s();
    const int Tm = (int)(job.mel.size() / kMel);
    TB_CHECK(Tm > 0 && job.mel.size() == (size_t)kMel * Tm, "vocode: no mel");
    static thread_local DBuf melbuf;
    float* mel = melbuf.get((size_t)kMel * Tm);
    TB_CUDA(cudaMemcpyAsync(mel, job.mel.data(), (size_t)kMel * Tm * 4, cudaMemcpyHostToDevice, g.st));
    hift_row(mel, Tm, job);
    if (stats) stats->hift_ms += (now_s() - h0) * 1e3;
  }
};

S3Gen::S3Gen(const Pack& pack, int stream_priority, int role) : p_(new Impl(pack)) {
  p_->prio = stream_priority;
  p_->role = role;
  p_->load();
}
S3Gen::~S3Gen() {
  if (p_) {
    for (auto& b : p_->blocks)
      for (auto& t : b.tb) cudaFree(t.wqkv);
    for (auto& b : p_->blocks) {
      cudaFree(b.rn.tvec[0]);
      cudaFree(b.rn.tvec[1]);
    }
    for (float* q : p_->owned) cudaFree(q);
    cudaFree(p_->d_lens); cudaFree(p_->d_lens2); cudaFree(p_->d_tok); cudaFree(p_->d_pre); cudaFree(p_->d_phase);
  }
}
int S3Gen::prompt_tokens() const { return (int)p_->prompt_tok.size(); }
int S3Gen::prompt_frames() const { return p_->Fp; }
void S3Gen::render(std::vector<RenderJob*>& jobs, RenderStats* stats) {
  p_->flow(jobs, stats);
  for (auto* j : jobs) p_->vocode(*j, stats);
}
void S3Gen::flow(std::vector<RenderJob*>& jobs, RenderStats* stats) { p_->flow(jobs, stats); }
void S3Gen::vocode(RenderJob& job, RenderStats* stats) { p_->vocode(job, stats); }
Gpu& S3Gen::gpu() { return p_->g; }

}  // namespace turbo
