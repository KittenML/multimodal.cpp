// Turbo CUDA engine: fp32 building blocks for the S3Gen render and Perth (X tier: fp32 FFMA, no TF32).
#pragma once
#include <vector>

#include "common.h"

namespace turbo {

enum Act { ACT_NONE = 0, ACT_SILU, ACT_GELU_ERF, ACT_MISH, ACT_LEAKY, ACT_ELU, ACT_TANH, ACT_ABS };

// y[M,N] = x[M,K] @ W[N,K]^T (nn.Linear weight layout), then + bias, then act (in place). Row-major.
void linear(Gpu& g, const float* x, int M, int K, const float* W, int N, const float* bias, float* y, Act act = ACT_NONE,
            float slope = 0.01f, int ldx = -1, int ldy = -1);
// y[M,N] += res (when res == y: residual add fused after the GEMM)
void linear_residual(Gpu& g, const float* x, int M, int K, const float* W, int N, const float* bias, float* y);

void bias_act(cudaStream_t st, float* y, int M, int N, int ldy, const float* bias, Act act, float slope);
void layernorm_rows(cudaStream_t st, const float* x, float* y, int M, int C, const float* g, const float* b, float eps);
// LayerNorm over channels of a [B,C,T] tensor at every (b,t), then Mish, then * (t < len[b]).
void ln_ch_mish_mask(cudaStream_t st, const float* x, float* y, int B, int C, int T, const float* g, const float* b,
                     float eps, const int* lens);
void transpose_bct_btc(cudaStream_t st, const float* x, float* y, int B, int C, int T);  // [B,C,T] -> [B,T,C]
void transpose_btc_bct(cudaStream_t st, const float* x, float* y, int B, int T, int C);  // [B,T,C] -> [B,C,T]
void mask_bct(cudaStream_t st, float* x, int B, int C, int T, const int* lens);           // x *= (t < len[b])
void mask_btc(cudaStream_t st, float* x, int B, int T, int C, const int* lens);
void add_inplace(cudaStream_t st, float* y, const float* x, size_t n);                     // y += x
void axpy_inplace(cudaStream_t st, float* y, const float* x, float a, size_t n);            // y = y + a * x
void scale_inplace(cudaStream_t st, float* y, float a, size_t n);
void add_channel_bias(cudaStream_t st, float* x, const float* cb, int B, int C, int T);     // x[b,c,t] += cb[b*C+c]
void act_inplace(cudaStream_t st, float* y, size_t n, Act act, float slope = 0.01f);

// 1-D convolutions in fp32, never TF32. Stride-1 and transposed layers run on the shared vck kernels; a 1-tap layer is a
// matrix product and goes to cuBLAS (pedantic) as it is; other strided layers and 4 taps are unfolded into columns first.
struct ConvSpec {
  int cin, cout, k, stride = 1, pad = 0, dil = 1;
  bool transposed = false;  // ConvTranspose1d (weight [cin, cout, k])
};
// Work a vck kernel does in the same pass: an activation on the input, and a tensor added to the output.
struct Fuse {
  int pre = 0;  // vck_pre
  float slope = 0.f;
  const float* alpha = nullptr;      // Snake, [cin]
  const float* inv_alpha = nullptr;  // [cin]
  const float* res = nullptr;        // [N, cout, Tout]; may be y
};
class Conv {
 public:
  // Output length for input length T.
  static int out_len(const ConvSpec& s, int T);
  // Copies one layer's weights (PyTorch layout) to the card in the layout run() reads. Owned by this object.
  const float* load(const ConvSpec& s, const float* host_w);
  // y[N,cout,Tout] = conv(x[N,cin,T]) + bias; w is what load() returned for s. Zero padding is s.pad on both sides.
  void run(Gpu& g, const ConvSpec& s, const float* w, const float* bias, const float* x, int N, int T, float* y,
           const Fuse& f = {});
  ~Conv();

 private:
  std::vector<float*> owned_;
  DBuf col_;  // unfolded input of the cuBLAS layers
  DBuf ws_;   // partial sums of a split vck convolution
};

// Estimator attention (full, per-row key length): q/k/v/o with element strides (b, h, t); head dim 64.
void attn_simt(cudaStream_t st, const float* q, const float* k, const float* v, float* o, const int* lens, int B,
               int H, int T, long sqb, long sqh, long sqt, long skb, long skh, long skt, long svb, long svh, long svt,
               long sob, long soh, long sot);

// Encoder rel-pos softmax: s[h,i,j] = (ac[h,i,j] + bd[h,i,T-1-i+j]) * scale, keys j >= len -> -inf; softmax in place
// into ac (rows i >= len are left as a uniform softmax over valid keys: they are masked later).
void relpos_softmax(cudaStream_t st, float* ac, const float* bd, int H, int T, int ldbd, int len, float scale);

// Elementwise helpers for the HiFT source and iSTFT.
void normal_fill(cudaStream_t st, float* x, size_t n, uint64_t seed, uint64_t offset);  // N(0,1), Philox
void uniform_fill(cudaStream_t st, float* x, size_t n, uint64_t seed, uint64_t offset); // U[0,1)

}  // namespace turbo

namespace turbo {
// Row-major batched GEMM: C[M,N] = op(A) op(B) (+ beta*C), strided over `batch`.
void gemm_rm(Gpu& g, bool ta, bool tb, int M, int N, int K, const float* A, int lda, long long sA, const float* B,
             int ldb, long long sB, float* C, int ldc, long long sC, int batch, float beta = 0.f);
// y[b, c, left + t] = x[b, c, t] * (t < len[b]) for t < T (lens may be null = no mask); zeros elsewhere.
void pad_mask_bct(cudaStream_t st, const float* x, float* y, int B, int C, int T, int left, int right, const int* lens);
// Embedding gather: y[b*T + t, :] = table[tok[b*T + t], :] * (t < len[b]); D columns.
void embed_rows(cudaStream_t st, const int* tok, const float* table, float* y, int B, int T, int D, const int* lens);
// Nearest x2 upsample along T then left zero pad: y[b,c,pad + t'] = x[b,c,t'/2]
void upsample2_pad_bct(cudaStream_t st, const float* x, float* y, int B, int C, int T, int left);
// y[b, :, :] = concat over channels of (x[b], mu[b], spk[b] broadcast over T, cond[b]); each 80 channels.
void concat_xmsc(cudaStream_t st, const float* x, const float* mu, const float* spk, const float* cond, float* y,
                 int B, int T);
void concat2_bct(cudaStream_t st, const float* a, const float* b, float* y, int B, int C, int T);  // [B,2C,T]
void add_head_bias(cudaStream_t st, const float* q, const float* bias, float* y, int T, int H, int ldq);  // y[t,h*64+d] = q + bias[h,d]
}  // namespace turbo
