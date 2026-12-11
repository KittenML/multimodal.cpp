// C API of render_ops.cc (FP32 X-tier CPU ops on one pinned thread team). Activations are time-major [T][C].
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vcr vcr;
typedef struct vcr_lin vcr_lin;

vcr* vcr_create(int n_threads, const int* cpus);
void vcr_destroy(vcr* r);
int vcr_threads(const vcr* r);
// Optional approximation (aarch64 with BF16): linears and vcr_attention on BFMMLA with FP32 accumulation. -1 when unsupported.
int vcr_set_bf16(vcr* r, int on);
// Runs fn(ctx, begin, end, tid) on every team thread over an even split of [0, n).
int vcr_parallel_for(vcr* r, int n, void (*fn)(void* ctx, int b, int e, int tid), void* ctx);

vcr_lin* vcr_lin_create(const float* W, const float* b, int N, int K);  // W torch Linear [N][K]
vcr_lin* vcr_lin_create_q8(const unsigned char* W, const float* b, int N, int K);  // GGUF Q8_0 [N][K], K % 32 == 0
void vcr_lin_destroy(vcr_lin* L);
int vcr_lin_n(const vcr_lin* L);
int vcr_lin_k(const vcr_lin* L);
// Y = act(X W^T + b) (+ R); act 0 none, 1 gelu(erf), 2 mish, 3 silu, 4 leaky(0.01), 5 elu(1)
int vcr_linear(vcr* r, const vcr_lin* L, const float* X, int T, int ldx, float* Y, int ldy, const float* R, int act);
int vcr_im2col_causal(vcr* r, const float* X, int T, int C, int ksz, float* col);
int vcr_layernorm(vcr* r, const float* X, int T, int C, const float* w, const float* b, float* Y, int act,
                  const float* add_vec);
int vcr_layernorm_eps(vcr* r, const float* X, int T, int C, const float* w, const float* b, float eps, float* Y);
int vcr_attention(vcr* r, const float* QKV, int T, int H, int D, float* O);
// Conformer relative-position self-attention (espnet rel_pos, Transformer-XL bias u/v, rel_shift), all frames valid.
// QKV [T][3*H*64] (q|k|v), Pp [2T-1][H*64] = linear_pos(pos_emb), u/v [H][64]; out O [T][H*64].
int vcr_relpos_attention(vcr* r, const float* QKV, const float* Pp, const float* u, const float* v, int T, int H,
                         float* O);
int vcr_conv1d(vcr* r, const vcr_lin* L, const float* Xp, int T_out, int C, int K, int dil, int stride, float* Y,
               int ldy, const float* R);
int vcr_snake(vcr* r, const float* X, int T, int C, int ldx, const float* alpha, const float* inv, float* Y, int ldy);
int vcr_leaky(vcr* r, const float* X, int T, int C, int ldx, float slope, float* Y, int ldy);
int vcr_col2im_t(vcr* r, const float* Z, int T_in, int Co, int K, int stride, int pad, const float* bias, float* Y,
                 int T_out);

#ifdef __cplusplus
}
#endif
