// Kyutai TTS 1.6B CUDA kernels (Multimodal.cpp models/kyutai). bf16 X tier for the LM (fp32 norm statistics,
// fp32 softmax/sampler), fp32 for the Mimi codec. Launchers are host functions; every kernel takes the
// stream so the engine can capture them into CUDA graphs.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace kyc {

using bf16 = __nv_bfloat16;

// ---------------------------------------------------------------- LM (bf16)
struct EmbedArgs {
  const int32_t* offsets;   // [B] steps done per row
  const int32_t* tok_cache; // [B][Kq][CT]  Kq = 1 + n_q
  const int32_t* initial;   // [Kq]
  const int32_t* delays;    // [Kq]
  int Kq, CT, n_q, dim;
  const bf16* emb;          // [n_q][card+1][dim]
  int emb_rows;             // card + 1
  const bf16* text_t1;      // [text_rows][dim]
  const bf16* text_t2;
  int text_rows;            // text_card + 1 (demux modulus)
  const bf16* cond_sum;     // [dim]
  const int32_t* rowmap;    // nullptr = row r is slot r; else compact row r -> slot rowmap[r] (lead-only steps)
};
void embed(const EmbedArgs& a, int rows, bf16* x, cudaStream_t s);

// y = bf16(x * (alpha * rsqrt(eps + mean(x^2))))  (moshi rms_norm_f32)
void rmsnorm(const bf16* x, const float* alpha, float eps, bf16* y, int rows, int dim, cudaStream_t s);
// y = bf16(layer_norm(x) * w + b), fp32 statistics
void layernorm_bf16(const bf16* x, const float* w, const float* b, float eps, bf16* y, int rows, int dim, cudaStream_t s);

// Paged self-attention K/V (engine option kv_pages): 64 positions per page.
constexpr int kKvPageShift = 6;
constexpr int kKvPage = 1 << kKvPageShift;

// Split fused qkv [rows][3*H*D], apply interleaved RoPE (positions = offsets[row]) to q and k, write q to
// q_out [rows][H][D] and k, v to the ring cache at slot offsets[row] % cap: cache layout [B][H][cap][D].
// With ptab != nullptr the caches are page pools [pages][H][64][D] and ptab[row * ppr + slot / 64] the physical page.
// rowmap (all row-indexed kernels below): nullptr = compact row r is slot r; else per-slot state (offsets, caches,
// page table, voice, seeds) is read at slot rowmap[r] while activations / logits stay compact.
void qkv_rope_store(const bf16* qkv, const int32_t* offsets, int H, int D, float max_period, int cap,
                    bf16* q_out, bf16* k_cache, bf16* v_cache, int rows, cudaStream_t s, const int32_t* ptab = nullptr,
                    int ppr = 0, const int32_t* rowmap = nullptr);

// Single-query decode attention for the backbone ring: row r attends ring slots with valid positions
// (min(off+1, cap) keys). q [rows][H][D] -> out [rows][H*D].
void attn_ring(const bf16* q, const bf16* k_cache, const bf16* v_cache, const int32_t* offsets, int H, int D,
               int cap, bf16* out, int rows, cudaStream_t s, const int32_t* ptab = nullptr, int ppr = 0,
               const int32_t* rowmap = nullptr);

// Cross attention against per-row voice K/V (rows that share a voice read it once per block).
// kv_ptr[row] -> the voice's [L][2][H][Lc][D] block (k then v per layer); lc[row] = Lc; `layer` selects the layer.
// ws != nullptr enables split-K over the voice positions for small batches (ws: >= rows * H * 8 * (D + 2) floats).
void attn_cross(const bf16* q, const bf16* const* kv_ptr, const int32_t* lc, int layer, int H, int D, bf16* out,
                int rows, cudaStream_t s, float* ws = nullptr, const int32_t* rowmap = nullptr);

// Depformer: split qkv, write k/v at position kpos of cache [B][H][32][D], attend keys 0..kpos.
void dep_qkv_attn(const bf16* qkv, int H, int D, int kpos, int kcap, bf16* k_cache, bf16* v_cache, bf16* out,
                  int rows, cudaStream_t s);

// Small-M bf16 GEMV (decode rows <= 4): Y[m][n] = bf16(sum_k X[m][k] W[n][k] (+ Y[m][n] if accumulate)), fp32
// accumulation, one warp per output column, 16-byte weight loads. K % 256 == 0, ldx % 8 == 0. Returns false when the
// shape is not supported (the caller falls back to cuBLAS).
bool gemv_bf16(const bf16* X, int ldx, int M, int K, const bf16* W, int N, bf16* Y, int ldy, bool accumulate,
               cudaStream_t s);

// out[r][j] = bf16(silu(in[r][j]) * in[r][hidden + j])
void silu_mul(const bf16* in, int hidden, bf16* out, int rows, cudaStream_t s);

// Depformer input embedding added in place: h[r] = bf16(h[r] + e(tok[r])).
//   cb == 0: e = demux(text tok) from t1/t2 tables;  cb > 0: e = table[tok] (zero for tok < 0).
void dep_embed_add(bf16* h, const int32_t* tok, int tok_stride, const bf16* t1, const bf16* t2, int text_rows,
                   const bf16* table, int dim, int rows, cudaStream_t s);

// Top-k sampling (moshi sample_token: softmax(l/temp) -> topk -> exponential race), one block per row.
// logits bf16 [rows][ld]; seeds[row], counter = ctr[row]*64 + sub (per-row Philox stream, batch invariant).
// If forced != nullptr the forced token is written instead (teacher forcing for parity runs).
void sample_topk(const bf16* logits, int V, int ld, int k, float temp, const uint64_t* seeds, const int32_t* ctr,
                 int sub, const int32_t* forced, int forced_stride, int32_t* out, int out_stride, int rows,
                 cudaStream_t s, const int32_t* rowmap = nullptr);

// Token bookkeeping after a step (port of the prototype's _post): writes text_tok + audio (masked by the delay
// rule) into the token cache, advances offsets, and emits the delayed frame (Kq ids) per row.
struct PostArgs {
  int32_t* offsets; int32_t* tok_cache; int32_t* frame;   // frame [B][Kq]
  const int32_t* text_tok; const int32_t* audio_tok;     // [B], [B][dep_q]
  const int32_t* delays; int Kq, CT, dep_q, max_delay, delay_steps, zero_tok, ungen_tok;
  int use_depth;
  const uint8_t* adv_mask;  // nullptr = every row advances; else only rows with mask != 0 (lead-only steps)
  const int32_t* rowmap;    // nullptr = row r is slot r (offsets / token cache / frame per slot; tokens compact)
};
void post(const PostArgs& a, int rows, cudaStream_t s);

// ---------------------------------------------------------------- Mimi (fp32, channel-last [row][t][c])
void mimi_latent(const int32_t* frame, int frame_stride, int frame_off, const float* table, const float* bias,
                 int n_cb, int bins, int dim, float* out, int rows, cudaStream_t s);
void layernorm_f32(const float* x, const float* w, const float* b, float eps, float* y, int n, int dim,
                   cudaStream_t s);
// Mimi transformer attention: T new tokens per row at positions moff[row]*T + t; ring [B][H][cap][D] fp32.
// Writes k/v only for rows with mask != 0. q/k/v from qkv [rows*T][3*H*D]; out [rows*T][H*D].
void mimi_attn(const float* qkv, const int32_t* moff, const uint8_t* mask, int T, int H, int D, float max_period,
               int cap, float* k_cache, float* v_cache, float* out, int rows, cudaStream_t s);
void gelu_erf(float* x, size_t n, cudaStream_t s);
// x += ls[c] * y
void scale_residual(float* x, const float* y, const float* ls, size_t n, int dim, cudaStream_t s);
// XC[r][0:P] = state[r]; XC[r][P:P+T] = act(in[r]); act = ELU(alpha) if elu else identity.
void conv_prep(const float* in, const float* state, int P, int T, int C, int elu, float alpha, float* xc, int rows,
               cudaStream_t s);
// A[r*T+t][k*C + c] = XC[r][t + k*dil][c]
void im2col(const float* xc, int P, int T, int C, int K, int dil, float* A, int rows, cudaStream_t s);
// state[r][0:P] = XC[r][T:T+P] for rows with mask
void conv_state(const float* xc, int P, int T, int C, const uint8_t* mask, float* state, int rows, cudaStream_t s);
// y[i] = bias[c] (+ res[i])
void bias_init(float* y, const float* bias, const float* res, size_t n, int C, cudaStream_t s);
// y[i] = act(x[i])
void elu_copy(const float* x, float* y, size_t n, float alpha, cudaStream_t s);
// Streaming ConvTranspose1d overlap-add: Z [rows][T][K][Cout] -> y [rows][T*S][Cout] (+bias, +partial),
// partial [rows][K-S][Cout] updated for rows with mask.
void convtr_ola(const float* Z, const float* bias, int T, int K, int S, int Cout, float* partial, const uint8_t* mask,
                float* y, int rows, cudaStream_t s);
// Zero the per-slot streaming state of the given slots (reset on admission).
void zero_slots(float* base, size_t per_slot, const int32_t* slots, int n, cudaStream_t s);
void zero_slots_i32(int32_t* base, size_t per_slot, const int32_t* slots, int n, int32_t value, cudaStream_t s);
void mimi_advance(int32_t* moff, const uint8_t* mask, int rows, cudaStream_t s);

// ---------------------------------------------------------------- engine bookkeeping
constexpr int kMaxSlots = 64;
// Admission: reset the LM state of new slots (passed by value: no host buffer outlives the launch).
struct RowResetArgs {
  int n;
  int slot[kMaxSlots];
  uint64_t seed[kMaxSlots];
  const bf16* vptr[kMaxSlots];
  int32_t vlc[kMaxSlots];
};
void reset_rows(const RowResetArgs& a, int32_t* offsets, int32_t* tok_cache, int per_slot_tok, int32_t ungen,
                uint64_t* seeds, const bf16** vptr, int32_t* vlc, cudaStream_t s);
// Zero per-slot regions of up to 32 float/int buffers for up to 64 slots in one launch (Mimi state on admission).
struct ZeroArgs {
  int n_slots;
  int slot[kMaxSlots];
  int n_bufs;
  float* base[32];
  int64_t per_slot[32];
};
void zero_multi(const ZeroArgs& a, cudaStream_t s);
// audio_tok[r][from:] = value for rows < rows
void fill_tail(int32_t* audio_tok, int stride, int from, int32_t value, int rows, cudaStream_t s);
// s16 = clip(rint(x * 32768)) (numpy semantics of the reference server, float64 rounding)
void pcm_to_s16(const float* x, int16_t* y, size_t n, cudaStream_t s);
// Test hook: an illegal-address write (a sticky CUDA error) for the device-lost path.
void inject_fault(cudaStream_t s);

}  // namespace kyc
