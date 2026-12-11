// Mithi CUDA kernels (lane-owned: models/mithi/cuda). X tier: fp32 storage and arithmetic, no TF32, no fast-math.
// Every reduction runs in one fixed order that depends only on the reduced length (never on the batch size, the
// tile, or the grid), so a row's bytes are the same at B = 1 and B = 64 (batch invariance, plan 2.4).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace mk {

enum Act { ACT_NONE = 0, ACT_RELU = 1, ACT_GELU = 2, ACT_LEAKY02 = 3 };

// Y[m*ldy+n] = act(sum_k X[m*ldx+k] * W[n*K+k] + bias[n]) + R[m*ldr+n]: K in chunks of 256 (fmaf chain from 0 each),
// chunk partials added in ascending order. Small grids use a split-K form with identical bytes (needs the workspace;
// the caller owns it and only one thread may use gemm at a time).
void set_gemm_workspace(float* p, size_t floats);
void gemm(cudaStream_t s, const float* X, int ldx, const float* W, const float* bias, float* Y, int ldy, int M, int N,
          int K, int act, const float* R = nullptr, int ldr = 0);
// Gathered-row GEMM: row m reads X[rows[m]*ldx ...] (used for word vectors and per-token gathers)
void gemm_rows(cudaStream_t s, const float* X, int ldx, const int* rows, const float* W, const float* bias, float* Y,
               int ldy, int M, int N, int K, int act);

// Batch-invariant GEMV for M <= 64 rows (writer step): warp per output column, fixed order per K (see .cu).
void gemv_rows(cudaStream_t s, const float* X, int ldx, const float* W, const float* bias, float* Y, int ldy, int M,
               int N, int K, int act, const float* R = nullptr, int ldr = 0);
// Same with bf16-stored weights (exact for a bf16 checkpoint: identical results, half the weight bytes). K <= 1536.
void gemv_rows_bf16(cudaStream_t s, const float* X, int ldx, const unsigned short* W, const float* bias, float* Y,
                    int ldy, int M, int N, int K, int act, const float* R = nullptr, int ldr = 0);
// LayerNorm (layernorm_k order) fused into the bf16 GEMV: bit-identical to layernorm + gemv_rows_bf16. K <= 768.
void gemv_ln_rows_bf16(cudaStream_t s, const float* X, int ldx, const float* g, const float* gb, float eps,
                       const unsigned short* W, const float* bias, float* Y, int ldy, int M, int N, int K, int act);
// DFT tables for stft20/istft20 (call once per device before any decode)
void init_tables();

// LayerNorm over the last dim N (rows of length N, stride ldx / ldy), two-pass, fixed order.
void layernorm(cudaStream_t s, const float* X, int ldx, float* Y, int ldy, int M, int N, const float* g,
               const float* b, float eps);
// LayerNorm over channels of a channel-major [C][T] tensor (Kokoro LayerNorm), fused LeakyReLU(slope).
void layernorm_ch_leaky(cudaStream_t s, const float* X, float* Y, int C, int T, const float* g, const float* b,
                        float eps, float slope);

// Ragged full self-attention. qkv: [T][3D] (q | k | v), tokens of segment i are [off[i], off[i+1]).
// seg[t] = segment of token t. out: [T][D]. Head dim = D / H (64).
void attn_full(cudaStream_t s, const float* qkv, float* out, const int* off, const int* seg, int T, int D, int H);
// One query per row b against len[b] keys: q at q + b*ldq, keys K + b*kbs + j*D, values V + b*vbs + j*D.
// If append_k/v != null: first writes append_k/v (b*lda) at key index len[b]-1 (self-attention KV-cache append).
void attn_step(cudaStream_t s, const float* q, int ldq, const float* K, long long kbs, const float* V, long long vbs,
               const int* len, float* out, int ldo, int B, int D, int H, const float* append_k, const float* append_v,
               int lda, float* Kw, float* Vw);

// ---- writer (prosody) step ------------------------------------------------------------------------------
struct StepState {
  // per row (slot) b
  int* active;       // 1 = running
  int* tok;          // current token id
  int* encpos;       // index of the current encoder token
  int* enc_len;      // E
  int* t;            // decoder position of the current token
  int* jrng;         // draws consumed so far (multinomial calls) -> Philox offset 4*j
  int* jtmp;         // draws consumed including this step (committed by finish)
  int* prev_p5;
  int* prev_e3;
  int* row;          // [B][16] codes of this step (absolute layout, 13 used)
  int* enc_ids;      // [B][emax]
  int* codes_out;    // [B][tmax][13]
  int* dec_ids_out;  // [B][tmax]
  int* dec_map_out;  // [B][tmax]
  int* n_out;        // [B] tokens written
  unsigned long long* seed;  // [B]
  float* prev_e;     // [B][D] sum of the previous row's code embeddings (or `start`)
  float* esum;       // [B][D] this row's code embedding sum
  float* acc;        // [B][D] depth-head running input
  const unsigned char* pause;  // [256] pause-token table
  int emax, tmax, breath_id;
};
// x[b] = (H[b*emax + encpos[b]] + tok_emb[tok[b]]) + prev_e[b]
void step_input(cudaStream_t s, const StepState& st, const float* H, const float* tok_emb, float* x, int B, int D);
// one depth head's decision for every row: sample/argmax, code rules, acc += code_emb[a], esum += code_emb[a]
void head_decide(cudaStream_t s, const StepState& st, const float* logits, int ldl, int k, int C, const float* code_emb,
                 float inv_temp, int B, int D);
void step_finish(cudaStream_t s, const StepState& st, int B, int D);
// head logits GEMV + last-block decision for small B (same numbers as gemv_rows_bf16 + head_decide; counter[13] = 0)
void head_logits_lb(cudaStream_t s, const StepState& st, const float* hid, int ldh, const unsigned short* W2,
                    const float* b2, float* logits, int ldl, int k, int C, const float* code_emb, float inv_temp, int B,
                    int D, int* counter);
// head logits (K = 256, bf16 weights; same order as gemv_rows_bf16) + decision in one block per row
void head_logits_decide(cudaStream_t s, const StepState& st, const float* hid, int ldh, const unsigned short* W2,
                        const float* b2, int k, int C, const float* code_emb, float inv_temp, int B, int D);
// lenself[b] = t[b] + 1
void step_len(cudaStream_t s, const StepState& st, int* lenself, int B);

// torch-exact Exp(1) draw table check (tests): out[j*C + i] = q of element i in the j-th multinomial call
void expo_table(cudaStream_t s, unsigned long long seed, int jbase, int rows, int C, float* out);

// ---- glue ---------------------------------------------------------------------------------------------------
// x[t] = (tok_emb[ids[t]] + (has[t] ? wordp[wrow[t]] : no_word)) + (spk_emb[seg_spk[s]] + lang_emb[seg_lang[s]])
void writer_embed_ex(cudaStream_t s, const int* ids, const int* has, const int* wrow, const float* tok_emb,
                     const float* wordp, const float* no_word, const float* spk_emb, const float* lang_emb,
                     const int* seg, const int* seg_spk, const int* seg_lang, float* x, int T, int D);
// depthwise conv k7 pad 3 (+bias) per segment, then x += conv(x)  (writer enc_pos), ragged segments
void writer_pos(cudaStream_t s, const float* x, float* y, const float* w, const float* b, const int* off,
                const int* seg, int T, int D);
// ALBERT embeddings: (word[ids] + type[0]) + pos[t - off[seg]]  -> [T][E]
void bert_embed(cudaStream_t s, const int* ids, const int* off, const int* seg, const float* word, const float* type0,
                const float* pos, float* out, int T, int E);
// word vectors: out[w] = sum_{t: owner[t]==w} h[t] / max(cnt,1) (t ascending)
void word_pool(cudaStream_t s, const float* h, const int* owner, int Ttok, float* out, int W, int D);
// Kokoro text encoder embedding, channel-major out[c][t] = emb[ids[t]][c]
void embed_cm(cudaStream_t s, const int* ids, const float* emb, float* out, int T, int C);
// out[c][f] = x[c][tok_of_frame[f]]  (hard alignment h @ aln)
void expand_frames(cudaStream_t s, const float* x, int Tin, const int* tok_of_frame, float* out, int C, int F);
// Conv1d(1,1,k3,s2,p1): out[t] = b + sum_k w[k]*in[2t-1+k]  (zero padded)
void conv1_k3s2(cudaStream_t s, const float* in, int Lin, const float* w, const float* b, float* out, int Lout);
// copy rows into a channel slice: dst[(c0+c)*T + t] = src[c*T + t]
void copy_ch(cudaStream_t s, const float* src, float* dst, int C, int T, int c0);
// AdaIN fold with an affine InstanceNorm (w_in, b_in): scale = (1+g)*(rstd*w), shift = (1+g)*(b - mean*rstd*w) + beta
void adain_fold_affine(cudaStream_t s, const float* x, int C, int T, const float* gamma, const float* beta,
                       const float* w_in, const float* b_in, float eps, float* scale, float* shift);
// y = act(x*scale + shift) elementwise, act = leaky(slope)
void affine_leaky(cudaStream_t s, const float* x, float* y, int C, int T, const float* scale, const float* shift,
                  float slope);
// depthwise ConvTranspose1d(k3, s2, p1, op1): [C][T] -> [C][2T]
void dwconvT_k3s2(cudaStream_t s, const float* x, float* y, int C, int T, const float* w, const float* b);
// nearest x2 upsample in time + add into y: y[c][2t+r] = (y[c][2t+r]) ... used for the shortcut: y = up2(x)
void upsample2(cudaStream_t s, const float* x, float* y, int C, int T);
// Conv1d(cin, cout, K, stride, pad) generic small direct conv (noise_convs[0])
void conv_strided(cudaStream_t s, const float* x, int cin, int lin, const float* w, const float* b, float* y,
                  int cout, int lout, int K, int stride, int pad);
// y[c][0] = x[c][1], y[c][t+1] = x[c][t]  (ReflectionPad1d((1,0))), then y += r  (r: [C][T+1])
void reflpad1_add(cudaStream_t s, const float* x, float* y, int C, int T, const float* r);
// y = (a + b) + c then * scale
void add3_scale(cudaStream_t s, const float* a, const float* b, const float* c, float* y, size_t n, float scale);
void add_inplace(cudaStream_t s, float* y, const float* x, size_t n);

// ---- NSF source + STFT / iSTFT (n_fft 20, hop 5) -----------------------------------------------------------------
struct SineGenArgs {
  const float* f0;        // [F2] frame F0 (Hz, after pitch shift)
  int F2;                 // frames (2T)
  int L;                  // samples = 300 * F2
  unsigned long long seed;
  unsigned long long off0;  // Philox offset of torch.rand (4 * writer draws)
  int sm_count, max_threads_per_sm;  // torch's grid policy for randn_like
  const float* l_w;       // [9] l_linear weight
  const float* l_b;       // [1]
  float* rad;             // scratch [9][L]
  float* phase_ds;        // scratch [9][F2]
  float* sine;            // scratch [9][L]
  float* uv;              // scratch [L]
  float* har_src;         // out [L]
};
void sinegen_source(cudaStream_t s, const SineGenArgs& a);
// torch.stft(center reflect, hann periodic) -> har [22][frames]: rows 0..10 |X|, 11..21 angle
void stft20(cudaStream_t s, const float* x, int L, const float* window, float* har, int frames);
// spec = exp(x[0:11]), phase = sin(x[11:22]); istft -> out [5*(frames-1)]
void istft20(cudaStream_t s, const float* x, int frames, const float* window, float* out);

// cuFFT path (same FFT as the reference): windowed frames [frames][20] -> (caller: cufftExecR2C) -> polar har;
// istft: spec Z [frames][11] complex -> (caller: cufftExecC2R) -> overlap-add / window envelope
void stft_frames(cudaStream_t s, const float* x, int L, const float* win, float* fr, int frames);
void stft_polar(cudaStream_t s, const void* X, float* har, int frames);
void istft_spec(cudaStream_t s, const float* x, void* Z, int frames);
void istft_ola(cudaStream_t s, const float* y, int frames, const float* win, float* out);

// float [-1,1] audio -> PCM16 like the board: clip(rint(double(x)*32768), -32768, 32767)
void to_pcm16_host(const float* x, size_t n, int16_t* out);

}  // namespace mk
