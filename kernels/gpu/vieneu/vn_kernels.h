// kernels/gpu/vieneu/vn_kernels.h: VieNeu-TTS v3 Turbo CUDA kernels.
// X tier: bf16 backbone + local decoder (weights, activations, KV) with fp32 accumulation; fp32 codec, TF32 off.
// Every launcher takes the stream; nothing here allocates or synchronises, so all of it is CUDA-graph capturable.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vn {

using bf16 = __nv_bfloat16;

// ---------------------------------------------------------------- LM (bf16)
enum GemmEpi : int {
  EPI_STORE = 0,   // Y[m][n] = bf16(acc)
  EPI_RESID = 1,   // Y[m][n] = bf16(R[m][n] + bf16(acc))         (residual add, rounded like torch: two roundings)
  EPI_SWIGLU = 2,  // W rows interleaved [gate 16 | up 16]*: Y[m][n/2] = bf16(bf16(silu(bf16 g)) * bf16 u)
  EPI_F32 = 3,     // Yf[m][n] = float(bf16(acc))                 (logits: vendor .float() of a bf16 head)
};
// Y = X[M,K] * W[N,K]^T. bf16 in, fp32 accumulate on tensor cores, fixed k order per output element: a row's
// result does not depend on M or on the other rows (batch invariant). K % 32 == 0, N % 32 == 0, ldx % 8 == 0.
void gemm(const bf16* X, int ldx, const bf16* W, int M, int N, int K, int epi, void* Y, int ldy, const bf16* R,
          int ldr, cudaStream_t s);
// gemm with the RMSNorm of X fused into the A loads (nrm 1 = HF rounding, 2 = torch nn.RMSNorm rounding; weight nw,
// row length K): bit-identical to rmsnorm() then gemm(), one launch fewer.
void gemm_nrm(const bf16* X, int ldx, const bf16* W, int M, int N, int K, int epi, void* Y, int ldy, const bf16* R,
              int ldr, const bf16* nw, float eps, int nrm, cudaStream_t s);

// RMSNorm over rows of D. `hf` = HF Qwen3RMSNorm rounding (bf16(x*rs), then bf16(w*that)); else torch nn.RMSNorm
// (one rounding of x*rs*w). Rows with active != nullptr && active[row/rows_per_active]==0 are skipped.
void rmsnorm(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy, int M, int D, float eps, bool hf,
             cudaStream_t s);

struct BbAttnArgs {
  const bf16* qkv;      // [rows][1280] (q 12x64 | k 4x64 | v 4x64)
  const bf16* qn;       // [64]
  const bf16* kn;       // [64]
  bf16* kcache;         // layer base: slot s is [4][maxlen][64] at kcache + s * slot_stride
  bf16* vcache;
  size_t slot_stride;   // elements from one slot's keys to the next slot's
  const int* slot;      // [rows] slot of each row (decode: identity), prefill: all = the slot
  const int* pos;       // [rows] position of each row's token
  const uint8_t* active;  // [slots] or nullptr
  bf16* out;            // [rows][768]
  int rows, maxlen;
  float theta, eps;
};
// Decode / prefill attention for the 12-layer backbone: q/k RMSNorm (HF rounding), rotate-half RoPE in bf16 with
// the torch op-by-op roundings, K/V write at `pos`, causal attention over [0, pos]. One block per (row, kv head).
// `write_only`: only write K/V (prefill pass 1), `attend_only`: read q from qkv, K/V already written (pass 2).
void bb_attn(const BbAttnArgs& a, int mode, cudaStream_t s);  // mode 0 = write+attend, 1 = write only, 2 = attend only

struct LocAttnArgs {
  const bf16* qkv;      // [rows*ntok][2304] (q 8x96 | k 8x96 | v 8x96)
  const bf16* qn;       // [96]
  const bf16* kn;       // [96]
  bf16* kc;             // [rows][17][768]
  bf16* vc;
  bf16* out;            // [rows*ntok][768]
  int rows, ntok, p0;   // tokens p0 .. p0+ntok-1
  float eps;
};
void loc_attn(const LocAttnArgs& a, cudaStream_t s);

// Local-decoder step-0 input: x[2r] = bf16(h[r] + pos[0]), x[2r+1] = bf16(text_emb[sgs] + pos[1]).
void loc_embed0(const bf16* h, const bf16* text_emb, const bf16* pos_emb, int sgs, bf16* x, int rows, cudaStream_t s);

struct SampleArgs {
  const float* logits;      // [rows][ld] (bf16-rounded values)
  int ld;
  int ch;                   // codebook 0..15
  const float* temp;        // [slots]
  const int* topk;
  const float* topp;
  const float* pen;
  const uint64_t* seed;     // [slots]
  const int* rowframe;      // [slots] frames this row has generated before this frame
  uint8_t* counts;          // [slots][16][1024] repetition counts (window)
  int16_t* ring;            // [slots][16][window]
  int window;
  int* codes;               // [slots][16] this frame's codes
  // next local-decoder input: x[r] = bf16(audio_emb[ch][code] + pos_emb[ch+2]) (skipped when ch == 15)
  const bf16* audio_emb;    // [16][1024][768]
  const bf16* pos_emb;      // [17][768]
  bf16* next_x;             // [rows][768]
  const uint8_t* active;
  int rows;
  const int* force = nullptr;  // parity only: [rows][16] codes to emit instead of the sampled ones (-1 = sample)
};
// vendor_stream sampler (fused.py sample_gpu_rows + GpuRepHistory): penalty, nan_to_num, temperature, top-k
// threshold, full-row softmax normaliser, nucleus on the full distribution, draw, history update.
// RNG: Philox4x32-10(key = per-request seed, counter = (row frame, codebook)): reproducible at any batch size.
void sample(const SampleArgs& a, cudaStream_t s);

struct BookArgs {
  const float* text_logits;  // [rows][448] (419 used)
  int* codes;                // [slots][16]
  int16_t* codes_ring;       // [slots][ring][16]
  int ring;
  int* rowframe;             // [slots]
  const int* cap;            // [slots]
  uint8_t* finished;         // [slots]
  int* length;               // [slots]
  const uint8_t* active;
  const bf16* text_emb;      // [419][768]
  const bf16* audio_emb;     // [16][1024][768]
  const bf16* xvec;          // [slots][768] or nullptr
  bf16* x;                   // [rows][768] backbone input for the next step
  int* status;               // host-mapped [slots][4]: rowframe, finished, length, eos-frame
  int sgs, eos_id, rows;
};
void book(const BookArgs& a, cudaStream_t s);

// Backbone final norm (HF rounding) of x -> h, and len[slot] += 1 for active rows.
void bb_final(const bf16* x, const bf16* w, bf16* h, int* len, const uint8_t* active, int rows, float eps,
              cudaStream_t s);

// Prompt embedding of one row: tokens [0, n_text) are text ids (bf16(text_emb[id] + xvec)), the next n_ref rows
// are copied from the voice's precomputed reference-row embeddings.
void prompt_embed(const int* ids, int n_text, const bf16* text_emb, const bf16* xvec, const bf16* ref, int n_ref,
                  bf16* x, cudaStream_t s);
// Prefill epilogues for library GEMM outputs (bf16): y = bf16(r + g) and the interleaved SwiGLU of a gate/up GEMM.
void add_resid(const bf16* g, bf16* x, size_t n, cudaStream_t s);                      // x = bf16(x + g)
void swiglu_il(const bf16* gu, bf16* out, int M, int ffn, int group, cudaStream_t s);  // gu [M][2*ffn] interleaved
void fill_iota(int* p, int n, int base, cudaStream_t s);
void fill_int(int* p, int n, int v, cudaStream_t s);
void copy_row_bf16(const bf16* src, bf16* dst, int n, cudaStream_t s);

// ---------------------------------------------------------------- codec (fp32)
// Y[M][N] = X[M][K] * W[N][K]^T, fp32 FFMA, fixed k order per output (batch-invariant). K % 8 == 0.
void sgemm_nt(const float* X, const float* W, float* Y, int M, int N, int K, cudaStream_t s);
void sgemm_set_workspace(float* ws, size_t floats);  // K-split partials: >= ceil(K/256) * M * N floats
void rlfq_sum(const int* codes, int ntok, int nq, const float* table, float* z, cudaStream_t s);  // codes [ntok][16]
void add_bias_unpatch(const float* in, const float* bias, int ntok, int cin, int h, float* out, cudaStream_t s);
void unpatch(const float* in, int ntok, int cin, int h, float* out, cudaStream_t s);
void layernorm(const float* x, const float* w, const float* b, float* y, int M, int D, float eps, cudaStream_t s);
struct CodecAttnArgs {
  const float* qkv;     // [n*T][768]
  float* kring;         // stage-layer base: slot s is [4][cap][64] at kring + s * slot_stride
  float* vring;
  size_t slot_stride;   // elements from one slot's ring to the next slot's
  const int* slots;     // [n]
  const int* fdone;     // [slots+1] frames decoded before this call (position base = fdone*tpf)
  float* out;           // [n*T][256]
  int n, T, tpf, cap, ctx;
  float max_period;
};
void codec_rope_write(const CodecAttnArgs& a, float* qbuf, cudaStream_t s);
void codec_attn(const CodecAttnArgs& a, const float* qbuf, cudaStream_t s);
void scale_add(float* x, const float* y, const float* scale, int M, int D, cudaStream_t s);  // x += scale*y
void gelu(float* x, size_t n, cudaStream_t s);
void stereo_mean(const float* flat, int nsamp, float* mono, cudaStream_t s);  // mono[i] = (f[2i]+f[2i+1])/2
void fdone_add(int* fdone, const int* slots, int n, int k, cudaStream_t s);
// out[(b*k + j)][q] = ring[slots[b]][(first[b] + j) % R][q]
void gather_codes(const int16_t* ring, int R, const int* slots, const int* first, int n, int k, int* out,
                  cudaStream_t s);

}  // namespace vn
