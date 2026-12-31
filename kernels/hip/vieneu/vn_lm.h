// VieNeu-TTS v3 Turbo LM kernels for HIP (RDNA3 gfx11 WMMA). Launch wrappers.
//
// X tier = the vendor PyTorch reference's precision: bf16 weights, bf16 activations at every op boundary
// (each op's output is rounded to bf16 exactly where torch rounds it), fp32 accumulation inside ops.
// Every kernel takes device pointers only and reads per-row state (slot, position, codes) from device arrays,
// so a whole LM frame is capturable as one hipGraph per row bucket.
//
// Rows and slots: a frame graph runs R compact rows; row r serves slot slot_of[r]. Everything that must survive
// a change of the active row set (backbone hidden, positions, frame counts, sampler state, K/V) is indexed by
// slot; rows that only pad a bucket point at the scratch slot (index = max_rows), whose state is never read.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace vn {

typedef uint16_t bf16_t;

// Backbone (Qwen3-style) and local acoustic decoder geometry (pnnbao-ump/VieNeu-TTS-v3-Turbo @61b85e3d).
constexpr int kH = 768, kL = 12, kNQ = 12, kNKV = 4, kHD = 64, kFF = 3072, kQKV = kNQ * kHD + 2 * kNKV * kHD;  // 1280
constexpr int kAH = 8, kAHD = 96, kAFF = 2048, kAQKV = 3 * kH;  // 2304
constexpr int kNVQ = 16, kAV = 1024, kTV = 419, kTVP = 432, kLocalPos = 17;
constexpr int kRepWin = 64;
constexpr int kSGS = 5, kSGE = 6, kPadId = 1024;

enum Epi : int {
  EPI_BF16 = 0,    // y = bf16(acc)
  EPI_RESID = 1,   // y = bf16(r + bf16(acc))                  (torch: h = h + linear(x))
  EPI_SWIGLU = 2,  // y = bf16(bf16(silu(bf16(g))) * bf16(u)) (torch: act(gate(x)) * up(x)); W = [gate; up]
  EPI_F32R = 3,    // y(float) = float(bf16(acc))              (torch bf16 logits, then .float())
};

struct GemmArgs {
  const bf16_t* x;  // [m][ldx] bf16 activations (k contiguous)
  int ldx;
  int m;
  const bf16_t* w;  // [n (+n for SWIGLU)][k] bf16 weights (PyTorch Linear layout)
  int n;            // output columns (SWIGLU: per half)
  int k;
  void* y;          // bf16 or float [m][ldy]
  int ldy;
  const bf16_t* r;  // residual [m][ldr] (EPI_RESID; may alias y)
  int ldr;
  // Optional fused RMSNorm on the A operand (nw != nullptr): A = rmsnorm(x) over the k columns with weight nw, eps and
  // rounding mode nmode, computed in the GEMM prologue with exactly the arithmetic of rmsnorm() (one wave per row,
  // lane-strided sum of squares, wave butterfly, rsqrtf, same bf16 roundings), so results are bit-identical to
  // rmsnorm() followed by the plain GEMM, with one kernel less.
  const bf16_t* nw = nullptr;
  float eps = 0.f;
  int nmode = 0;
};
// nwk = waves per output tile that split K (fixed per call site: it is part of the arithmetic, never depends on m).
hipError_t gemm_bf16(hipStream_t s, const GemmArgs& a, int epi, int nwk);

// RMSNorm over n columns per row. mode 0: y = bf16(w * bf16(x * r)) (HF Qwen3RMSNorm and torch's composite
// rms_norm: two roundings); mode 1: y = bf16(x * r * w) (a fused kernel: one rounding). r = 1 / sqrt(mean(x^2) + eps).
// in_map / out_map (nullable): row i reads x row in_map[i] and writes y row out_map[i].
hipError_t rmsnorm(hipStream_t s, const bf16_t* x, int ldx, const bf16_t* w, bf16_t* y, int ldy, int m, int n,
                   float eps, int mode, const int* in_map, const int* out_map);

// Backbone attention for one layer. qkv [m][kQKV] (q | k | v). slot_of[m], pos_of[m]: KV slot and absolute position.
// history[slot] starts with bf16 [2][kL][kNKV][max_pos][kHD] (K, V). out: [m][kH].
// mode 0 = fused (one token per slot: q/k norm, RoPE,
// cache write, attend 0..pos), 1 = write only (prefill pass 1, q rotated in place), 2 = attend only (prefill pass 2).
// cs: [max_pos][64] float: cos (32) then sin (32) of each position, the vendor rotary values (bf16-exact).
hipError_t attn_backbone(hipStream_t s, bf16_t* qkv, int m, const int* slot_of, const int* pos_of, int layer,
                         const bf16_t* qn, const bf16_t* kn, uint8_t* const* history, int max_pos, bf16_t* out,
                         const float* cs, int mode, float eps);

// Local acoustic decoder attention for step s (s == 0: 2 tokens per row at positions 0, 1; else 1 token at s + 1).
// qkv [nr * S][kAQKV]; cache [slot][kAH][kLocalPos][kAHD] bf16; out [nr * S][kH]. rmode: q/k RMSNorm mode as above.
hipError_t attn_local(hipStream_t s, const bf16_t* qkv, int nr, int step, const int* slot_of, const bf16_t* qn,
                      const bf16_t* kn, bf16_t* kc, bf16_t* vc, bf16_t* out, float eps, int rmode);

// Prompt embeddings (vendor _build_inputs_embeds): e = text[id0]; e = bf16(e + audio[ch][id]) for each non-pad channel
// in order; e = bf16(e + anchor). ids [m][17] int32 (pad = 1024). anchor of token i: anchors + anchor_of[i] * kH
// (anchor_of[i] < 0 or anchors NULL: no anchor).
hipError_t embed_rows(hipStream_t s, const int* ids, int m, const bf16_t* etext, const bf16_t* eaudio,
                      const bf16_t* anchors, const int* anchor_of, bf16_t* x);
// Backbone input of the next frame for r compact rows: ids = [SGS, codes[r][0..15]]; anchor of slot_of[r]
// (slot_anchor[slot] < 0: none).
hipError_t embed_frame(hipStream_t s, const int* codes, int nr, const int* slot_of, const bf16_t* etext,
                       const bf16_t* eaudio, const bf16_t* anchors, const int* slot_anchor, bf16_t* x);
// Local decoder input of step s: s == 0 -> rows (2r, 2r + 1) = (h_slot[slot_of[r]] + pe[0], text[SGS] + pe[1]);
// s > 0 -> row r = audio[s - 1][codes[r][s - 1]] + pe[s + 1] (each add rounded to bf16).
hipError_t embed_local(hipStream_t s, int step, int nr, const int* slot_of, const bf16_t* h_slot, const int* codes,
                       const bf16_t* etext, const bf16_t* eaudio, const bf16_t* pe, bf16_t* x);

// Per-slot sampling state (device), indexed by slot.
struct SampState {
  const float* temperature;  // [slots]
  const int* top_k;          // [slots]
  const float* top_p;        // [slots]
  const float* penalty;      // [slots]
  const uint64_t* seed;      // [slots]: request seed
  const int* nframe;         // [slots]: frames generated so far by the row (the RNG counter and the ring index)
  int* counts;               // [slots][16][1024]
  int* ring;                 // [slots][16][kRepWin]
  const int* force;          // test only (nullable): [slots][16] codes to emit instead of sampling (teacher forcing)
  float* dump;               // test only (nullable): [rows][16][1024] raw logits (before penalty) per codebook
};
// vendor_stream sampler for codebook ch: penalty (window), nan_to_num, temperature, top-k, top-p on the full
// softmax, inverse-CDF draw from splitmix64(seed, frame, ch): the draw depends only on the request (seed, frame,
// codebook), never on the slot or the batch -> seeded determinism and batch invariance.
hipError_t sample(hipStream_t s, const float* logits, int nr, const int* slot_of, SampState st, int ch, int* codes);

// EOS (argmax of text logits [nr][kTVP] over kTV == 6) and frame bookkeeping per row r (slot = slot_of[r]):
// nframe[slot]++, pos_slot[slot] = min(pos_slot[slot] + 1, max_pos - 1), pos_of[r] = pos_slot[slot],
// status[r] = 1 if EOS or nframe >= cap[slot]. The scratch slot (== scratch) is reset to position 0, frame 0.
hipError_t frame_end(hipStream_t s, const float* tlogits, int nr, const int* slot_of, int* nframe, const int* cap,
                     int* pos_slot, int* pos_of, int max_pos, int* status, int scratch);

// Per-slot state set at admission (scatter of packed records; only the listed slots are touched).
struct SlotSet {
  int slot, nframe, cap, pos, anchor, top_k;
  float temp, top_p, pen;
  int pad;
  uint64_t seed;
};
struct SlotArrays {
  int *nframe, *cap, *pos, *anchor, *top_k;
  float *temp, *top_p, *pen;
  uint64_t* seed;
};
hipError_t set_slots(hipStream_t s, int n, const SlotSet* sets, SlotArrays a);

}  // namespace vn
