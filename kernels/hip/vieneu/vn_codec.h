// MOSS-Audio-Tokenizer-Nano streaming decoder kernels for HIP (fp32 = the X tier: the vendor codec runs fp32),
// Layout is token-major everywhere: a stage's activations are [rows * T][D] with T = frames * tpf.
// Same math as the vendor's MossAudioTokenizerDecodeSession (and the initial ring-KV prototype codec_p0.py):
// per-row ring K/V caches written in place, all frames of a call in one pass, live rows only.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace vnc {

constexpr int kD = 256, kHeads = 4, kHd = 64, kFF = 1024, kNQ = 16, kCB = 1024, kRvq = 512, kCodeDim = 768;
constexpr int kSamplesPerFrame = 3840;

enum Epi : int { E_NONE = 0, E_BIAS = 1, E_GELU = 2, E_RESID_SCALE = 3 };

// C[m][n] = epi(sum_k A[m][k] * W[n][k]); W is a PyTorch Linear weight [n][k]. E_BIAS: + bias[n];
// E_GELU: exact erf GELU; E_RESID_SCALE: C = R + scale[n] * acc (R may alias C).
hipError_t sgemm(hipStream_t s, const float* A, int lda, int m, const float* W, int n, int k, float* C, int ldc,
                 int epi, const float* vec, const float* R, int ldr);

// nn.LayerNorm(256, eps) with affine, one wave per token.
hipError_t layernorm(hipStream_t s, const float* x, int m, const float* w, const float* b, float* y, float eps);

// RLFQ decode: emb[r * K + f][c] = sum_{i=0..15} table[i][codes[r][f][i]][c] (in order i), c < 512.
// codes [nr][K][16] int32; table [16][1024][512] = out_proj_i(codebook_i) precomputed.
hipError_t rlfq_sum(hipStream_t s, const int* codes, int nr, int K, const float* table, float* emb);

// Patched-pretransform decode in token-major layout: Y[t * h + j][c] = X[t][c * h + j], X [m][D * h].
hipError_t patch_decode(hipStream_t s, const float* X, int m, int D, int h, float* Y);

// Per-row stage state for one call: tokens [r * T, r * T + ntok_r) are valid, ntok_r = nvalid[r] * tpf;
// absolute positions start at off[slot_of[r]] (0 after a reset).
struct StageCall {
  int nr, T, tpf, C, context, layer_stride;  // C = ring capacity (context + T); layer_stride = floats per slot-layer
  const int* slot_of;                         // [nr]
  const int* nvalid;                          // [nr]
  const int* off;                             // [slots] stage offsets (read)
  float fc;  // (float)(-log(max_period) * 2 / 64): RoPE frequency i = exp(i * fc), as the vendor computes it
};
// q/k RoPE (interleaved pairs, fp32) for the valid tokens; K, V into the rings (ring[slot] + layer part), rotated
// q into Q [nr * T][256]. kring/vring point at [slot 0][head 0][0][0] of this layer; slot stride = layer_stride.
hipError_t qkv_rope_ring(hipStream_t s, const float* qkv, const StageCall& sc, float* kring, float* vring, float* Q);
// Sliding-window causal attention: query at p attends keys in [max(0, p - context + 1), p]. O [nr * T][256].
hipError_t ring_attn(hipStream_t s, const float* Q, const StageCall& sc, const float* kring, const float* vring,
                     float* O);
// off[slot_of[r]] += nvalid[r] * tpf (after the stage's last layer).
hipError_t advance(hipStream_t s, const StageCall& sc, int* off);
// Reset: off_all[stage * slots + slot_of[r]] = 0 for every stage where reset[r] != 0 (before the call).
hipError_t reset_rows(hipStream_t s, int nr, const int* slot_of, const int* reset, int* off_all, int nstages,
                      int slots);

// Last stage output [nr * T4][240] (interleaved stereo after the 240 patch) -> mono [nr][K * 3840] = (L + R) / 2.
hipError_t to_mono(hipStream_t s, const float* X, int nr, int K, float* out);

}  // namespace vnc
