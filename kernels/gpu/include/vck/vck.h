// vck: Multimodal.cpp shared GPU kernels (convolution and persistent RNN), C ABI.
//
// Precision: every kernel here is the X (same-precision) tier: fp32 storage, fp32 FFMA arithmetic,
// no TF32, no fast-math. Every output element is reduced in one fixed order that does not depend on
// the batch size, the tile it lands in, or the number of SMs, so a row's bytes are identical at
// B = 1 and B = 64 (batch invariance, plan X4).
//
// Layout: activations are channel-major per row, x[b][c][t] (the PyTorch Conv1d layout), with an
// explicit batch stride so callers can point into ragged arenas.
//
// Thread safety: all functions are stream-ordered and reentrant. Process-wide state: the autotune cache of
// vck_conv1d_tune (mutex-protected; it only changes speed, never bytes) and the debug/bench knobs below.
//
// Portability: the same sources build for CUDA (sm_80+, cp.async staging) and HIP (gfx11, wave32; dynamic shared
// memory capped at 64 KB per block). On HIP the persistent LSTM falls back to a plain launch when cooperative launch
// fails (ROCm under WSL2), see vck_lstm.cu. Every output is byte-identical for any batch size on a given device.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(VCK_BUILDING_LIBRARY)
#define VCK_API __declspec(dllexport)
#elif defined(_WIN32)
#define VCK_API __declspec(dllimport)
#else
#define VCK_API
#endif

#define VCK_ABI_VERSION 1

// ---- conv family -------------------------------------------------------------------------------
// One "phase conv" covers every 1-D conv the voice models use:
//   for m in [0, M):  y[b][co][o0 + os*m] = epi( bias[co] + sum_{ci,k} Wp[k][ci][co] * pre(x[b][ci][i0 + im*(m+k)]) )
// with x read as 0 outside [0, lin) (zero padding is applied *after* pre, matching PyTorch where the
// activation runs before the conv's own padding).
//   * plain / dilated Conv1d(stride 1, dilation d, padding p): d phases, phase r: o0=r, os=d, i0=r-p, im=d.
//     (dilation-phase decomposition: inside one phase a dilated conv is an undilated one, so a thread's
//     8 consecutive outputs share a sliding register window across the K taps.)
//   * ConvTranspose1d(stride s, padding p): s phases with ceil(K/s) taps each (polyphase, no zero
//     insertion, no col2im); vck_convt1d_pack builds the per-phase weights.
enum vck_pre { VCK_PRE_NONE = 0, VCK_PRE_LEAKY = 1, VCK_PRE_SNAKE = 2, VCK_PRE_AFFINE_SNAKE = 3, VCK_PRE_AFFINE_LEAKY = 4 };

typedef struct vck_conv1d_args {
  const float* x;      // [B][cin][lin] with row stride x_bstride (floats)
  long long x_bstride;
  float* y;            // [B][cout][lout] with row stride y_bstride
  long long y_bstride;
  const float* wp;     // packed weights from vck_conv1d_pack / vck_convt1d_pack (device)
  const float* bias;   // [cout] or NULL
  const float* res;    // residual, same layout as y (res_bstride), or NULL:  v = (acc + bias) + res
  long long res_bstride;
  float out_scale;     // v *= out_scale after the residual (1.0f = off); used for branch means
  int B, cin, cout, lin, lout;
  int K, dil, pad;     // conv geometry (ConvT: K, stride in `dil`, padding in `pad`, see `transposed`)
  int transposed;      // 0: Conv1d (stride 1);  1: ConvTranspose1d with stride = dil
  // prologue (applied to every x element as it is staged, before zero padding)
  int pre;             // enum vck_pre
  float slope;         // leaky slope
  const float* alpha;  // [cin] Snake alpha
  const float* inv_alpha; // [cin] 1/(alpha+eps), precomputed exactly as the reference does
  const float* aff_scale; // [B][cin] AdaIN folded scale ((1+gamma)*rstd), or NULL
  const float* aff_shift; // [B][cin] AdaIN folded shift (beta - mean*scale), or NULL
  // Output element strides (0 = default channel-major: y_cstride = lout, y_tstride = 1). The residual is read
  // with the same strides. Time-major output ([B][lout][cout]: y_cstride = 1, y_tstride = cout) feeds the LSTM.
  long long y_cstride, y_tstride;
  // Split-K (0 or 1 = off). ksplit = S > 1 cuts the cin range into S contiguous slices of
  // ceil(cin / S) channels; each slice is summed in the usual order from 0 into `ws`, and a second pass forms
  // ((P0 + P1) + ...) + bias (+ res) (* out_scale). It changes the summation association, so its bytes differ from
  // the unsplit call, but they still do not depend on B, the tile or the tap mode: pick S per layer (for example
  // with vck_conv1d_suggest_ksplit at load) and keep it for every batch size. For grids too small to fill the GPU
  // (B = 1 latency path: Sano pre/up0, Kokoro decoder conv, HiFT ConvT tails). Ignored by the cout <= 4 path.
  int ksplit;
  float* ws;           // device workspace of vck_conv1d_ws_floats(args) floats when ksplit > 1
} vck_conv1d_args;

// Packed weight size in floats for a Conv1d (w is PyTorch [cout][cin][K]) / ConvTranspose1d (w is [cin][cout][K]).
VCK_API size_t vck_conv1d_packed_floats(int cin, int cout, int K);
VCK_API size_t vck_convt1d_packed_floats(int cin, int cout, int K, int stride);
// Host-side packing (w_host -> packed_host). Pure functions, no device work.
VCK_API void vck_conv1d_pack(const float* w, int cin, int cout, int K, float* packed);
VCK_API void vck_convt1d_pack(const float* w, int cin, int cout, int K, int stride, float* packed);
// Enqueue on `stream` (a cudaStream_t / hipStream_t). Returns 0 on success, else a negative code.
VCK_API int vck_conv1d(const vck_conv1d_args* a, void* stream);
// Optional: time every tile/tap-mode candidate for this exact geometry once and cache the fastest
// (like cudnnFind). All candidates produce identical bytes, so tuning never changes output.
// Returns the choice id (>= 0) or a negative error. Call at model load/warmup, not per request.
VCK_API int vck_conv1d_tune(const vck_conv1d_args* a, void* stream);
// Workspace (floats) a call with this geometry and ksplit needs (0 when ksplit <= 1 or the cout <= 4 path runs).
VCK_API size_t vck_conv1d_ws_floats(const vck_conv1d_args* a);
// Suggested ksplit for this layer on the current device: > 1 only when the B = 1 grid is small (CUDA: at most half as
// many blocks as SMs; HIP: fewer blocks than WGPs) and every slice keeps >= 192 reduction terms (cin x taps per
// phase). Deterministic for a device. Measure before pinning it: it is a heuristic (RTX 3060: Sano pre
// 192ch x 431 at B=1 114 -> 50 us with 7 slices; the same split pinned at B=4 is 0.95x of unsplit).
VCK_API int vck_conv1d_suggest_ksplit(const vck_conv1d_args* a);
// Debug/bench: force a tile config (0 = auto). Not for production.
VCK_API void vck_conv1d_force_tile(int tile_id);

// ---- AdaIN fold for the conv prologue -----------------------------------------------------------
// gamma, beta: [B][C] (the style projection). Writes scale/shift [B][C] such that
// (1 + gamma) * InstanceNorm(x) + beta == x * scale + shift (one FMA, used by VCK_PRE_AFFINE_*).
// Fixed-order two-pass statistics per (b, c) row: batch-invariant.
VCK_API int vck_adain_fold(const float* x, long long x_bstride, int B, int C, int T, const float* gamma, const float* beta,
                   float eps, float* scale, float* shift, void* stream);

// Prologue pre-pass: y = pre(x) elementwise (same math as the conv's in-loop prologue, bit-identical), then
// run vck_conv1d with pre = VCK_PRE_NONE. Faster than the in-loop prologue on sm_86 (see vck_norm.cu).
VCK_API int vck_prologue_apply(const float* x, long long x_bstride, float* y, long long y_bstride, int B, int C, int T, int pre,
                       float slope, const float* alpha, const float* inv_alpha, const float* aff_scale,
                       const float* aff_shift, void* stream);

// ---- persistent LSTM  ---------------------------------------------------------------------
// Bidirectional (or unidirectional) single-layer LSTM, PyTorch semantics (gate order i,f,g,o;
// h0 = c0 = 0; pack_padded: row b only runs len[b] steps, outputs at t >= len[b] are 0; the reverse
// direction starts at t = len[b]-1).
//   gin : [B][T][ndir*4H]  input projection incl. b_ih + b_hh, time-major (vck_conv1d with K=1 over x and
//                          y_cstride = 1, y_tstride = ndir*4H), so each step reads contiguous gate rows
//   out : [B][ndir*H][T]   (channel-major, ready for the next conv)
// One cooperative launch for the whole sequence: W_hh is held in registers across all steps,
// one inter-block flag exchange per time step, fixed-order FP32 FMA.
VCK_API size_t vck_lstm_packed_floats(int H, int ndir);
VCK_API void vck_lstm_pack(const float* w_hh /* [ndir][4H][H] */, int H, int ndir, float* packed);
VCK_API size_t vck_lstm_workspace_bytes(int B, int H, int ndir);
VCK_API int vck_lstm_persistent(const float* gin, const float* whh_packed, const int* lens /* device [B] */,
                        int B, int T, int H, int ndir, float* out, void* workspace, void* stream);
// Last launch error code of the persistent LSTM (cudaError_t / hipError_t value; 0 = none). Diagnostics only.
VCK_API int vck_lstm_last_error(void);
// Reference/baseline: the same math with one launch per time step (the "unrolled" pattern).
VCK_API int vck_lstm_unrolled(const float* gin, const float* whh /* [ndir][4H][H] unpacked */, const int* lens,
                      int B, int T, int H, int ndir, float* out, void* workspace, void* stream);

#ifdef __cplusplus
}
#endif
