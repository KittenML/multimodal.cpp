// Multimodal.cpp Whisper large-v3-turbo engine (CUDA, T0 numerics). See vcw.h for the contract.
//
// Pipeline per request: int16 PCM -> GPU log-mel (transcribe() form) -> encoder (B requests stacked,
// cuBLASLt fp16xfp16->fp32 GEMMs, FlashAttention-2 forward) -> cross K/V into the request's slot ->
// decoder steps for all live beam rows at once (one CUDA graph per row bucket) -> GPU beam step.
// The host sees one 4-byte status per slot per step; tokens never round-trip during decoding.
#include "vcw.h"
#include "vcw_internal.h"
#include "../gguf_pack.h"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

int vcw_dec_gemm(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, int ldd, int cfg, cudaStream_t st);
int vcw_gemm_bias_gelu(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, int cfg, cudaStream_t st);
void vcw_fa2_fwd_hdim64(const void* q, const void* k, const void* v, void* o, float* lse, int B, int T, int H,
                        long long qkv_row_stride, long long qkv_batch_stride, long long o_row_stride,
                        long long o_batch_stride, float scale, cudaStream_t stream);

namespace {

constexpr int N_MELS = 128, N_FRAMES = 3000, T_ENC = 1500, D = 1280, NH = 20, HD = 64, FF = 5120;
constexpr int N_ENC = 32, N_DEC = 4, VOCAB = 51866, VPAD = 51872, BEAM = 5, NCAND = 6;  // VPAD: 16-element aligned logits rows
constexpr int MAXP = 452;               // token rows: n_text_ctx 448 + slack (prompt <= 227 + 224 sampled)
constexpr int N_TEXT_CTX = 448;         // decoder positional embeddings
constexpr int XKV_W = N_DEC * 2 * D;    // 10240: cross K/V projection row = [layer][k|v][1280]
constexpr int XSPLIT = 8, XCHUNK = (1500 + XSPLIT - 1) / XSPLIT;  // cross-attn key splits (flash-decoding)
constexpr int N_FFT = 400, HOP = 160, N_BINS = 201;
constexpr int MAX_SAMPLES = 480000;     // 30 s per window; longer inputs go through the seek loop (transcribe.cc)
constexpr int MAX_INIT_TS = 50;         // transcribe(): max_initial_timestamp 1.0 s / 0.02 s
const int kBuckets[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64};

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + cudaGetErrorString(e_) + " at " #x); } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLAS status ") + std::to_string((int)s_) + " at " #x); } while (0)

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ------------------------------------------------------------------------------------------------
// Small device helpers
__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
template <int NT> __device__ float block_sum(float v, float* sh) {
  v = warp_sum(v); int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads(); if (l == 0) sh[w] = v; __syncthreads();
  float t = 0.f; if (threadIdx.x < 32) { t = (l < NT / 32) ? sh[l] : 0.f; t = warp_sum(t); if (l == 0) sh[0] = t; }
  __syncthreads(); float r = sh[0]; __syncthreads(); return r;
}
template <int NT> __device__ float block_max(float v, float* sh) {
  v = warp_max(v); int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads(); if (l == 0) sh[w] = v; __syncthreads();
  float t = -INFINITY; if (threadIdx.x < 32) { t = (l < NT / 32) ? sh[l] : -INFINITY; t = warp_max(t); if (l == 0) sh[0] = t; }
  __syncthreads(); float r = sh[0]; __syncthreads(); return r;
}
__device__ __forceinline__ float h2f(half h) { return __half2float(h); }
__device__ __forceinline__ half f2h(float f) { return __float2half_rn(f); }

// ------------------------------------------------------------------------------------------------
// Log-mel (whisper.audio.log_mel_spectrogram with padding=N_SAMPLES, then segment + pad_or_trim).
__global__ void k_pcm_to_float(const int16_t* __restrict__ in, float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = (float)in[i] / 32768.0f;
}
// F[f][j] = hann[j] * xpad(f*HOP + j); xpad = reflect-pad(200) of (audio ++ 480000 zeros).
__global__ void k_frames(const float* __restrict__ x, int n, const float* __restrict__ win, float* __restrict__ F, int nf) {
  int f = blockIdx.x; if (f >= nf) return;
  for (int j = threadIdx.x; j < N_FFT; j += blockDim.x) {
    int k = f * HOP + j - N_FFT / 2;
    if (k < 0) k = -k;
    float v = (k < n) ? x[k] : 0.f;
    F[(size_t)f * N_FFT + j] = win[j] * v;
  }
}
// FP32 GEMM for the log-mel (DFT and mel filterbank), column-major like cublasSgemm: C[M,N] = op(A)[M,K] * B[K,N].
// A plain 16x16 shared-memory tile is enough (about 0.5 GFLOP per 30 s window) and keeps the FP32 SGEMM kernels of
// cuBLAS out of the process: loading them costs about 70 MiB of host memory and 20 MiB of GPU memory.
template <bool TA>
__global__ void k_sgemm_cm(int M, int N, int K, const float* __restrict__ A, int lda, const float* __restrict__ B, int ldb,
                           float* __restrict__ C, int ldc) {
  __shared__ float sa[16][17], sb[16][17];
  const int tx = threadIdx.x, ty = threadIdx.y, i = blockIdx.x * 16 + tx, j = blockIdx.y * 16 + ty;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int ak = k0 + ty, bk = k0 + tx;
    sa[ty][tx] = i < M && ak < K ? (TA ? A[ak + (size_t)i * lda] : A[i + (size_t)ak * lda]) : 0.f;
    sb[ty][tx] = j < N && bk < K ? B[bk + (size_t)j * ldb] : 0.f;
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) acc = fmaf(sa[kk][tx], sb[ty][kk], acc);
    __syncthreads();
  }
  if (i < M && j < N) C[i + (size_t)j * ldc] = acc;
}
static void sgemm_cm(bool ta, int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc,
                     cudaStream_t s) {
  const dim3 grid((M + 15) / 16, (N + 15) / 16), block(16, 16);
  if (ta) k_sgemm_cm<true><<<grid, block, 0, s>>>(M, N, K, A, lda, B, ldb, C, ldc);
  else k_sgemm_cm<false><<<grid, block, 0, s>>>(M, N, K, A, lda, B, ldb, C, ldc);
}
__global__ void k_power(const float* __restrict__ Z, float* __restrict__ P, int nf) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nf * N_BINS) return;
  int f = i / N_BINS, m = i % N_BINS;
  float re = Z[(size_t)f * (2 * N_BINS) + 2 * m], im = Z[(size_t)f * (2 * N_BINS) + 2 * m + 1];
  P[i] = re * re + im * im;
}
// One block: log10(clamp 1e-10), global max, floor at max-8, (x+4)/4, write fp16 [3000][128] with zero pad.
__global__ void k_logmel(const float* __restrict__ M, int nf, int content, half* __restrict__ out) {
  __shared__ float sh[32];
  float m = -INFINITY;
  for (int i = threadIdx.x; i < nf * N_MELS; i += blockDim.x) m = fmaxf(m, log10f(fmaxf(M[i], 1e-10f)));
  m = block_max<1024>(m, sh);
  float floor_ = m - 8.0f;
  int lim = min(content, N_FRAMES);
  for (int i = threadIdx.x; i < N_FRAMES * N_MELS; i += blockDim.x) {
    int t = i / N_MELS;
    float v = 0.f;
    if (t < lim) { v = log10f(fmaxf(M[i], 1e-10f)); v = (fmaxf(v, floor_) + 4.0f) / 4.0f; }
    out[i] = f2h(v);
  }
}

// Long-form mel (chunked over frames): frames f0.. of reflect-pad(200) of (audio ++ zeros); x holds samples
// [base, base + len) of the float audio (n samples in total).
__global__ void k_frames_off(const float* __restrict__ x, long n, long base, const float* __restrict__ win, float* __restrict__ F,
                             int nf, long f0) {
  int f = blockIdx.x; if (f >= nf) return;
  for (int j = threadIdx.x; j < N_FFT; j += blockDim.x) {
    long k = (f0 + f) * HOP + j - N_FFT / 2;
    if (k < 0) k = -k;
    float v = (k < n) ? x[k - base] : 0.f;
    F[(size_t)f * N_FFT + j] = win[j] * v;
  }
}
__global__ void k_log10(float* __restrict__ M, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) M[i] = log10f(fmaxf(M[i], 1e-10f));
}

// ------------------------------------------------------------------------------------------------
// Encoder helpers
// conv1 im2col: mel [B][3000][128] -> col [B*3000][384], col[t][c*3+j] = mel[t+j-1][c]
__global__ void k_im2col1(const half* __restrict__ mel, half* __restrict__ col, int B) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)B * N_FRAMES * N_MELS * 3;
  if (i >= n) return;
  int cj = i % (N_MELS * 3); size_t bt = i / (N_MELS * 3);
  int t = bt % N_FRAMES, b = bt / N_FRAMES, c = cj / 3, j = cj % 3, ts = t + j - 1;
  col[i] = (ts >= 0 && ts < N_FRAMES) ? mel[((size_t)b * N_FRAMES + ts) * N_MELS + c] : __float2half(0.f);
}
// conv2 im2col (stride 2, pad 1): y [B][3000][1280] -> col [B*1500][3840], col[t][c*3+j] = y[2t+j-1][c]
__global__ void k_im2col2(const half* __restrict__ y, half* __restrict__ col, int B) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)B * T_ENC * D * 3;
  if (i >= n) return;
  int cj = i % (D * 3); size_t bt = i / (D * 3);
  int t = bt % T_ENC, b = bt / T_ENC, c = cj / 3, j = cj % 3, ts = 2 * t + j - 1;
  col[i] = (ts >= 0 && ts < N_FRAMES) ? y[((size_t)b * N_FRAMES + ts) * D + c] : __float2half(0.f);
}
__device__ __forceinline__ float gelu_erf(float x) { return x * 0.5f * (1.0f + erff(x * 0.70710678118654752440f)); }
__global__ void k_gelu(half* __restrict__ x, size_t n) {  // n % 8 == 0; 16-byte accesses
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8; if (i >= n) return;
  uint4 u = *reinterpret_cast<uint4*>(x + i); half* h = reinterpret_cast<half*>(&u);
#pragma unroll
  for (int j = 0; j < 8; j++) h[j] = f2h(gelu_erf(h2f(h[j])));
  *reinterpret_cast<uint4*>(x + i) = u;
}
// conv2 epilogue: gelu, then x + positional embedding (fp16 + fp16 -> fp16)
__global__ void k_gelu_pos(half* __restrict__ x, const half* __restrict__ pos, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float g = h2f(f2h(gelu_erf(h2f(x[i]))));
  x[i] = f2h(g + h2f(pos[i % ((size_t)T_ENC * D)]));
}
// Residual add (x += y, rounded to fp16 like PyTorch) fused with the next LayerNorm (fp32 math).
__global__ void __launch_bounds__(256) k_add_ln(half* __restrict__ x, const half* __restrict__ y, half* __restrict__ h,
                                                const float* __restrict__ g, const float* __restrict__ b, int R) {
  __shared__ float sh[32];
  int r = blockIdx.x; if (r >= R) return;
  constexpr int PER = D / 256;
  half* xr = x + (size_t)r * D; const half* yr = y ? y + (size_t)r * D : nullptr;
  float v[PER]; float s = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    int c = threadIdx.x + i * 256; float a = h2f(xr[c]);
    if (yr) { half n = f2h(a + h2f(yr[c])); xr[c] = n; a = h2f(n); }
    v[i] = a; s += a;
  }
  float mean = block_sum<256>(s, sh) / D;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) { float d = v[i] - mean; q += d * d; }
  float rstd = rsqrtf(block_sum<256>(q, sh) / D + 1e-5f);
  half* hr = h + (size_t)r * D;
#pragma unroll
  for (int i = 0; i < PER; i++) { int c = threadIdx.x + i * 256; hr[c] = f2h((v[i] - mean) * rstd * g[c] + b[c]); }
}

// ------------------------------------------------------------------------------------------------
// Decoder step kernels. Rows r = 5*i + beam for bucket slot i; row_slot maps to the request slot.
struct DecState {
  int* row_slot; int* row_beam;
  int* tok;        // [S1][5][MAXP]
  uint8_t* anc;    // [S1][5][MAXP] physical beam that holds K/V of (logical beam, position)
  int* pos;        // [S1] position processed this step
  float* sumlp;    // [S1][5]
  int* fin_n; int* fin_len; float* fin_score; int* fin_tok;  // [S1], [S1][5], [S1][5], [S1][5][MAXP]
  int* status;     // [S1] 0 idle, 1 active, 2 done
  int* steps;      // [S1]
  float* cand_lp; int* cand_tok;  // [Rmax][6]
  half* selfkv;    // [S1][5 phys][4 layer][2][kvp][1280]
  half* xkv;       // [S1][layer][k|v][head][1500][64]: one contiguous 192 KB stream per (layer, k|v, head)
  float* xpart;    // [Rmax/5][NH][XSPLIT][5][64+2] split partials
  int kvp;         // positions held per beam in selfkv (<= MAXP)
  bool cross_probability_f16;  // keep the default cross-attention probability policy unless requested
  // Per-slot decoding options (v4, production decoding; defaults reproduce the initial T0 board path)
  int* first_pos;  // [S1] position of the last forced token (= sample_begin - 1)
  int* last_step;  // [S1] sampled steps allowed - 1
  int* sot_pos;    // [S1] position of <|startoftranscript|>
  int* mode;       // [S1] MODE_* flags
  float* temp;     // [S1] sampling temperature (MODE_SAMPLE)
  unsigned long long* seed;  // [S1] Philox key (MODE_SAMPLE)
  float* nsp;      // [S1] no_speech probability at the sot position (MODE_NOSPEECH)
  int* lang;       // [S1] detected language token (MODE_DETECT)
};
enum { MODE_TS = 1, MODE_SAMPLE = 2, MODE_DETECT = 4, MODE_NOSPEECH = 8, MODE_GREEDY = 16 };  // == VCW_MODE_*
struct TokInfo { int eot, ts_begin, no_ts, no_speech, lang0, nlang; };
__device__ __forceinline__ size_t skv_off(const DecState& st, int s, int pb, int layer, int kv, int p) {
  return ((((size_t)s * BEAM + pb) * N_DEC + layer) * 2 + kv) * st.kvp * D + (size_t)p * D;
}

__global__ void k_embed(DecState st, const half* __restrict__ temb, const half* __restrict__ pemb, half* __restrict__ x) {
  int r = blockIdx.x; int s = st.row_slot[r], b = st.row_beam[r], p = st.pos[s];
  int t = st.tok[((size_t)s * BEAM + b) * MAXP + p];
  for (int c = threadIdx.x; c < D; c += blockDim.x)
    x[(size_t)r * D + c] = f2h(h2f(temb[(size_t)t * D + c]) + h2f(pemb[(size_t)p * D + c]));
}

// Self-attention for one (row, head): append k/v at position p, attend over 0..p (FA2-style math:
// fp32 scores, exp2 with folded scale, P rounded to fp16 for PV, fp32 accumulation, 1/sum at the end).
__global__ void __launch_bounds__(64) k_self_attn(DecState st, const half* __restrict__ qkv, half* __restrict__ out, int layer) {
  __shared__ float qs[HD]; __shared__ float sc[MAXP]; __shared__ float sh[32];
  int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  int s = st.row_slot[r], b = st.row_beam[r], p = st.pos[s];
  const half* row = qkv + (size_t)r * 3 * D + h * HD;
  st.selfkv[skv_off(st, s, b, layer, 0, p) + h * HD + d] = row[D + d];
  st.selfkv[skv_off(st, s, b, layer, 1, p) + h * HD + d] = row[2 * D + d];
  qs[d] = h2f(row[d]);
  __syncthreads();
  const uint8_t* anc = st.anc + ((size_t)s * BEAM + b) * MAXP;
  float m = -INFINITY;
  for (int t = d; t <= p; t += 64) {
    int pb = (t == p) ? b : anc[t];
    const uint4* kp = reinterpret_cast<const uint4*>(st.selfkv + skv_off(st, s, pb, layer, 0, t) + h * HD);
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < 8; c++) {
      uint4 u = kp[c]; const half* hk = reinterpret_cast<const half*>(&u);
#pragma unroll
      for (int j = 0; j < 8; j++) acc += qs[c * 8 + j] * h2f(hk[j]);
    }
    sc[t] = acc; m = fmaxf(m, acc);
  }
  m = block_max<64>(m, sh);
  const float sl2 = 0.125f * 1.44269504088896340736f;
  float sum = 0.f;
  for (int t = d; t <= p; t += 64) { float e = exp2f(sc[t] * sl2 - m * sl2); sum += e; sc[t] = h2f(f2h(e)); }
  sum = block_sum<64>(sum, sh);
  float acc = 0.f;
  for (int t = 0; t <= p; t++) {
    int pb = (t == p) ? b : anc[t];
    acc += sc[t] * h2f(st.selfkv[skv_off(st, s, pb, layer, 1, t) + h * HD + d]);
  }
  out[(size_t)r * D + h * HD + d] = f2h(acc * (1.0f / sum));
}

// Cross-attention, flash-decoding style. Grid (slot, head, key split); the 5 beam rows of a slot share
// every K/V load. Math class = PyTorch math SDPA (q and k each scaled by sqrt(scale), fp32 softmax, fp32 PV);
// the split softmax is recombined exactly in fp32 by k_cross_combine.
__global__ void __launch_bounds__(128) k_cross_part(DecState st, const half* __restrict__ qx, int layer) {
  __shared__ float qs[BEAM][HD];
  __shared__ float sc[BEAM][XCHUNK];
  __shared__ float red[4][BEAM][HD];
  __shared__ float mrow[BEAM], lrow[BEAM];
  int i = blockIdx.x, h = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x;
  int s = st.row_slot[i * BEAM];
  int t0 = sp * XCHUNK, n = min(T_ENC, t0 + XCHUNK) - t0;
  const float sq = 0.35355339059327376220f;
  for (int idx = tid; idx < BEAM * HD; idx += 128) qs[idx / HD][idx % HD] = h2f(qx[(size_t)(i * BEAM + idx / HD) * D + h * HD + idx % HD]) * sq;
  __syncthreads();
  const size_t head_stride = (size_t)T_ENC * HD;
  const half* K = st.xkv + (((size_t)s * N_DEC + layer) * 2 * NH + h) * head_stride + (size_t)t0 * HD;
  const half* V = K + (size_t)NH * head_stride;
  int l8 = tid & 7, grp = tid >> 3;  // 16 groups of 8 lanes; a lane owns 8 of the 64 dims
  for (int tb = 0; tb < n; tb += 16) {  // warp-uniform trip count: every lane reaches the shuffles
    int t = tb + grp; bool valid = t < n;
    uint4 u = valid ? *reinterpret_cast<const uint4*>(K + (size_t)t * HD + l8 * 8) : make_uint4(0, 0, 0, 0);
    const half* hk = reinterpret_cast<const half*>(&u);
    float acc[BEAM] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 8; j++) { float kv = h2f(hk[j]) * sq;
#pragma unroll
      for (int b = 0; b < BEAM; b++) acc[b] += qs[b][l8 * 8 + j] * kv; }
#pragma unroll
    for (int b = 0; b < BEAM; b++) { float v = acc[b]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 4); acc[b] = v; }
    if (valid && l8 == 0) {
#pragma unroll
      for (int b = 0; b < BEAM; b++) sc[b][t] = acc[b];
    }
  }
  __syncthreads();
  int w = tid >> 5, l = tid & 31;
  for (int b = w; b < BEAM; b += 4) {
    float m = -INFINITY;
    for (int t = l; t < n; t += 32) m = fmaxf(m, sc[b][t]);
    m = warp_max(m);
    float sum = 0.f;
    for (int t = l; t < n; t += 32) { float e = expf(sc[b][t] - m); sc[b][t] = e; sum += e; }
    sum = warp_sum(sum);
    if (l == 0) { mrow[b] = m; lrow[b] = sum; }
  }
  __syncthreads();
  float o[BEAM][8];
#pragma unroll
  for (int b = 0; b < BEAM; b++)
#pragma unroll
    for (int j = 0; j < 8; j++) o[b][j] = 0.f;
  for (int t = grp; t < n; t += 16) {
    uint4 u = *reinterpret_cast<const uint4*>(V + (size_t)t * HD + l8 * 8); const half* hv = reinterpret_cast<const half*>(&u);
#pragma unroll
    for (int b = 0; b < BEAM; b++) {
      const float e = st.cross_probability_f16 ? h2f(f2h(sc[b][t])) : sc[b][t];
#pragma unroll
      for (int j = 0; j < 8; j++) o[b][j] += e * h2f(hv[j]); }
  }
#pragma unroll
  for (int b = 0; b < BEAM; b++)
#pragma unroll
    for (int j = 0; j < 8; j++) { float v = o[b][j]; v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 16); o[b][j] = v; }
  if (l < 8) {
#pragma unroll
    for (int b = 0; b < BEAM; b++)
#pragma unroll
      for (int j = 0; j < 8; j++) red[w][b][l * 8 + j] = o[b][j];
  }
  __syncthreads();
  float* part = st.xpart + (((size_t)i * NH + h) * XSPLIT + sp) * BEAM * (HD + 2);
  for (int idx = tid; idx < BEAM * HD; idx += 128) {
    int b = idx / HD, d = idx % HD;
    part[b * (HD + 2) + d] = red[0][b][d] + red[1][b][d] + red[2][b][d] + red[3][b][d];
  }
  if (tid < BEAM) { part[tid * (HD + 2) + HD] = mrow[tid]; part[tid * (HD + 2) + HD + 1] = lrow[tid]; }
}
__global__ void __launch_bounds__(BEAM * HD) k_cross_combine(DecState st, half* __restrict__ out) {
  int i = blockIdx.x, h = blockIdx.y, b = threadIdx.x / HD, d = threadIdx.x % HD;
  const float* p = st.xpart + ((size_t)i * NH + h) * XSPLIT * BEAM * (HD + 2) + b * (HD + 2);
  float M = -INFINITY;
#pragma unroll
  for (int sp = 0; sp < XSPLIT; sp++) M = fmaxf(M, p[sp * BEAM * (HD + 2) + HD]);
  float L = 0.f, O = 0.f;
#pragma unroll
  for (int sp = 0; sp < XSPLIT; sp++) { const float* q = p + sp * BEAM * (HD + 2); float wgt = expf(q[HD] - M); L += wgt * q[HD + 1]; O += wgt * q[d]; }
  out[(size_t)(i * BEAM + b) * D + h * HD + d] = f2h(O / L);
}
// Admission: cross K/V GEMM output [1500][layer][k|v][head][64] -> slot layout [layer][k|v][head][1500][64].
__global__ void k_xkv_transpose(const half* __restrict__ in, half* __restrict__ out) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // one uint4 (8 halves) per thread
  if (i >= (size_t)T_ENC * XKV_W / 8) return;
  int c8 = i % 8; size_t r = i / 8; int chunk = r % (N_DEC * 2 * NH); int t = (int)(r / (N_DEC * 2 * NH));
  reinterpret_cast<uint4*>(out + ((size_t)chunk * T_ENC + t) * HD)[c8] = reinterpret_cast<const uint4*>(in + (size_t)t * XKV_W + (size_t)chunk * HD)[c8];
}

// Philox4x32-10 counter RNG (temperature fallback sampling). Distribution-equivalent to torch's Categorical
// sampling, not stream-identical (WHISPER-26 labels fallback output distribution-equivalent).
__device__ __forceinline__ uint4 philox10(uint4 c, uint2 k) {
#pragma unroll
  for (int i = 0; i < 10; i++) {
    unsigned hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    unsigned hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u; k.y += 0xBB67AE85u;
  }
  return c;
}

// Per-row logit mask (SuppressTokens, SuppressBlank, ApplyTimestampRules) as index ranges.
struct RowMask {
  int blank0, blank1;      // SuppressBlank tokens (-1 = off)
  int text_hi;             // mask [0, text_hi)
  int ts_lo, ts_hi;        // mask [ts_lo, ts_hi)
  int top_lo;              // mask [top_lo, VOCAB)
  int no_ts;               // <|notimestamps|> (-1 = off)
  __device__ __forceinline__ bool masked(int i, const uint32_t* sup) const {
    return ((sup[i >> 5] >> (i & 31)) & 1u) || i == blank0 || i == blank1 || i < text_hi || (i >= ts_lo && i < ts_hi) ||
           i >= top_lo || i == no_ts;
  }
};

// Logit filters (SuppressBlank, SuppressTokens, ApplyTimestampRules), fp32 log_softmax, then either
// top-(beam+1) candidates (beam search) or one Gumbel-max sample (temperature sampling, best_of rows).
// One block per row. At the <|startoftranscript|> position it also takes the language argmax (detect_language)
// and the no-speech probability. Rows still on forced prompt tokens (pos < first_pos) stop there.
template <int NT>
__global__ void __launch_bounds__(NT) k_row_topk(DecState st, const half* __restrict__ logits, const uint32_t* __restrict__ supmask,
                                                  int blank0, int blank1, TokInfo ti_) {
  __shared__ float sh[32]; __shared__ float bv[NT / 32]; __shared__ int bi[NT / 32]; __shared__ int bt[NT / 32];
  __shared__ RowMask rm;
  int r = blockIdx.x; int s = st.row_slot[r], p = st.pos[s];
  const int fp = st.first_pos[s], mode = st.mode[s];
  const half* L = logits + (size_t)r * VPAD;
  if (p == st.sot_pos[s] && (mode & (MODE_DETECT | MODE_NOSPEECH))) {
    if (mode & MODE_NOSPEECH) {  // probs_at_sot = logits[:, sot_index].float().softmax(-1)[no_speech]
      float mx = -INFINITY;
      for (int i = threadIdx.x; i < VOCAB; i += NT) mx = fmaxf(mx, h2f(L[i]));
      mx = block_max<NT>(mx, sh);
      float sm = 0.f;
      for (int i = threadIdx.x; i < VOCAB; i += NT) sm += expf(h2f(L[i]) - mx);
      sm = block_sum<NT>(sm, sh);
      if (threadIdx.x == 0 && st.row_beam[r] == 0) st.nsp[s] = expf(h2f(L[ti_.no_speech]) - mx) / sm;
    }
    if (mode & MODE_DETECT) {    // detect_language: argmax over the language tokens (first index on ties)
      if (threadIdx.x == 0) {
        float bvv = -INFINITY; int bix = ti_.lang0;
        for (int i = ti_.lang0; i < ti_.lang0 + ti_.nlang; i++) { float v = h2f(L[i]); if (v > bvv) { bvv = v; bix = i; } }
        int b = st.row_beam[r];
        st.tok[((size_t)s * BEAM + b) * MAXP + p + 1] = bix;
        if (b == 0) st.lang[s] = bix;
      }
    }
  }
  if (p < fp) return;
  const bool first = (p == fp);
  if (threadIdx.x == 0) {
    RowMask m; m.blank0 = first ? blank0 : -1; m.blank1 = first ? blank1 : -1; m.text_hi = 0; m.ts_lo = 0; m.ts_hi = 0;
    m.top_lo = VOCAB; m.no_ts = -1;
    if (mode & MODE_TS) {
      m.no_ts = ti_.no_ts;
      const int* tk = st.tok + ((size_t)s * BEAM + st.row_beam[r]) * MAXP;
      int n = p - fp;  // sampled tokens so far: tk[fp+1 .. p]
      bool last_ts = n >= 1 && tk[p] >= ti_.ts_begin;
      bool pen_ts = n < 2 || tk[p - 1] >= ti_.ts_begin;
      if (last_ts) { if (pen_ts) { m.ts_lo = ti_.ts_begin; m.ts_hi = VOCAB; } else m.text_hi = ti_.eot; }
      int tl = -1;
      for (int t = p; t > fp; t--) if (tk[t] >= ti_.ts_begin) { tl = tk[t]; break; }
      if (tl >= 0) {
        int lim = (last_ts && !pen_ts) ? tl : tl + 1;
        if (m.ts_hi < lim) { m.ts_lo = ti_.ts_begin; m.ts_hi = max(m.ts_hi, lim); }
      }
      if (first) { m.text_hi = ti_.ts_begin; m.top_lo = ti_.ts_begin + MAX_INIT_TS + 1; }
    }
    rm = m;
  }
  __syncthreads();
  RowMask mk = rm;
  if (mode & MODE_TS) {  // "if sum of probability over timestamps is above any other token, sample timestamp"
    float mt = -INFINITY, mts = -INFINITY;
    for (int i = threadIdx.x; i < VOCAB; i += NT) {
      if (mk.masked(i, supmask)) continue;
      float v = h2f(L[i]);
      if (i < ti_.ts_begin) mt = fmaxf(mt, v); else mts = fmaxf(mts, v);
    }
    mt = block_max<NT>(mt, sh); mts = block_max<NT>(mts, sh);
    float se = 0.f;
    if (mts > -INFINITY)
      for (int i = ti_.ts_begin + threadIdx.x; i < VOCAB; i += NT) if (!mk.masked(i, supmask)) se += expf(h2f(L[i]) - mts);
    se = block_sum<NT>(se, sh);
    if (mts > -INFINITY && mts + logf(se) > mt) mk.text_hi = max(mk.text_hi, ti_.ts_begin);
  }
  float tv[NCAND]; int ti[NCAND];
#pragma unroll
  for (int k = 0; k < NCAND; k++) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
  float m = -INFINITY;
  const bool sample = mode & MODE_SAMPLE;
  float gbest = -INFINITY; int gidx = 0x7fffffff;
  uint2 key = make_uint2((unsigned)st.seed[s], (unsigned)(st.seed[s] >> 32));
  const float inv_t = sample ? 1.0f / st.temp[s] : 1.f;
  for (int i = threadIdx.x; i < VOCAB; i += NT) {
    float v = h2f(L[i]);
    if (mk.masked(i, supmask)) v = -INFINITY;
    m = fmaxf(m, v);
    if (sample) {
      if (v > -INFINITY) {
        uint4 rr = philox10(make_uint4((unsigned)i, (unsigned)p, (unsigned)st.row_beam[r], 0u), key);
        float u = ((float)rr.x + 0.5f) * 2.3283064365386963e-10f;
        float g = v * inv_t - logf(-logf(u));
        if (g > gbest) { gbest = g; gidx = i; }
      }
    } else if (v > tv[NCAND - 1]) {  // strided scan visits indices in increasing order: ties keep the lower index
      int k = NCAND - 1;
      while (k > 0 && v > tv[k - 1]) { tv[k] = tv[k - 1]; ti[k] = ti[k - 1]; k--; }
      tv[k] = v; ti[k] = i;
    }
  }
  m = block_max<NT>(m, sh);
  float sum = 0.f;
  for (int i = threadIdx.x; i < VOCAB; i += NT) {
    if (mk.masked(i, supmask)) continue;
    sum += expf(h2f(L[i]) - m);
  }
  float logsum = logf(block_sum<NT>(sum, sh));
  if (sample) {
    float v = gbest; int idx = gidx;
    for (int o = 16; o; o >>= 1) {
      float v2 = __shfl_xor_sync(0xffffffffu, v, o); int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
      if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
      float v0 = bv[0]; int i0 = bi[0];
      for (int q = 1; q < NT / 32; q++) if (bv[q] > v0 || (bv[q] == v0 && bi[q] < i0)) { v0 = bv[q]; i0 = bi[q]; }
      st.cand_tok[r * NCAND] = i0;
      st.cand_lp[r * NCAND] = (h2f(L[i0]) - m) - logsum;  // log_softmax at T = 1 of the filtered logits
    }
    return;
  }
  // Block-wide top-6: 6 tournament rounds over each thread's sorted head.
  int head = 0;
  for (int k = 0; k < NCAND; k++) {
    float v = head < NCAND ? tv[head] : -INFINITY; int idx = head < NCAND ? ti[head] : 0x7fffffff; int who = threadIdx.x;
    for (int o = 16; o; o >>= 1) {
      float v2 = __shfl_xor_sync(0xffffffffu, v, o); int i2 = __shfl_xor_sync(0xffffffffu, idx, o); int w2 = __shfl_xor_sync(0xffffffffu, who, o);
      if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; who = w2; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = idx; bt[threadIdx.x >> 5] = who; }
    __syncthreads();
    if (threadIdx.x == 0) {
      float v0 = bv[0]; int i0 = bi[0], w0 = bt[0];
      for (int q = 1; q < NT / 32; q++) if (bv[q] > v0 || (bv[q] == v0 && bi[q] < i0)) { v0 = bv[q]; i0 = bi[q]; w0 = bt[q]; }
      st.cand_lp[r * NCAND + k] = (v0 - m) - logsum;
      st.cand_tok[r * NCAND + k] = i0;
      bt[0] = w0;
    }
    __syncthreads();
    if (threadIdx.x == bt[0]) head++;
    __syncthreads();
  }
}

// OpenAI BeamSearchDecoder.update for one request slot (n_audio = 1), plus finished-list bookkeeping.
__global__ void __launch_bounds__(128) k_beam_update(DecState st, int eot) {
  __shared__ int otok[BEAM][MAXP]; __shared__ uint8_t oanc[BEAM][MAXP];
  __shared__ int src[BEAM], ntok[BEAM]; __shared__ float nsc[BEAM];
  __shared__ int fsrc[2 * BEAM * NCAND]; __shared__ int ftk[2 * BEAM * NCAND]; __shared__ float fsc[2 * BEAM * NCAND];
  __shared__ int nfin_new, fin_base;
  int i = blockIdx.x, tid = threadIdx.x;
  int s = st.row_slot[i * BEAM];
  if (st.status[s] != 1 || (st.mode[s] & (MODE_SAMPLE | MODE_GREEDY))) return;   // dummy/idle slot, or a best-of/greedy slot
  int p = st.pos[s];
  const int first_pos = st.first_pos[s], last_step = st.last_step[s];
  int* tok = st.tok + (size_t)s * BEAM * MAXP; uint8_t* anc = st.anc + (size_t)s * BEAM * MAXP;
  if (p < first_pos) {  // forced prompt tokens: no sampling
    if (tid < BEAM) anc[tid * MAXP + p + 1] = (uint8_t)tid;
    __syncthreads();
    if (tid == 0) st.pos[s] = p + 1;
    return;
  }
  for (int k = tid; k < BEAM * (p + 1); k += 128) { int b = k / (p + 1), t = k % (p + 1); otok[b][t] = tok[b * MAXP + t]; oanc[b][t] = anc[b * MAXP + t]; }
  __syncthreads();
  if (tid == 0) {
    int step = p - first_pos;
    int nb = (step == 0) ? 1 : BEAM;  // step 0: all beams identical, dict keys collapse to beam 0's six
    float cs[BEAM * NCAND]; int ct[BEAM * NCAND], csrc[BEAM * NCAND]; int n = 0;
    for (int j = 0; j < nb; j++)
      for (int k = 0; k < NCAND; k++) {
        int r = i * BEAM + j;
        cs[n] = st.sumlp[s * BEAM + j] + st.cand_lp[r * NCAND + k];   // fp32, like (sum_logprobs[idx] + logprob).item()
        ct[n] = st.cand_tok[r * NCAND + k]; csrc[n] = (step == 0) ? BEAM - 1 : j; n++;
      }
    int ord[BEAM * NCAND];
    for (int a = 0; a < n; a++) ord[a] = a;
    for (int a = 1; a < n; a++) {  // stable insertion sort, descending score
      int x = ord[a], b = a - 1;
      while (b >= 0 && cs[ord[b]] < cs[x]) { ord[b + 1] = ord[b]; b--; }
      ord[b + 1] = x;
    }
    int saved = 0, nf = 0;
    for (int a = 0; a < n && saved < BEAM; a++) {
      int c = ord[a];
      if (ct[c] == eot) { fsrc[nf] = csrc[c]; ftk[nf] = ct[c]; fsc[nf] = cs[c]; nf++; }
      else { src[saved] = csrc[c]; ntok[saved] = ct[c]; nsc[saved] = cs[c]; saved++; }
    }
    int have = st.fin_n[s], add = min(nf, BEAM - have);
    if (have >= BEAM) add = 0;
    nfin_new = add; fin_base = have;
    st.fin_n[s] = have + add;
    for (int j = 0; j < saved; j++) st.sumlp[s * BEAM + j] = nsc[j];
    bool completed = (have + add) >= BEAM;
    st.steps[s] = step + 1;
    if (completed || step >= last_step) st.status[s] = 2;
    st.pos[s] = p + 1;
    for (int a = 0; a < add; a++) { st.fin_len[s * BEAM + have + a] = p + 2; st.fin_score[s * BEAM + have + a] = fsc[a]; }
  }
  __syncthreads();
  // Finished sequences: prefix of the source beam + eot.
  for (int a = 0; a < nfin_new; a++) {
    int* dst = st.fin_tok + ((size_t)s * BEAM + fin_base + a) * MAXP;
    for (int t = tid; t <= p; t += 128) dst[t] = otok[fsrc[a]][t];
    if (tid == 0) dst[p + 1] = ftk[a];
  }
  // New beams: history of the source beam + new token; position p+1 will be written by beam j itself.
  for (int k = tid; k < BEAM * (p + 1); k += 128) {
    int j = k / (p + 1), t = k % (p + 1);
    tok[j * MAXP + t] = otok[src[j]][t]; anc[j * MAXP + t] = oanc[src[j]][t];
  }
  if (tid < BEAM) { tok[tid * MAXP + p + 1] = ntok[tid]; anc[tid * MAXP + p + 1] = (uint8_t)tid; }
}

// OpenAI GreedyDecoder.update with n_group = best_of rows (temperature > 0): every row samples independently;
// a row that ended keeps appending eot and stops accumulating log-probabilities. Done when all rows ended.
// MODE_GREEDY (temperature 0, beam_size 1): every row takes the argmax (k_row_topk candidate 0, lowest index on ties,
// as torch.argmax); the 5 rows are identical, so the result equals n_group = 1.
__global__ void __launch_bounds__(32) k_sample_update(DecState st, int eot) {
  __shared__ int ended[BEAM];
  int i = blockIdx.x, tid = threadIdx.x;
  int s = st.row_slot[i * BEAM];
  if (st.status[s] != 1 || !(st.mode[s] & (MODE_SAMPLE | MODE_GREEDY))) return;
  int p = st.pos[s];
  const int first_pos = st.first_pos[s], last_step = st.last_step[s];
  int* tok = st.tok + (size_t)s * BEAM * MAXP; uint8_t* anc = st.anc + (size_t)s * BEAM * MAXP;
  if (p < first_pos) {
    if (tid < BEAM) anc[tid * MAXP + p + 1] = (uint8_t)tid;
    __syncwarp();
    if (tid == 0) st.pos[s] = p + 1;
    return;
  }
  if (tid < BEAM) {
    int r = i * BEAM + tid;
    bool done_before = (p > first_pos) && tok[tid * MAXP + p] == eot;
    int nt = done_before ? eot : st.cand_tok[r * NCAND];
    if (!done_before) st.sumlp[s * BEAM + tid] += st.cand_lp[r * NCAND];
    tok[tid * MAXP + p + 1] = nt; anc[tid * MAXP + p + 1] = (uint8_t)tid;
    ended[tid] = nt == eot;
  }
  __syncwarp();
  if (tid == 0) {
    bool all = true;
    for (int b = 0; b < BEAM; b++) all = all && ended[b];
    int step = p - first_pos;
    st.steps[s] = step + 1; st.pos[s] = p + 1;
    if (all || step >= last_step) st.status[s] = 2;
  }
}

// ------------------------------------------------------------------------------------------------
// Prompt prefill: the forced tokens before <|startoftranscript|> ([sot_prev] + previous-text prompt, up to 224) of
// one slot in ONE decoder pass (rows = positions) instead of one decode step per token. Same per-row math as the
// decode step (same batch-invariant GEMM family, same self-attention arithmetic, and the decode step's own split-key
// cross-attention kernels with positions grouped 5 per pseudo-slot), so the result is bit-identical to feeding the
// tokens one step at a time. K/V go to beam 0's region; every beam's ancestor entry for these positions is beam 0.
__global__ void k_pf_embed(const int* __restrict__ tok, const half* __restrict__ temb, const half* __restrict__ pemb, half* __restrict__ x) {
  int t = blockIdx.x, id = tok[t];
  for (int c = threadIdx.x; c < D; c += blockDim.x)
    x[(size_t)t * D + c] = f2h(h2f(temb[(size_t)id * D + c]) + h2f(pemb[(size_t)t * D + c]));
}
__global__ void k_pf_kv_store(DecState st, int s, const half* __restrict__ qkv, int layer) {
  int t = blockIdx.x;
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    st.selfkv[skv_off(st, s, 0, layer, 0, t) + c] = qkv[(size_t)t * 3 * D + D + c];
    st.selfkv[skv_off(st, s, 0, layer, 1, t) + c] = qkv[(size_t)t * 3 * D + 2 * D + c];
  }
}
__global__ void __launch_bounds__(64) k_pf_self_attn(DecState st, int s, const half* __restrict__ qkv, half* __restrict__ out, int layer) {
  __shared__ float qs[HD]; __shared__ float sc[MAXP]; __shared__ float sh[32];
  int p = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  qs[d] = h2f(qkv[(size_t)p * 3 * D + h * HD + d]);
  __syncthreads();
  float m = -INFINITY;
  for (int t = d; t <= p; t += 64) {
    const uint4* kp = reinterpret_cast<const uint4*>(st.selfkv + skv_off(st, s, 0, layer, 0, t) + h * HD);
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < 8; c++) {
      uint4 u = kp[c]; const half* hk = reinterpret_cast<const half*>(&u);
#pragma unroll
      for (int j = 0; j < 8; j++) acc += qs[c * 8 + j] * h2f(hk[j]);
    }
    sc[t] = acc; m = fmaxf(m, acc);
  }
  m = block_max<64>(m, sh);
  const float sl2 = 0.125f * 1.44269504088896340736f;
  float sum = 0.f;
  for (int t = d; t <= p; t += 64) { float e = exp2f(sc[t] * sl2 - m * sl2); sum += e; sc[t] = h2f(f2h(e)); }
  sum = block_sum<64>(sum, sh);
  float acc = 0.f;
  for (int t = 0; t <= p; t++) acc += sc[t] * h2f(st.selfkv[skv_off(st, s, 0, layer, 1, t) + h * HD + d]);
  out[(size_t)p * D + h * HD + d] = f2h(acc * (1.0f / sum));
}
__global__ void k_fill_int(int* __restrict__ v, int n, int x) { for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = x; }

// Slot initialisation: forced initial tokens (prompt + sot sequence) and the per-slot decoding options.
__global__ void k_init_slot(DecState st, int s, const int* __restrict__ init, int n_init, int sot_pos, int mode, float temp,
                            unsigned long long seed, int last_step, int start_pos) {
  int tid = threadIdx.x;
  for (int k = tid; k < BEAM * start_pos; k += blockDim.x)  // prefilled positions: K/V live in beam 0's region
    st.anc[((size_t)s * BEAM + k / start_pos) * MAXP + k % start_pos] = 0;
  for (int k = tid; k < BEAM * n_init; k += blockDim.x) {
    int b = k / n_init, t = k % n_init;
    st.tok[((size_t)s * BEAM + b) * MAXP + t] = init[t];
  }
  if (tid < BEAM) {
    if (start_pos == 0) st.anc[((size_t)s * BEAM + tid) * MAXP] = (uint8_t)tid;
    st.sumlp[s * BEAM + tid] = 0.f;
  }
  if (tid == 0) {
    st.pos[s] = start_pos; st.fin_n[s] = 0; st.status[s] = 1; st.steps[s] = 0;
    st.first_pos[s] = n_init - 1; st.sot_pos[s] = sot_pos; st.mode[s] = mode; st.temp[s] = temp; st.seed[s] = seed;
    st.last_step[s] = last_step; st.nsp[s] = -1.f; st.lang[s] = -1;
  }
}

// ------------------------------------------------------------------------------------------------
struct Tensor { void* ptr = nullptr; std::vector<long> shape; std::string dtype; };

struct Request {
  std::vector<int16_t> pcm;          // <= 30 s PCM (board path), or
  std::vector<uint16_t> mel;         // a ready [3000][128] fp16 log-mel window (long-form path)
  std::vector<int> init;             // forced initial tokens; empty = [sot, en, transcribe, notimestamps]
  int sot_pos = 0, mode = 0, last_step = -1; float temp = 0.f; unsigned long long seed = 0;
  const std::atomic<int>* cancel = nullptr;  // caller-owned flag: != 0 stops the request at the next step boundary
  std::function<void(Request*)> on_done;     // async completion (engine thread; the engine deletes the request after)
  std::mutex mu; std::condition_variable cv; bool done = false; int rc = 0;
  std::vector<int32_t> tokens; vcw_stats st{};
  double sum_logprob = 0; float no_speech = -1.f; int lang = -1;  // outputs of the selected sequence
  double t_submit = 0, t_admit = 0, t_encoded = 0;
  int slot = -1;
};

// Full-audio log10-mel for the long-form seek loop (transcribe() computes the floor from the global max).
struct MelJob {
  const float* pcm = nullptr; long n = 0;
  std::vector<float> logmel;   // [content][128] log10(clamp(power, 1e-10)) (before the floor and scaling)
  int content = 0; float gmax = -INFINITY;
  std::mutex mu; std::condition_variable cv; bool done = false; int rc = 0;
};

struct LtGemm {
  cublasLtHandle_t lt; void* ws; size_t ws_bytes;
  std::map<std::tuple<int, int, int, int>, cublasLtMatmulAlgo_t> algos;
  std::string cache_path; bool tune = true; bool dirty = false;
  bool invariant = false;  // one algorithm per (stage, N, K) for every M: row results independent of batch size
  bool enc16 = false;      // T1a (P tier, VCW_T1A=1): encoder GEMMs accumulate in fp16 (family key -4); set only inside encoder()
  bool dec_cutlass = false; // VCW_DEC_GEMM=1: decode/prefill GEMMs (M < 1500) through decode_gemm.cu (one per-element
                            // arithmetic for every tiling: batch-invariant, bandwidth-efficient at 5-30 rows)
  // Algorithm choice per (M, N, K, bias+2*ldd) is timed once (top heuristic candidates) and then pinned in
  // a cache file, so every later process runs the same kernel per shape (same bits run to run).
  void load_cache() {
    FILE* f = cache_path.empty() ? nullptr : fopen(cache_path.c_str(), "rb"); if (!f) return;
    int k[4]; cublasLtMatmulAlgo_t al;
    while (fread(k, sizeof(int), 4, f) == 4 && fread(&al, sizeof(al), 1, f) == 1) algos[std::make_tuple(k[0], k[1], k[2], k[3])] = al;
    fclose(f);
  }
  void save_cache() {
    if (cache_path.empty() || !dirty) return;
    FILE* f = fopen((cache_path + ".tmp").c_str(), "wb"); if (!f) return;
    for (auto& kv : algos) { int k[4] = {std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first), std::get<3>(kv.first)}; fwrite(k, sizeof(int), 4, f); fwrite(&kv.second, sizeof(kv.second), 1, f); }
    fclose(f); rename((cache_path + ".tmp").c_str(), cache_path.c_str()); dirty = false;
  }
  // D[M,N] (row-major) = X[M,K] * W[N,K]^T (+ bias[N]); fp16 in/out, fp32 accumulate (T0).
  void run(const half* X, const half* W, const half* bias, half* Dout, int M, int N, int K, cudaStream_t st, int ldd = 0, void* wsp = nullptr) {
    if (!ldd) ldd = N;
    if (dec_cutlass && invariant && M < 1500) {
      int rc = vcw_dec_gemm(X, W, bias, Dout, M, N, K, ldd, -1, st);
      if (rc) throw std::runtime_error("decode GEMM failed: " + std::to_string(rc) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
      return;
    }
    void* ws = wsp ? wsp : this->ws;
    const bool h16 = enc16 && invariant && M >= 1500;
    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, h16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, h16 ? CUDA_R_16F : CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (bias) {
      cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
      CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
      CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    cublasLtMatrixLayout_t la, lb, lc;
    CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, K, N, K));
    CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K));
    CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, ldd));
    auto key = std::make_tuple(invariant ? (M >= 1500 ? (h16 ? -4 : -1) : -2) : M, N, K, (bias ? 1 : 0) + 2 * ldd);
    float one = 1.f, zero = 0.f;
    const __half hone = __float2half(1.f), hzero = __float2half(0.f);
    const void* pa = h16 ? (const void*)&hone : (const void*)&one;
    const void* pz = h16 ? (const void*)&hzero : (const void*)&zero;
    auto it = algos.find(key);
    if (it == algos.end() && invariant) throw std::runtime_error("invariant GEMM family not tuned: N=" + std::to_string(N) + " K=" + std::to_string(K));
    if (it == algos.end()) {
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
      // T0: no reduced-precision (fp16) split-K reductions; accumulate in fp32 throughout.
      uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
      cublasLtMatmulHeuristicResult_t res[8]; int n = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, tune ? 8 : 1, res, &n));
      cublasLtMatmulPreferenceDestroy(pref);
      if (n < 1) throw std::runtime_error("no cuBLASLt algo");
      int best = 0;
      cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs));
      if (tune && n > 1 && cs == cudaStreamCaptureStatusNone) {
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float bestms = 1e30f;
        for (int c = 0; c < n; c++) {
          if (res[c].state != CUBLAS_STATUS_SUCCESS) continue;
          bool ok = cublasLtMatmul(lt, op, pa, W, la, X, lb, pz, Dout, lc, Dout, lc, &res[c].algo, ws, ws_bytes, st) == CUBLAS_STATUS_SUCCESS;
          if (!ok) continue;
          CK(cudaEventRecord(e0, st));
          for (int r = 0; r < 5; r++) CB(cublasLtMatmul(lt, op, pa, W, la, X, lb, pz, Dout, lc, Dout, lc, &res[c].algo, ws, ws_bytes, st));
          CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
          float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
          if (ms < bestms) { bestms = ms; best = c; }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
      }
      it = algos.emplace(key, res[best].algo).first; dirty = true;
    }
    CB(cublasLtMatmul(lt, op, pa, W, la, X, lb, pz, Dout, lc, Dout, lc, &it->second, ws, ws_bytes, st));
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
  }
};

// Batch-invariant algorithm choice for one GEMM family (fixed N, K; several M). Candidates are the union of
// the top heuristics at every M with split-K disabled (each output element is one in-order dot product in
// one kernel, so a row's bits cannot depend on M). The candidate with the least total time over all M wins.
void tune_family(LtGemm& g, int fam, const half* X, const half* W, const half* bias, half* Dout, int N, int K, int ldd,
                 const std::vector<int>& Ms, cudaStream_t st, void* ws) {
  auto key = std::make_tuple(fam, N, K, (bias ? 1 : 0) + 2 * ldd);
  if (g.algos.count(key)) return;
  const bool h16 = fam == -4;  // T1a encoder family: fp16 accumulation
  cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, h16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, h16 ? CUDA_R_16F : CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (bias) {
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  cublasLtMatrixLayout_t la; CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, K, N, K));
  std::vector<cublasLtMatrixLayout_t> lbs, lcs;
  for (int M : Ms) { cublasLtMatrixLayout_t lb, lc; CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K)); CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, ldd)); lbs.push_back(lb); lcs.push_back(lc); }
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g.ws_bytes, sizeof(g.ws_bytes)));
  uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
  std::vector<cublasLtMatmulAlgo_t> cands;
  for (size_t m = 0; m < Ms.size(); m++) {
    cublasLtMatmulHeuristicResult_t res[8]; int n = 0;
    CB(cublasLtMatmulAlgoGetHeuristic(g.lt, op, la, lbs[m], lcs[m], lcs[m], pref, 8, res, &n));
    for (int c = 0; c < n; c++) {
      if (res[c].state != CUBLAS_STATUS_SUCCESS) continue;
      bool dup = false; for (auto& a : cands) if (!memcmp(&a, &res[c].algo, sizeof(a))) dup = true;
      if (!dup) cands.push_back(res[c].algo);
    }
  }
  cublasLtMatmulPreferenceDestroy(pref);
  float one = 1.f, zero = 0.f, best = 1e30f; int bi = -1;
  const __half hone = __float2half(1.f), hzero = __float2half(0.f);
  const void* pa = h16 ? (const void*)&hone : (const void*)&one; const void* pz = h16 ? (const void*)&hzero : (const void*)&zero;
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (size_t c = 0; c < cands.size(); c++) {
    float total = 0.f; bool ok = true;
    for (size_t m = 0; m < Ms.size() && ok; m++) {
      cublasLtMatmulHeuristicResult_t chk;
      if (cublasLtMatmulAlgoCheck(g.lt, op, la, lbs[m], lcs[m], lcs[m], &cands[c], &chk) != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > g.ws_bytes) { ok = false; break; }
      int32_t splitk = 1; size_t sz = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&cands[c], CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
      if (splitk > 1) { ok = false; break; }
      if (cublasLtMatmul(g.lt, op, pa, W, la, X, lbs[m], pz, Dout, lcs[m], Dout, lcs[m], &cands[c], ws, g.ws_bytes, st) != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
      CK(cudaEventRecord(e0, st));
      for (int r = 0; r < 3; r++) CB(cublasLtMatmul(g.lt, op, pa, W, la, X, lbs[m], pz, Dout, lcs[m], Dout, lcs[m], &cands[c], ws, g.ws_bytes, st));
      CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); total += ms;
    }
    if (ok && total < best) { best = total; bi = (int)c; }
  }
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  for (auto& l : lbs) cublasLtMatrixLayoutDestroy(l);
  for (auto& l : lcs) cublasLtMatrixLayoutDestroy(l);
  cublasLtMatrixLayoutDestroy(la); cublasLtMatmulDescDestroy(op);
  if (bi < 0) throw std::runtime_error("no batch-invariant algo for N=" + std::to_string(N) + " K=" + std::to_string(K));
  g.algos.emplace(key, cands[bi]); g.dirty = true;
}

struct Engine {
  vcw_config cfg{};
  int S1 = 0, Rmax = 0;
  cudaStream_t st = nullptr;    // decode stream (high priority)
  cudaStream_t est = nullptr;   // encoder/admission stream (== st unless overlap)
  void* ws_enc = nullptr;       // cuBLASLt workspace of the encoder stream
  bool overlap = false; bool enc_busy = false; cudaEvent_t ev_enc = nullptr; double enc_t0 = 0;
  std::vector<Request*> pending; std::vector<int> pending_slots;
  LtGemm gemm{};
  std::unordered_map<std::string, Tensor> W;
  void* wbuf = nullptr;
  // meta
  int eot = 50257, blank0 = 220, init_tok[4] = {0, 0, 0, 0}, sample_begin = 4, sample_len = 224, ts_begin = 50365;
  TokInfo tki{};
  int* d_init = nullptr; int* h_init = nullptr;   // [max_enc_batch][MAXP] staging for slot initial tokens
  bool use_prefill = true;                       // VCW_PREFILL (default 1): one-pass prompt prefill
  bool fused_gelu = false; int gelu_cfg = 0;     // VCW_FUSED_GELU / VCW_GELU_CFG: fc1 + exact-erf GELU in one CUTLASS GEMM
  bool t1a = false;                              // VCW_T1A=1: P-tier row, fp16-accumulate encoder GEMMs (WHISPER-22)
  bool topk_wide = false;                        // VCW_TOPK1024=1: logits filter/top-k with 1024 threads per row (c1/c4 steps)
  half *p_x = nullptr, *p_h = nullptr, *p_qkv = nullptr, *p_att = nullptr, *p_y = nullptr, *p_q = nullptr, *p_f = nullptr;
  int* p_rowslot = nullptr; float* p_xpart = nullptr;   // prefill pseudo-slots for the split-key cross-attention
  void prefill(int s, int P, cudaStream_t strm);
  int kvp = MAXP;                                 // self K/V positions per beam (VCW_MAX_CTX)
  std::deque<struct MelJob*> mel_jobs;            // long-form full-audio log-mel jobs (run on the engine thread)
  void run_mel_job(struct MelJob* j);
  void cancel_scan();
  void complete(Request* r, int rc);
  uint32_t* d_supmask = nullptr;
  // mel
  float *d_win = nullptr, *d_dft = nullptr, *d_audio = nullptr, *d_F = nullptr, *d_Z = nullptr, *d_P = nullptr, *d_M = nullptr;
  int16_t* d_pcm = nullptr; int16_t* h_pcm = nullptr;
  // encoder workspace
  half *e_mel = nullptr, *e_col = nullptr, *e_y1 = nullptr, *e_x = nullptr, *e_h = nullptr, *e_qkv = nullptr, *e_att = nullptr, *e_y = nullptr, *e_f = nullptr;
  float* e_lse = nullptr;
  // decoder
  DecState ds{};
  half* d_xkv_tmp = nullptr;
  half *d_x = nullptr, *d_h = nullptr, *d_qkv = nullptr, *d_att = nullptr, *d_y = nullptr, *d_q = nullptr, *d_f = nullptr, *d_logits = nullptr;
  int *h_rowslot = nullptr, *h_rowbeam = nullptr, *h_status = nullptr;
  std::map<int, cudaGraphExec_t> graphs;
  // scheduling
  std::mutex mu; std::condition_variable cv; std::deque<Request*> queue; bool stop = false;
  std::thread worker;
  std::vector<Request*> slot_req;   // size S1-1
  std::vector<int> active;          // sorted active slots
  int cur_bucket = 0; bool rows_dirty = true;
  std::string fatal;
  std::vector<std::pair<int, cudaEvent_t>>* prof = nullptr;
  long long dev_bytes = 0;          // device memory taken by create (cudaMemGetInfo delta)

  const half* wh(const std::string& n) { auto it = W.find(n); if (it == W.end()) throw std::runtime_error("missing tensor " + n); return (const half*)it->second.ptr; }
  const float* wf(const std::string& n) { auto it = W.find(n); if (it == W.end()) throw std::runtime_error("missing tensor " + n); return (const float*)it->second.ptr; }

  void load(const std::string& dir);
  std::string load_gguf(const std::string& file);
  void alloc();
  void mel(int b, int n, cudaStream_t s);
  void encoder(int B);
  void decode_step_body(int nb);
  void run_decode_step();
  void admit(std::vector<Request*>& reqs);
  void admit_async(std::vector<Request*>& reqs);
  void poll_encoder(bool wait);
  void finalize(int slot);
  void stage_input(int b, Request* r);
  void init_slot(int s, int b, Request* r, cudaStream_t strm);
  void loop();
};

// Minimal JSON helpers for the pack index / meta (flat, trusted, produced by convert.py).
std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("cannot open " + p); return std::string(std::istreambuf_iterator<char>(f), {}); }
long json_int(const std::string& s, size_t from, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"", from); if (k == std::string::npos) throw std::runtime_error(std::string("meta key ") + key);
  size_t c = s.find(':', k); return std::stol(s.substr(c + 1));
}
std::vector<long> json_int_list(const std::string& s, size_t from, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"", from); if (k == std::string::npos) throw std::runtime_error(std::string("meta key ") + key);
  size_t a = s.find('[', k), e = s.find(']', a); std::vector<long> v; std::string body = s.substr(a + 1, e - a - 1);
  size_t i = 0; while (i < body.size()) { while (i < body.size() && (body[i] == ' ' || body[i] == ',' || body[i] == '\n')) i++; if (i >= body.size()) break; size_t j = i; while (j < body.size() && body[j] != ',') j++; v.push_back(std::stol(body.substr(i, j - i))); i = j; }
  return v;
}

// The Whisper GGUF pack (models/whisper/gguf_pack.h) laid out exactly as tools/convert.py writes whisper.vcw:
// fused q|k|v and cross k|v (zero k biases), FP32 LayerNorm, every other tensor FP16. The GGUF stores 1-D tensors and
// positional embeddings as exact FP32 upcasts of the FP16 checkpoint, so the FP16 values are recovered bit for bit.
std::string Engine::load_gguf(const std::string& file) {
  namespace gg = vc::whisper::gguf;
  gg::Pack pk(file);
  struct Part { const gg::Tensor* t; bool zeros; int64_t n; };
  struct Entry { std::string name; bool f32; std::vector<long> shape; std::vector<Part> parts; size_t offset = 0, nbytes = 0; };
  std::vector<Entry> entries;
  auto T = [&](const std::string& n) { return &pk.tensor(n); };
  auto shape_of = [](const gg::Tensor* t) { std::vector<long> s; for (auto it = t->ne.rbegin(); it != t->ne.rend(); ++it) s.push_back((long)*it); return s; };
  auto half = [&](const std::string& dst, const std::string& src) { entries.push_back({dst, false, shape_of(T(src)), {{T(src), false, 0}}}); };
  auto full = [&](const std::string& dst, const std::string& src) { entries.push_back({dst, true, shape_of(T(src)), {{T(src), false, 0}}}); };
  auto fuse = [&](const std::string& p, const std::string& d) {
    const gg::Tensor *q = T(p + ".query.weight"), *k = T(p + ".key.weight"), *v = T(p + ".value.weight");
    entries.push_back({d + ".qkv.weight", false, {3 * (long)q->ne[1], (long)q->ne[0]}, {{q, false, 0}, {k, false, 0}, {v, false, 0}}});
    const gg::Tensor *qb = T(p + ".query.bias"), *vb = T(p + ".value.bias");
    entries.push_back({d + ".qkv.bias", false, {3 * (long)qb->ne[0]}, {{qb, false, 0}, {nullptr, true, qb->ne[0]}, {vb, false, 0}}});
    half(d + ".out.weight", p + ".out.weight"); half(d + ".out.bias", p + ".out.bias");
  };
  const int n_audio = (int)pk.integer("whisper.n_audio_layer"), n_text = (int)pk.integer("whisper.n_text_layer");
  const long state = (long)pk.integer("whisper.n_audio_state");
  for (const char* c : {"conv1", "conv2"}) {
    const gg::Tensor* w = T(std::string("encoder.") + c + ".weight");
    entries.push_back({std::string("enc.") + c + ".weight", false, {state, (long)(w->elements() / state)}, {{w, false, 0}}});
    const gg::Tensor* b = T(std::string("encoder.") + c + ".bias");
    entries.push_back({std::string("enc.") + c + ".bias", false, {(long)b->elements()}, {{b, false, 0}}});
  }
  half("enc.pos", "encoder.positional_embedding");
  for (int i = 0; i < n_audio; ++i) {
    const std::string p = "encoder.blocks." + std::to_string(i), d = "enc." + std::to_string(i);
    full(d + ".ln1.weight", p + ".attn_ln.weight"); full(d + ".ln1.bias", p + ".attn_ln.bias");
    fuse(p + ".attn", d + ".attn");
    full(d + ".ln2.weight", p + ".mlp_ln.weight"); full(d + ".ln2.bias", p + ".mlp_ln.bias");
    half(d + ".fc1.weight", p + ".mlp.0.weight"); half(d + ".fc1.bias", p + ".mlp.0.bias");
    half(d + ".fc2.weight", p + ".mlp.2.weight"); half(d + ".fc2.bias", p + ".mlp.2.bias");
  }
  full("enc.ln_post.weight", "encoder.ln_post.weight"); full("enc.ln_post.bias", "encoder.ln_post.bias");
  half("dec.tok_emb", "decoder.token_embedding.weight");
  half("dec.pos", "decoder.positional_embedding");
  Entry xw{"dec.xkv.weight", false, {}, {}}, xb{"dec.xkv.bias", false, {}, {}};
  for (int i = 0; i < n_text; ++i) {
    const std::string p = "decoder.blocks." + std::to_string(i), d = "dec." + std::to_string(i);
    full(d + ".ln1.weight", p + ".attn_ln.weight"); full(d + ".ln1.bias", p + ".attn_ln.bias");
    fuse(p + ".attn", d + ".attn");
    full(d + ".lnx.weight", p + ".cross_attn_ln.weight"); full(d + ".lnx.bias", p + ".cross_attn_ln.bias");
    half(d + ".xq.weight", p + ".cross_attn.query.weight"); half(d + ".xq.bias", p + ".cross_attn.query.bias");
    half(d + ".xo.weight", p + ".cross_attn.out.weight"); half(d + ".xo.bias", p + ".cross_attn.out.bias");
    const gg::Tensor* vb = T(p + ".cross_attn.value.bias");
    xw.parts.push_back({T(p + ".cross_attn.key.weight"), false, 0}); xw.parts.push_back({T(p + ".cross_attn.value.weight"), false, 0});
    xb.parts.push_back({nullptr, true, vb->ne[0]}); xb.parts.push_back({vb, false, 0});
    full(d + ".ln2.weight", p + ".mlp_ln.weight"); full(d + ".ln2.bias", p + ".mlp_ln.bias");
    half(d + ".fc1.weight", p + ".mlp.0.weight"); half(d + ".fc1.bias", p + ".mlp.0.bias");
    half(d + ".fc2.weight", p + ".mlp.2.weight"); half(d + ".fc2.bias", p + ".mlp.2.bias");
  }
  xw.shape = {2L * n_text * state, state}; xb.shape = {2L * n_text * state};
  entries.push_back(xw); entries.push_back(xb);
  full("dec.ln.weight", "decoder.ln.weight"); full("dec.ln.bias", "decoder.ln.bias");
  full("mel_filters", "whisper.mel_filters");
  size_t data = 0;
  for (auto& e : entries) {
    int64_t n = 0;
    for (auto& part : e.parts) n += part.zeros ? part.n : part.t->elements();
    e.nbytes = (size_t)n * (e.f32 ? 4 : 2);
    data += (256 - data % 256) % 256;
    e.offset = data;
    data += e.nbytes;
  }
  // One entry at a time through a small host buffer; each source tensor's file pages are dropped once copied.
  CK(cudaMalloc(&wbuf, data));
  // VCW_GGUF_COMPARE=<convert.py pack dir>: check every tensor against the Python-converted pack, byte for byte.
  FILE* ref = nullptr; std::string hdr; long base = 0; size_t checked = 0;
  std::string rp = getenv("VCW_GGUF_COMPARE") ? std::string(getenv("VCW_GGUF_COMPARE")) + "/whisper.vcw" : std::string();
  if (!rp.empty()) {
    ref = fopen(rp.c_str(), "rb"); if (!ref) throw std::runtime_error("cannot open " + rp);
    char magic[4]; uint64_t hl; if (fread(magic, 1, 4, ref) != 4 || fread(&hl, 8, 1, ref) != 1) throw std::runtime_error("bad reference pack");
    hdr.assign(hl, '\0'); if (fread(&hdr[0], 1, hl, ref) != hl) throw std::runtime_error("bad reference header");
    base = ftell(ref); base += (256 - base % 256) % 256;
  }
  std::vector<char> host;
  for (auto& e : entries) {
    host.assign(e.nbytes, 0);
    char* out = host.data();
    for (auto& part : e.parts) {
      const int64_t n = part.zeros ? part.n : part.t->elements();
      for (int64_t i = 0; i < n; ++i) {
        if (e.f32) { const float f = part.zeros ? 0.f : gg::Pack::float_at(*part.t, i); memcpy(out, &f, 4); out += 4; }
        else { const uint16_t h = part.zeros ? 0 : gg::Pack::half_at(*part.t, i); memcpy(out, &h, 2); out += 2; }
      }
      if (!part.zeros) pk.release(*part.t);
    }
    CK(cudaMemcpy((char*)wbuf + e.offset, host.data(), e.nbytes, cudaMemcpyHostToDevice));
    if (ref) {
      size_t i = hdr.find("\"" + e.name + "\": {\"dtype\"");
      if (i == std::string::npos) throw std::runtime_error("reference pack lacks " + e.name);
      long off = json_int(hdr, i, "offset"), nb = json_int(hdr, i, "nbytes");
      if ((size_t)nb != e.nbytes) throw std::runtime_error("size differs for " + e.name);
      std::vector<char> buf(nb); fseek(ref, base + off, SEEK_SET);
      if (fread(buf.data(), 1, nb, ref) != (size_t)nb || memcmp(buf.data(), host.data(), nb)) throw std::runtime_error("bytes differ for " + e.name);
      ++checked;
    }
  }
  std::vector<char>().swap(host);
  for (auto& e : entries) { Tensor t; t.dtype = e.f32 ? "f32" : "f16"; t.shape = e.shape; t.ptr = (char*)wbuf + e.offset; W[e.name] = t; }
  if (ref) {
    fclose(ref);
    fprintf(stderr, "vck-cuda: GGUF tensors byte-identical to %s (%zu tensors)\n", rp.c_str(), checked);
  }
  return pk.string("whisper.native.meta_json");
}

void Engine::load(const std::string& dir) {
  std::string meta;
  if (const std::string gguf = vc::whisper::gguf::find_pack(dir); !gguf.empty()) {
    meta = load_gguf(gguf);
  } else {
  std::string pack = dir + "/whisper.vcw";
  FILE* f = fopen(pack.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + pack);
  char magic[4]; uint64_t hl; if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "VCW1", 4) || fread(&hl, 8, 1, f) != 1) throw std::runtime_error("bad pack");
  std::string hdr(hl, '\0'); if (fread(&hdr[0], 1, hl, f) != hl) throw std::runtime_error("bad header");
  long base = ftell(f); base += (256 - base % 256) % 256;
  fseek(f, 0, SEEK_END); long fsz = ftell(f); size_t data = fsz - base;
  std::vector<char> host(data);
  fseek(f, base, SEEK_SET); if (fread(host.data(), 1, data, f) != data) throw std::runtime_error("short pack"); fclose(f);
  CK(cudaMalloc(&wbuf, data)); CK(cudaMemcpy(wbuf, host.data(), data, cudaMemcpyHostToDevice));
  // parse {"name": {"dtype": "f16", "nbytes": n, "offset": o, "shape": [..]}, ...}
  size_t i = 0;
  while ((i = hdr.find("\": {\"dtype\"", i)) != std::string::npos) {
    size_t q = hdr.rfind('"', i - 1); std::string name = hdr.substr(q + 1, i - q - 1);
    Tensor t; size_t dq = hdr.find('"', hdr.find(':', i + 4) + 1); t.dtype = hdr.substr(dq + 1, 3);
    long off = json_int(hdr, i, "offset"); t.shape = json_int_list(hdr, i, "shape");
    t.ptr = (char*)wbuf + off; W[name] = t; i += 4;
  }
  meta = slurp(dir + "/meta.json");
  }
  eot = (int)json_int(meta, 0, "eot"); ts_begin = (int)json_int(meta, 0, "timestamp_begin");
  sample_begin = (int)json_int(meta, 0, "sample_begin"); sample_len = (int)json_int(meta, 0, "sample_len");
  auto it = json_int_list(meta, 0, "initial_tokens"); if (it.size() != 4 || sample_begin != 4) throw std::runtime_error("unexpected initial tokens");
  for (int k = 0; k < 4; k++) init_tok[k] = (int)it[k];
  auto blank = json_int_list(meta, 0, "suppress_blank_tokens"); if (blank.size() != 2 || blank[1] != eot) throw std::runtime_error("unexpected blank set");
  blank0 = (int)blank[0];
  auto sup = json_int_list(meta, 0, "suppress_tokens");
  std::vector<uint32_t> mask((VOCAB + 31) / 32, 0u);
  for (long t : sup) if (t >= 0 && t < VOCAB) mask[t >> 5] |= 1u << (t & 31);
  CK(cudaMalloc(&d_supmask, mask.size() * 4)); CK(cudaMemcpy(d_supmask, mask.data(), mask.size() * 4, cudaMemcpyHostToDevice));
  if (sample_begin + sample_len + 1 > MAXP) throw std::runtime_error("MAXP too small");
  // Special tokens of the v3 multilingual vocabulary (whisper.tokenizer order), checked against meta.json.
  int sot = (int)json_int(meta, 0, "sot");
  tki.eot = eot; tki.ts_begin = ts_begin; tki.no_ts = ts_begin - 1; tki.no_speech = (int)json_int(meta, 0, "no_speech");
  tki.lang0 = sot + 1; tki.nlang = (ts_begin - 6) - tki.lang0;   // translate = ts_begin - 6 follows the languages
  if (tki.no_speech != ts_begin - 2 || tki.nlang != 100 || init_tok[0] != sot) throw std::runtime_error("unexpected special-token layout");
}

template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

void Engine::alloc() {
  int B = cfg.max_enc_batch;
  S1 = cfg.max_slots + 1; Rmax = BEAM * cfg.max_slots;
  // mel
  std::vector<float> win(N_FFT), dft((size_t)N_FFT * 2 * N_BINS);
  for (int n = 0; n < N_FFT; n++) win[n] = (float)(0.5 - 0.5 * std::cos(2.0 * M_PI * n / N_FFT));
  for (int n = 0; n < N_FFT; n++) for (int m = 0; m < N_BINS; m++) {
    double a = 2.0 * M_PI * (double)((long)m * n % N_FFT) / N_FFT;
    dft[(size_t)n * 2 * N_BINS + 2 * m] = (float)std::cos(a); dft[(size_t)n * 2 * N_BINS + 2 * m + 1] = (float)(-std::sin(a));
  }
  d_win = dalloc<float>(N_FFT); CK(cudaMemcpy(d_win, win.data(), N_FFT * 4, cudaMemcpyHostToDevice));
  d_dft = dalloc<float>(dft.size()); CK(cudaMemcpy(d_dft, dft.data(), dft.size() * 4, cudaMemcpyHostToDevice));
  int maxf = MAX_SAMPLES / HOP + 8;
  d_pcm = dalloc<int16_t>((size_t)B * MAX_SAMPLES); CK(cudaMallocHost(&h_pcm, (size_t)B * MAX_SAMPLES * 2));
  d_audio = dalloc<float>(MAX_SAMPLES);
  d_F = dalloc<float>((size_t)maxf * N_FFT); d_Z = dalloc<float>((size_t)maxf * 2 * N_BINS);
  d_P = dalloc<float>((size_t)maxf * N_BINS); d_M = dalloc<float>((size_t)maxf * N_MELS);
  // encoder
  size_t MT = (size_t)B * T_ENC;
  e_mel = dalloc<half>((size_t)B * N_FRAMES * N_MELS);
  e_col = dalloc<half>(std::max((size_t)B * N_FRAMES * N_MELS * 3, MT * D * 3));
  e_y1 = dalloc<half>((size_t)B * N_FRAMES * D);
  e_x = dalloc<half>(MT * D); e_h = dalloc<half>(MT * D); e_qkv = dalloc<half>(MT * 3 * D);
  e_att = dalloc<half>(MT * D); e_y = dalloc<half>(MT * D); e_f = dalloc<half>(MT * FF);
  e_lse = dalloc<float>((size_t)B * NH * T_ENC);
  // decoder state
  ds.row_slot = dalloc<int>(Rmax); ds.row_beam = dalloc<int>(Rmax);
  ds.tok = dalloc<int>((size_t)S1 * BEAM * MAXP); ds.anc = dalloc<uint8_t>((size_t)S1 * BEAM * MAXP);
  ds.pos = dalloc<int>(S1); ds.sumlp = dalloc<float>((size_t)S1 * BEAM);
  ds.fin_n = dalloc<int>(S1); ds.fin_len = dalloc<int>((size_t)S1 * BEAM); ds.fin_score = dalloc<float>((size_t)S1 * BEAM);
  ds.fin_tok = dalloc<int>((size_t)S1 * BEAM * MAXP); ds.status = dalloc<int>(S1); ds.steps = dalloc<int>(S1);
  ds.cand_lp = dalloc<float>((size_t)Rmax * NCAND); ds.cand_tok = dalloc<int>((size_t)Rmax * NCAND);
  ds.selfkv = dalloc<half>((size_t)S1 * BEAM * N_DEC * 2 * kvp * D);
  ds.xkv = dalloc<half>((size_t)S1 * T_ENC * XKV_W); d_xkv_tmp = dalloc<half>((size_t)T_ENC * XKV_W);
  ds.xpart = dalloc<float>((size_t)S1 * NH * XSPLIT * BEAM * (HD + 2));
  d_x = dalloc<half>((size_t)Rmax * D); d_h = dalloc<half>((size_t)Rmax * D); d_qkv = dalloc<half>((size_t)Rmax * 3 * D);
  d_att = dalloc<half>((size_t)Rmax * D); d_y = dalloc<half>((size_t)Rmax * D); d_q = dalloc<half>((size_t)Rmax * D);
  d_f = dalloc<half>((size_t)Rmax * FF); d_logits = dalloc<half>((size_t)Rmax * VPAD);
  CK(cudaMallocHost(&h_rowslot, Rmax * 4)); CK(cudaMallocHost(&h_rowbeam, Rmax * 4)); CK(cudaMallocHost(&h_status, S1 * 4));
  ds.kvp = kvp;
  ds.first_pos = dalloc<int>(S1); ds.last_step = dalloc<int>(S1); ds.sot_pos = dalloc<int>(S1); ds.mode = dalloc<int>(S1);
  ds.temp = dalloc<float>(S1); ds.seed = dalloc<unsigned long long>(S1); ds.nsp = dalloc<float>(S1); ds.lang = dalloc<int>(S1);
  d_init = dalloc<int>((size_t)B * MAXP); CK(cudaMallocHost(&h_init, (size_t)B * MAXP * 4));
  p_x = dalloc<half>((size_t)MAXP * D); p_h = dalloc<half>((size_t)MAXP * D); p_qkv = dalloc<half>((size_t)MAXP * 3 * D);
  p_att = dalloc<half>((size_t)MAXP * D); p_y = dalloc<half>((size_t)MAXP * D); p_q = dalloc<half>((size_t)MAXP * D);
  p_f = dalloc<half>((size_t)MAXP * FF);
  p_rowslot = dalloc<int>(MAXP + BEAM); p_xpart = dalloc<float>((size_t)(MAXP / BEAM + 1) * NH * XSPLIT * BEAM * (HD + 2));
  slot_req.assign(cfg.max_slots, nullptr);
}

void Engine::mel(int b, int n, cudaStream_t s) {
  int content = n / HOP;                       // = mel.shape[-1] - N_FRAMES in transcribe()
  int total = (n + MAX_SAMPLES) / HOP;         // frames of the padded signal after dropping the last
  int nf = std::min(content + 4, total);       // frames beyond content+3 are exact zeros (log = -10)
  k_pcm_to_float<<<(n + 255) / 256, 256, 0, s>>>(d_pcm + (size_t)b * MAX_SAMPLES, d_audio, n);
  k_frames<<<nf, 128, 0, s>>>(d_audio, n, d_win, d_F, nf);
  sgemm_cm(false, 2 * N_BINS, nf, N_FFT, d_dft, 2 * N_BINS, d_F, N_FFT, d_Z, 2 * N_BINS, s);
  k_power<<<(nf * N_BINS + 255) / 256, 256, 0, s>>>(d_Z, d_P, nf);
  sgemm_cm(true, N_MELS, nf, N_BINS, wf("mel_filters"), N_BINS, d_P, N_BINS, d_M, N_MELS, s);
  k_logmel<<<1, 1024, 0, s>>>(d_M, nf, content, e_mel + (size_t)b * N_FRAMES * N_MELS);
}

void Engine::encoder(int B) {
  cudaStream_t s = est;
  struct Enc16 { LtGemm& g; Enc16(LtGemm& g_, bool on) : g(g_) { g.enc16 = on; } ~Enc16() { g.enc16 = false; } } enc16_scope(gemm, t1a);
  size_t MT = (size_t)B * T_ENC;
  // Optional S0 profiling: record an event after each op, tagged with its class (see vcw_bench).
  auto mark = [&](int cat) { if (prof) { cudaEvent_t ev; cudaEventCreate(&ev); cudaEventRecord(ev, s); prof->push_back({cat, ev}); } };
  mark(-1);
  {
    size_t n = (size_t)B * N_FRAMES * N_MELS * 3;
    k_im2col1<<<(n + 255) / 256, 256, 0, s>>>(e_mel, e_col, B);
    gemm.run(e_col, wh("enc.conv1.weight"), wh("enc.conv1.bias"), e_y1, B * N_FRAMES, D, N_MELS * 3, s, 0, ws_enc);
    size_t ny = (size_t)B * N_FRAMES * D; k_gelu<<<(ny / 8 + 255) / 256, 256, 0, s>>>(e_y1, ny);
    size_t n2 = MT * D * 3;
    k_im2col2<<<(n2 + 255) / 256, 256, 0, s>>>(e_y1, e_col, B);
    gemm.run(e_col, wh("enc.conv2.weight"), wh("enc.conv2.bias"), e_x, (int)MT, D, D * 3, s, 0, ws_enc);
    size_t nx = MT * D; k_gelu_pos<<<(nx + 255) / 256, 256, 0, s>>>(e_x, wh("enc.pos"), nx);
  }
  mark(0);
  const half* yprev = nullptr;
  for (int l = 0; l < N_ENC; l++) {
    std::string p = "enc." + std::to_string(l) + ".";
    k_add_ln<<<(int)MT, 256, 0, s>>>(e_x, yprev, e_h, wf(p + "ln1.weight"), wf(p + "ln1.bias"), (int)MT); mark(1);
    gemm.run(e_h, wh(p + "attn.qkv.weight"), wh(p + "attn.qkv.bias"), e_qkv, (int)MT, 3 * D, D, s, 0, ws_enc); mark(2);
    vcw_fa2_fwd_hdim64(e_qkv, e_qkv + D, e_qkv + 2 * D, e_att, e_lse, B, T_ENC, NH, 3 * D, (long long)T_ENC * 3 * D, D,
                       (long long)T_ENC * D, 0.125f, s); mark(3);
    gemm.run(e_att, wh(p + "attn.out.weight"), wh(p + "attn.out.bias"), e_y, (int)MT, D, D, s, 0, ws_enc); mark(4);
    k_add_ln<<<(int)MT, 256, 0, s>>>(e_x, e_y, e_h, wf(p + "ln2.weight"), wf(p + "ln2.bias"), (int)MT); mark(1);
    if (fused_gelu) {
      int rc = vcw_gemm_bias_gelu(e_h, wh(p + "fc1.weight"), wh(p + "fc1.bias"), e_f, (int)MT, FF, D, gelu_cfg, s);
      if (rc) throw std::runtime_error("fused fc1+GELU GEMM failed: " + std::to_string(rc));
      mark(5); mark(6);
    } else {
      gemm.run(e_h, wh(p + "fc1.weight"), wh(p + "fc1.bias"), e_f, (int)MT, FF, D, s, 0, ws_enc); mark(5);
      size_t nf = MT * FF; k_gelu<<<(nf / 8 + 255) / 256, 256, 0, s>>>(e_f, nf); mark(6);
    }
    gemm.run(e_f, wh(p + "fc2.weight"), wh(p + "fc2.bias"), e_y, (int)MT, D, FF, s, 0, ws_enc); mark(7);
    yprev = e_y;
  }
  k_add_ln<<<(int)MT, 256, 0, s>>>(e_x, yprev, e_h, wf("enc.ln_post.weight"), wf("enc.ln_post.bias"), (int)MT); mark(1);
  // e_h now holds audio_features [B][1500][1280]
}

void Engine::decode_step_body(int nb) {
  cudaStream_t s = st; int R = nb * BEAM;
  auto mark = [&](int cat) { if (prof) { cudaEvent_t ev; cudaEventCreate(&ev); cudaEventRecord(ev, s); prof->push_back({cat, ev}); } };
  mark(-1);
  k_embed<<<R, 256, 0, s>>>(ds, wh("dec.tok_emb"), wh("dec.pos"), d_x); mark(0);
  const half* yprev = nullptr;
  for (int l = 0; l < N_DEC; l++) {
    std::string p = "dec." + std::to_string(l) + ".";
    k_add_ln<<<R, 256, 0, s>>>(d_x, yprev, d_h, wf(p + "ln1.weight"), wf(p + "ln1.bias"), R); mark(1);
    gemm.run(d_h, wh(p + "attn.qkv.weight"), wh(p + "attn.qkv.bias"), d_qkv, R, 3 * D, D, s); mark(2);
    k_self_attn<<<dim3(R, NH), 64, 0, s>>>(ds, d_qkv, d_att, l); mark(3);
    gemm.run(d_att, wh(p + "attn.out.weight"), wh(p + "attn.out.bias"), d_y, R, D, D, s); mark(4);
    k_add_ln<<<R, 256, 0, s>>>(d_x, d_y, d_h, wf(p + "lnx.weight"), wf(p + "lnx.bias"), R); mark(1);
    gemm.run(d_h, wh(p + "xq.weight"), wh(p + "xq.bias"), d_q, R, D, D, s); mark(4);
    k_cross_part<<<dim3(nb, NH, XSPLIT), 128, 0, s>>>(ds, d_q, l);
    k_cross_combine<<<dim3(nb, NH), BEAM * HD, 0, s>>>(ds, d_att); mark(5);
    gemm.run(d_att, wh(p + "xo.weight"), wh(p + "xo.bias"), d_y, R, D, D, s); mark(4);
    k_add_ln<<<R, 256, 0, s>>>(d_x, d_y, d_h, wf(p + "ln2.weight"), wf(p + "ln2.bias"), R); mark(1);
    gemm.run(d_h, wh(p + "fc1.weight"), wh(p + "fc1.bias"), d_f, R, FF, D, s); mark(6);
    size_t nf = (size_t)R * FF; k_gelu<<<(nf / 8 + 255) / 256, 256, 0, s>>>(d_f, nf); mark(0);
    gemm.run(d_f, wh(p + "fc2.weight"), wh(p + "fc2.bias"), d_y, R, D, FF, s); mark(6);
    yprev = d_y;
  }
  k_add_ln<<<R, 256, 0, s>>>(d_x, yprev, d_h, wf("dec.ln.weight"), wf("dec.ln.bias"), R); mark(1);
  gemm.run(d_h, wh("dec.tok_emb"), nullptr, d_logits, R, VOCAB, D, s, VPAD); mark(7);
  if (topk_wide) k_row_topk<1024><<<R, 1024, 0, s>>>(ds, d_logits, d_supmask, blank0, eot, tki);
  else k_row_topk<256><<<R, 256, 0, s>>>(ds, d_logits, d_supmask, blank0, eot, tki);
  mark(8);
  k_beam_update<<<nb, 128, 0, s>>>(ds, eot);
  k_sample_update<<<nb, 32, 0, s>>>(ds, eot); mark(8);
}

int bucket_for(int n) { for (int b : kBuckets) if (b >= n) return b; return n; }

void Engine::run_decode_step() {
  int n = (int)active.size();
  int nb = std::min(bucket_for(n), cfg.max_slots);
  if (rows_dirty || nb != cur_bucket) {
    int dummy = S1 - 1;
    for (int i = 0; i < nb; i++) for (int b = 0; b < BEAM; b++) {
      h_rowslot[i * BEAM + b] = i < n ? active[i] : dummy; h_rowbeam[i * BEAM + b] = b;
    }
    CK(cudaMemcpyAsync(ds.row_slot, h_rowslot, nb * BEAM * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(ds.row_beam, h_rowbeam, nb * BEAM * 4, cudaMemcpyHostToDevice, st));
    cur_bucket = nb; rows_dirty = false;
  }
  if (cfg.use_graphs) {
    auto it = graphs.find(nb);
    if (it == graphs.end()) {
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      decode_step_body(nb);
      CK(cudaStreamEndCapture(st, &g));
      cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g));
      it = graphs.emplace(nb, ex).first;
    }
    CK(cudaGraphLaunch(it->second, st));
  } else {
    decode_step_body(nb);
  }
  CK(cudaMemcpyAsync(h_status, ds.status, S1 * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  std::vector<int> done;
  for (int sl : active) if (h_status[sl] == 2) done.push_back(sl);
  for (int sl : done) finalize(sl);
  if (!done.empty()) {
    active.erase(std::remove_if(active.begin(), active.end(), [&](int x) { return std::find(done.begin(), done.end(), x) != done.end(); }), active.end());
    rows_dirty = true;
  }
}

// DecodingTask.run tail: finalize (pad with unfinished beams), MaximumLikelihoodRanker (length_penalty None).
void Engine::finalize(int s) {
  int fin_n, pos; int fin_len[BEAM]; float fin_score[BEAM], sumlp[BEAM], steps;
  std::vector<int> fin_tok((size_t)BEAM * MAXP), tok((size_t)BEAM * MAXP);
  CK(cudaMemcpy(&fin_n, ds.fin_n + s, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&pos, ds.pos + s, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(fin_len, ds.fin_len + (size_t)s * BEAM, BEAM * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(fin_score, ds.fin_score + (size_t)s * BEAM, BEAM * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(fin_tok.data(), ds.fin_tok + (size_t)s * BEAM * MAXP, BEAM * MAXP * 4, cudaMemcpyDeviceToHost));
  int isteps; CK(cudaMemcpy(&isteps, ds.steps + s, 4, cudaMemcpyDeviceToHost)); steps = (float)isteps;
  std::vector<std::vector<int>> seqs; std::vector<double> scores;
  for (int k = 0; k < fin_n; k++) { seqs.emplace_back(fin_tok.begin() + (size_t)k * MAXP, fin_tok.begin() + (size_t)k * MAXP + fin_len[k]); scores.push_back((double)fin_score[k]); }
  if (fin_n < BEAM) {
    CK(cudaMemcpy(tok.data(), ds.tok + (size_t)s * BEAM * MAXP, BEAM * MAXP * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sumlp, ds.sumlp + (size_t)s * BEAM, BEAM * 4, cudaMemcpyDeviceToHost));
    std::vector<int> ord(BEAM); std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return sumlp[a] < sumlp[b]; });  // np.argsort (small n: insertion sort)
    std::reverse(ord.begin(), ord.end());
    for (int j : ord) {
      if ((int)seqs.size() >= BEAM) break;
      std::vector<int> q(tok.begin() + (size_t)j * MAXP, tok.begin() + (size_t)j * MAXP + pos + 1); q.push_back(eot);
      seqs.push_back(q); scores.push_back((double)sumlp[j]);
    }
  }
  Request* r = slot_req[s]; slot_req[s] = nullptr;
  const size_t sb = r->init.empty() ? (size_t)sample_begin : r->init.size();
  int best = 0; double best_score = -INFINITY;
  std::vector<std::vector<int>> texts;
  for (size_t k = 0; k < seqs.size(); k++) {
    auto& q = seqs[k]; size_t e = sb; while (e < q.size() && q[e] != eot) e++;
    texts.emplace_back(q.begin() + std::min(sb, q.size()), q.begin() + std::max(e, std::min(sb, q.size())));
    double sc = scores[k] / (double)texts.back().size();
    if (sc > best_score) { best_score = sc; best = (int)k; }
  }
  float nsp = -1.f; int lang = -1;
  if (r->mode & (MODE_NOSPEECH | MODE_DETECT)) {
    CK(cudaMemcpy(&nsp, ds.nsp + s, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&lang, ds.lang + s, 4, cudaMemcpyDeviceToHost));
  }
  double t = now_ms();
  auto fill = [&] {
    r->tokens = texts.empty() ? std::vector<int32_t>{} : std::vector<int32_t>(texts[best].begin(), texts[best].end());
    r->sum_logprob = scores.empty() ? 0.0 : scores[best]; r->no_speech = nsp; r->lang = lang;
    r->st.decode_ms = t - r->t_encoded; r->st.total_ms = t - r->t_submit; r->st.steps = (int)steps;
    r->st.n_tokens = (int)r->tokens.size(); r->st.slot = s;
  };
  if (r->on_done) { fill(); complete(r, 0); return; }
  {
    std::lock_guard<std::mutex> g(r->mu);
    fill();
    r->done = true;
    r->cv.notify_all();  // under the lock: the waiter frees r as soon as it sees done
  }
}

// Copies one request's input into encoder batch row b: PCM -> GPU log-mel (board path), or a ready mel window.
void Engine::stage_input(int b, Request* r) {
  if (!r->mel.empty()) {
    CK(cudaMemcpyAsync(e_mel + (size_t)b * N_FRAMES * N_MELS, r->mel.data(), (size_t)N_FRAMES * N_MELS * 2, cudaMemcpyHostToDevice, est));
    return;
  }
  auto& pcm = r->pcm;
  memcpy(h_pcm + (size_t)b * MAX_SAMPLES, pcm.data(), pcm.size() * 2);
  CK(cudaMemcpyAsync(d_pcm + (size_t)b * MAX_SAMPLES, h_pcm + (size_t)b * MAX_SAMPLES, pcm.size() * 2, cudaMemcpyHostToDevice, est));
  mel(b, (int)pcm.size(), est);
}

void Engine::init_slot(int s, int b, Request* r, cudaStream_t strm) {
  int* hi = h_init + (size_t)b * MAXP;
  int n = 4;
  if (r->init.empty()) { for (int k = 0; k < 4; k++) hi[k] = init_tok[k]; }
  else { n = (int)r->init.size(); for (int k = 0; k < n; k++) hi[k] = r->init[k]; }
  // DecodingTask._main_loop stops after sample_len steps or once len(tokens) > n_ctx: the last forward is at position
  // n_ctx - 1, so at most n_ctx + 1 - n_init sampled tokens (kvp = n_ctx positions of self K/V).
  int last = std::min(sample_len, kvp + 1 - n) - 1;
  if (r->last_step >= 0) last = std::min(last, r->last_step);
  CK(cudaMemcpyAsync(d_init + (size_t)b * MAXP, hi, n * 4, cudaMemcpyHostToDevice, strm));
  const int start = (use_prefill && !r->init.empty() && r->sot_pos > 0) ? r->sot_pos : 0;
  k_init_slot<<<1, 128, 0, strm>>>(ds, s, d_init + (size_t)b * MAXP, n, r->sot_pos, r->mode, r->temp, r->seed, last, start);
  if (start > 0) prefill(s, start, strm);
}

void Engine::prefill(int s, int P, cudaStream_t strm) {
  void* w = ws_enc;  // admission stream workspace
  k_pf_embed<<<P, 256, 0, strm>>>(ds.tok + (size_t)s * BEAM * MAXP, wh("dec.tok_emb"), wh("dec.pos"), p_x);
  const int nb = (P + BEAM - 1) / BEAM;  // positions 5i..5i+4 = the 5 "beams" of pseudo-slot i (all on slot s)
  k_fill_int<<<1, 256, 0, strm>>>(p_rowslot, nb * BEAM, s);
  DecState pst = ds; pst.row_slot = p_rowslot; pst.xpart = p_xpart;
  const half* yprev = nullptr;
  for (int l = 0; l < N_DEC; l++) {
    std::string pf = "dec." + std::to_string(l) + ".";
    k_add_ln<<<P, 256, 0, strm>>>(p_x, yprev, p_h, wf(pf + "ln1.weight"), wf(pf + "ln1.bias"), P);
    gemm.run(p_h, wh(pf + "attn.qkv.weight"), wh(pf + "attn.qkv.bias"), p_qkv, P, 3 * D, D, strm, 0, w);
    k_pf_kv_store<<<P, 256, 0, strm>>>(ds, s, p_qkv, l);
    k_pf_self_attn<<<dim3(P, NH), 64, 0, strm>>>(ds, s, p_qkv, p_att, l);
    gemm.run(p_att, wh(pf + "attn.out.weight"), wh(pf + "attn.out.bias"), p_y, P, D, D, strm, 0, w);
    k_add_ln<<<P, 256, 0, strm>>>(p_x, p_y, p_h, wf(pf + "lnx.weight"), wf(pf + "lnx.bias"), P);
    gemm.run(p_h, wh(pf + "xq.weight"), wh(pf + "xq.bias"), p_q, P, D, D, strm, 0, w);
    k_cross_part<<<dim3(nb, NH, XSPLIT), 128, 0, strm>>>(pst, p_q, l);
    k_cross_combine<<<dim3(nb, NH), BEAM * HD, 0, strm>>>(pst, p_att);
    gemm.run(p_att, wh(pf + "xo.weight"), wh(pf + "xo.bias"), p_y, P, D, D, strm, 0, w);
    k_add_ln<<<P, 256, 0, strm>>>(p_x, p_y, p_h, wf(pf + "ln2.weight"), wf(pf + "ln2.bias"), P);
    gemm.run(p_h, wh(pf + "fc1.weight"), wh(pf + "fc1.bias"), p_f, P, FF, D, strm, 0, w);
    size_t nf = (size_t)P * FF; k_gelu<<<(nf / 8 + 255) / 256, 256, 0, strm>>>(p_f, nf);
    gemm.run(p_f, wh(pf + "fc2.weight"), wh(pf + "fc2.bias"), p_y, P, D, FF, strm, 0, w);
    yprev = p_y;
  }
  // The last layer's output feeds nothing: the decode step starts at the sot position.
}

void Engine::admit(std::vector<Request*>& reqs) {
  int B = (int)reqs.size();
  double t0 = now_ms();
  for (int b = 0; b < B; b++) stage_input(b, reqs[b]);
  encoder(B);
  for (int b = 0; b < B; b++) {
    int s = -1;
    for (int k = 0; k < cfg.max_slots; k++) if (!slot_req[k]) { s = k; break; }
    if (s < 0) throw std::runtime_error("no free slot");
    slot_req[s] = reqs[b]; reqs[b]->slot = s;
    gemm.run(e_h + (size_t)b * T_ENC * D, wh("dec.xkv.weight"), wh("dec.xkv.bias"), d_xkv_tmp, T_ENC, XKV_W, D, est, 0, ws_enc);
    k_xkv_transpose<<<(T_ENC * XKV_W / 8 + 255) / 256, 256, 0, est>>>(d_xkv_tmp, ds.xkv + (size_t)s * T_ENC * XKV_W);
    init_slot(s, b, reqs[b], est);
    active.push_back(s);
  }
  std::sort(active.begin(), active.end());
  rows_dirty = true;
  CK(cudaStreamSynchronize(est));
  double t1 = now_ms();
  for (auto* r : reqs) { r->t_encoded = t1; r->st.encode_ms = t1 - t0; r->st.enc_batch = B; r->st.queue_ms = t0 - r->t_submit; }
}

// Overlap mode: the encoder of new requests runs on a low-priority stream while the decode graph keeps
// stepping live requests on the high-priority stream; new slots join the decode batch once their
// encoder + cross K/V + slot init have completed (event observed by the host).
void Engine::admit_async(std::vector<Request*>& reqs) {
  int B = (int)reqs.size();
  enc_t0 = now_ms();
  for (int b = 0; b < B; b++) stage_input(b, reqs[b]);
  encoder(B);
  pending = reqs; pending_slots.clear();
  for (int b = 0; b < B; b++) {
    int s = -1;
    for (int k = 0; k < cfg.max_slots; k++) if (!slot_req[k]) { s = k; break; }
    if (s < 0) throw std::runtime_error("no free slot");
    slot_req[s] = reqs[b]; reqs[b]->slot = s; pending_slots.push_back(s);
    gemm.run(e_h + (size_t)b * T_ENC * D, wh("dec.xkv.weight"), wh("dec.xkv.bias"), d_xkv_tmp, T_ENC, XKV_W, D, est, 0, ws_enc);
    k_xkv_transpose<<<(T_ENC * XKV_W / 8 + 255) / 256, 256, 0, est>>>(d_xkv_tmp, ds.xkv + (size_t)s * T_ENC * XKV_W);
    init_slot(s, b, reqs[b], est);
  }
  CK(cudaEventRecord(ev_enc, est));
  enc_busy = true;
}

void Engine::poll_encoder(bool wait) {
  if (!enc_busy) return;
  if (wait) CK(cudaEventSynchronize(ev_enc));
  else { cudaError_t q = cudaEventQuery(ev_enc); if (q == cudaErrorNotReady) return; CK(q); }
  CK(cudaStreamWaitEvent(st, ev_enc, 0));
  for (int s : pending_slots) active.push_back(s);
  std::sort(active.begin(), active.end());
  rows_dirty = true; enc_busy = false;
  double t1 = now_ms();
  for (auto* r : pending) { r->t_encoded = t1; r->st.encode_ms = t1 - enc_t0; r->st.enc_batch = (int)pending.size(); r->st.queue_ms = enc_t0 - r->t_submit; }
  pending.clear(); pending_slots.clear();
}

void Engine::run_mel_job(MelJob* j) {
  const long n = j->n;
  const long total = (n + MAX_SAMPLES) / HOP, content = n / HOP;
  const long nf_all = std::min(content + 4, total);
  // Keeps content + 4 frames (the last ones still see audio through the STFT window): transcribe() slices content
  // frames for the seek windows, detect_language reads pad_or_trim(mel) of the padded signal.
  j->content = (int)content; j->logmel.assign((size_t)nf_all * N_MELS, 0.f);
  std::vector<float> tmp;
  const int FC = 2900;
  for (long f0 = 0; f0 < nf_all; f0 += FC) {
    int nfc = (int)std::min<long>(FC, nf_all - f0);
    long base = std::max<long>(0, f0 * HOP - N_FFT / 2);
    long end = std::min<long>(n, (f0 + nfc - 1) * HOP + N_FFT / 2 + 1);
    if (end > base) CK(cudaMemcpyAsync(d_audio, j->pcm + base, (end - base) * 4, cudaMemcpyHostToDevice, est));
    k_frames_off<<<nfc, 128, 0, est>>>(d_audio, n, base, d_win, d_F, nfc, f0);
    sgemm_cm(false, 2 * N_BINS, nfc, N_FFT, d_dft, 2 * N_BINS, d_F, N_FFT, d_Z, 2 * N_BINS, est);
    k_power<<<(nfc * N_BINS + 255) / 256, 256, 0, est>>>(d_Z, d_P, nfc);
    sgemm_cm(true, N_MELS, nfc, N_BINS, wf("mel_filters"), N_BINS, d_P, N_BINS, d_M, N_MELS, est);
    size_t nm = (size_t)nfc * N_MELS;
    k_log10<<<(nm + 255) / 256, 256, 0, est>>>(d_M, nm);
    tmp.resize(nm);
    CK(cudaMemcpyAsync(tmp.data(), d_M, nm * 4, cudaMemcpyDeviceToHost, est));
    CK(cudaStreamSynchronize(est));
    for (size_t i = 0; i < nm; i++) j->gmax = std::max(j->gmax, tmp[i]);
    long keep = std::min<long>(nfc, nf_all - f0);
    if (keep > 0) memcpy(j->logmel.data() + (size_t)f0 * N_MELS, tmp.data(), (size_t)keep * N_MELS * 4);
  }
}

// Requests whose caller set the cancel flag: queued ones leave the queue, live slots stop at this step boundary.
void Engine::cancel_scan() {
  std::vector<Request*> gone;
  {
    std::lock_guard<std::mutex> g(mu);
    for (auto it = queue.begin(); it != queue.end();) {
      if ((*it)->cancel && (*it)->cancel->load(std::memory_order_relaxed)) { gone.push_back(*it); it = queue.erase(it); } else ++it;
    }
  }
  bool any = false;
  for (int sl : active) {
    Request* r = slot_req[sl];
    if (r && r->cancel && r->cancel->load(std::memory_order_relaxed)) {
      CK(cudaMemsetAsync(ds.status + sl, 0, 4, st));
      slot_req[sl] = nullptr; gone.push_back(r); any = true;
    }
  }
  if (any) {
    active.erase(std::remove_if(active.begin(), active.end(), [&](int x) { return slot_req[x] == nullptr; }), active.end());
    rows_dirty = true;
  }
  for (Request* r : gone) complete(r, -6);
}

// Terminal hand-off of a request: async requests run their callback (on this thread) and are deleted; blocking
// callers are woken. Never called with `mu` held (a callback may submit the next window).
void Engine::complete(Request* r, int rc) {
  if (r->on_done) {
    r->rc = rc; r->done = true;
    auto f = std::move(r->on_done);
    try { f(r); } catch (...) { fprintf(stderr, "vcw: completion callback threw\n"); }
    delete r;
    return;
  }
  std::lock_guard<std::mutex> g(r->mu); r->rc = rc; r->done = true; r->cv.notify_all();
}

void Engine::loop() {
  try {
    CK(cudaSetDevice(cfg.device));
    while (true) {
      std::vector<Request*> batch;
      MelJob* mj = nullptr;
      {
        std::unique_lock<std::mutex> g(mu);
        if (active.empty() && !enc_busy) cv.wait(g, [&] { return stop || !queue.empty() || !mel_jobs.empty(); });
        if (stop && queue.empty() && active.empty() && !enc_busy && mel_jobs.empty()) break;
        if (!mel_jobs.empty()) { mj = mel_jobs.front(); mel_jobs.pop_front(); }
      }
      if (mj) {
        int rc = 0;
        try { run_mel_job(mj); } catch (const std::exception& ex) { fprintf(stderr, "vcw mel job: %s\n", ex.what()); rc = -5; }
        std::lock_guard<std::mutex> g2(mj->mu); mj->rc = rc; mj->done = true; mj->cv.notify_all();
      }
      cancel_scan();
      {
        std::unique_lock<std::mutex> g(mu);
        int free_slots = 0; for (auto* r : slot_req) if (!r) free_slots++;
        if (!enc_busy)
          while (!queue.empty() && (int)batch.size() < std::min(cfg.max_enc_batch, free_slots)) { batch.push_back(queue.front()); queue.pop_front(); }
      }
      if (overlap) {
        if (!batch.empty()) admit_async(batch);
        poll_encoder(false);
        if (!active.empty()) run_decode_step();
        else poll_encoder(true);
      } else {
        if (!batch.empty()) admit(batch);
        if (!active.empty()) run_decode_step();
      }
    }
  } catch (const std::exception& ex) {
    std::vector<Request*> dead;
    {
      std::lock_guard<std::mutex> g(mu);
      fatal = ex.what();
      fprintf(stderr, "vcw fatal: %s\n", ex.what());
      for (auto* r : queue) dead.push_back(r);
      queue.clear();
      for (auto*& r : slot_req) if (r) { dead.push_back(r); r = nullptr; }
      for (auto* r : pending) if (std::find(dead.begin(), dead.end(), r) == dead.end()) dead.push_back(r);
      pending.clear();
      for (auto* j : mel_jobs) { std::lock_guard<std::mutex> g2(j->mu); j->rc = -5; j->done = true; j->cv.notify_all(); }
      mel_jobs.clear();
      stop = true;
    }
    for (auto* r : dead) complete(r, -5);
  }
}

}  // namespace

struct vcw_engine { Engine e; };

extern "C" vcw_engine* vcw_create(const char* model_dir, const vcw_config* cfg, char* err, int err_cap) {
  auto* h = new vcw_engine();
  try {
    Engine& e = h->e;
    e.cfg = *cfg;
    if (e.cfg.max_slots < 1 || e.cfg.max_slots > 64 || e.cfg.max_enc_batch < 1 || e.cfg.max_enc_batch > 8) throw std::runtime_error("bad config");
    CK(cudaSetDevice(e.cfg.device));
    // The driver reserves stack for every resident thread (1 KiB x 196,608 threads = 192 MiB on an RTX 4090) and grows the
    // reservation on launch to the largest static frame a kernel needs, so a zero minimum only drops the unused default.
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 0));
    size_t free0 = 0, total0 = 0; CK(cudaMemGetInfo(&free0, &total0));
    const char* ov = getenv("VCW_OVERLAP");
    e.overlap = ov && ov[0] == '1';
    int prio_lo, prio_hi; CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&e.st, cudaStreamNonBlocking, e.overlap ? prio_hi : 0));
    if (e.overlap) CK(cudaStreamCreateWithPriority(&e.est, cudaStreamNonBlocking, prio_lo)); else e.est = e.st;
    CK(cudaEventCreateWithFlags(&e.ev_enc, cudaEventDisableTiming));
    CB(cublasLtCreate(&e.gemm.lt)); e.gemm.ws_bytes = 32u << 20; CK(cudaMalloc(&e.gemm.ws, e.gemm.ws_bytes));
    // Without VCW_OVERLAP the encoder and decoder share one stream, so their GEMMs never run at once: one workspace.
    if (e.overlap) CK(cudaMalloc(&e.ws_enc, e.gemm.ws_bytes)); else e.ws_enc = e.gemm.ws;
    e.load(model_dir);
    if (const char* pf = getenv("VCW_PREFILL")) e.use_prefill = pf[0] != '0';
    if (const char* fg = getenv("VCW_FUSED_GELU")) e.fused_gelu = fg[0] == '1';
    if (const char* t1 = getenv("VCW_T1A")) e.t1a = t1[0] == '1';
    if (const char* dg = getenv("VCW_DEC_GEMM")) e.gemm.dec_cutlass = dg[0] == '1';
    if (const char* tw = getenv("VCW_TOPK1024")) e.topk_wide = tw[0] == '1';
    if (const char* gc = getenv("VCW_GELU_CFG")) e.gelu_cfg = atoi(gc);
    if (const char* fp = getenv("VCW_CROSS_PROBABILITY_F16")) e.ds.cross_probability_f16 = fp[0] == '1';
    if (const char* mc = getenv("VCW_MAX_CTX")) e.kvp = std::max(8, std::min(N_TEXT_CTX, atoi(mc)));
    else e.kvp = N_TEXT_CTX;
    e.alloc();
    const char* tune_env = getenv("VCW_GEMM_TUNE");
    e.gemm.tune = !(tune_env && tune_env[0] == '0');
    { int dev = e.cfg.device; cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
      std::string cache_dir(model_dir);  // the pack directory, or the directory of a .gguf pack file
      struct stat cst {};
      if (stat(model_dir, &cst) == 0 && S_ISREG(cst.st_mode)) {
        const size_t slash = cache_dir.find_last_of('/');
        cache_dir = slash == std::string::npos ? "." : cache_dir.substr(0, slash);
      }
      e.gemm.cache_path = cache_dir + "/gemm-algos-sm" + std::to_string(pr.major * 10 + pr.minor) + "-lt" + std::to_string(cublasLtGetVersion()) + ".bin"; }
    if (const char* cp = getenv("VCW_GEMM_CACHE")) e.gemm.cache_path = cp;
    e.gemm.load_cache();
    const char* inv = getenv("VCW_INVARIANT");
    e.gemm.invariant = !(inv && inv[0] == '0');
    if (e.gemm.invariant) {
      std::vector<int> mE, mC, mD;
      for (int B = 1; B <= e.cfg.max_enc_batch; B++) { mE.push_back(B * T_ENC); mC.push_back(B * N_FRAMES); }
      for (int b : kBuckets) if (b <= e.cfg.max_slots) mD.push_back(b * BEAM);
      cudaStream_t s = e.est; void* w = e.ws_enc;
      auto W = [&](const char* n) { return e.wh(n); };
      tune_family(e.gemm, e.t1a ? -4 : -1, e.e_col, W("enc.conv1.weight"), W("enc.conv1.bias"), e.e_y1, D, N_MELS * 3, D, mC, s, w);
      tune_family(e.gemm, e.t1a ? -4 : -1, e.e_col, W("enc.conv2.weight"), W("enc.conv2.bias"), e.e_x, D, D * 3, D, mE, s, w);
      tune_family(e.gemm, e.t1a ? -4 : -1, e.e_h, W("enc.0.attn.qkv.weight"), W("enc.0.attn.qkv.bias"), e.e_qkv, 3 * D, D, 3 * D, mE, s, w);
      tune_family(e.gemm, e.t1a ? -4 : -1, e.e_att, W("enc.0.attn.out.weight"), W("enc.0.attn.out.bias"), e.e_y, D, D, D, mE, s, w);
      tune_family(e.gemm, e.t1a ? -4 : -1, e.e_h, W("enc.0.fc1.weight"), W("enc.0.fc1.bias"), e.e_f, FF, D, FF, mE, s, w);
      tune_family(e.gemm, e.t1a ? -4 : -1, e.e_f, W("enc.0.fc2.weight"), W("enc.0.fc2.bias"), e.e_y, D, FF, D, mE, s, w);
      tune_family(e.gemm, -1, e.e_h, W("dec.xkv.weight"), W("dec.xkv.bias"), e.d_xkv_tmp, XKV_W, D, XKV_W, {T_ENC}, s, w);
      tune_family(e.gemm, -2, e.d_h, W("dec.0.attn.qkv.weight"), W("dec.0.attn.qkv.bias"), e.d_qkv, 3 * D, D, 3 * D, mD, s, w);
      tune_family(e.gemm, -2, e.d_att, W("dec.0.attn.out.weight"), W("dec.0.attn.out.bias"), e.d_y, D, D, D, mD, s, w);
      tune_family(e.gemm, -2, e.d_h, W("dec.0.fc1.weight"), W("dec.0.fc1.bias"), e.d_f, FF, D, FF, mD, s, w);
      tune_family(e.gemm, -2, e.d_f, W("dec.0.fc2.weight"), W("dec.0.fc2.bias"), e.d_y, D, FF, D, mD, s, w);
      tune_family(e.gemm, -2, e.d_h, W("dec.tok_emb"), nullptr, e.d_logits, VOCAB, D, VPAD, mD, s, w);
      CK(cudaDeviceSynchronize());
    }
    // Eager warm-up of every encoder batch and decode bucket: selects/pins GEMM algorithms before capture.
    for (int B = 1; B <= e.cfg.max_enc_batch; B++) { e.encoder(B); for (int b = 0; b < B; b++) e.gemm.run(e.e_h, e.wh("dec.xkv.weight"), e.wh("dec.xkv.bias"), e.d_xkv_tmp, T_ENC, XKV_W, D, e.est, 0, e.ws_enc); }
    for (int b : kBuckets) if (b <= e.cfg.max_slots) {
      for (int k = 0; k < b * BEAM; k++) { e.h_rowslot[k] = e.S1 - 1; e.h_rowbeam[k] = k % BEAM; }
      CK(cudaMemcpy(e.ds.row_slot, e.h_rowslot, b * BEAM * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(e.ds.row_beam, e.h_rowbeam, b * BEAM * 4, cudaMemcpyHostToDevice));
      e.decode_step_body(b);
    }
    CK(cudaDeviceSynchronize());
    e.gemm.save_cache();
    std::vector<int> zero(e.S1, 0);
    CK(cudaMemcpy(e.ds.pos, zero.data(), e.S1 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(e.ds.status, zero.data(), e.S1 * 4, cudaMemcpyHostToDevice));
    if (e.cfg.use_graphs) {  // pre-capture every bucket so no capture happens under load
      for (int b : kBuckets) if (b <= e.cfg.max_slots) {
        e.active.clear(); e.rows_dirty = true;
        cudaGraph_t g; CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        e.decode_step_body(b);
        CK(cudaStreamEndCapture(e.st, &g));
        cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g)); e.graphs[b] = ex;
      }
    }
    { size_t free1 = 0, total1 = 0; CK(cudaMemGetInfo(&free1, &total1)); e.dev_bytes = (long long)free0 - (long long)free1; }
#if defined(__GLIBC__)
    // Loading frees large staging buffers that glibc keeps in the heap; hand them back so steady-state RSS is what serving uses.
    if (!(getenv("VCW_MALLOC_TRIM") && getenv("VCW_MALLOC_TRIM")[0] == '0')) malloc_trim(0);
#endif
    e.worker = std::thread([&e] { e.loop(); });
    return h;
  } catch (const std::exception& ex) {
    if (err && err_cap > 0) snprintf(err, err_cap, "%s", ex.what());
    delete h;
    return nullptr;
  }
}

extern "C" int vcw_transcribe(vcw_engine* h, const int16_t* pcm, int n, int32_t* out, int cap, vcw_stats* st) {
  if (!h || !pcm || n <= 0) return -1;
  if (n > MAX_SAMPLES) return -2;
  Engine& e = h->e;
  auto r = std::make_unique<Request>();
  r->pcm.assign(pcm, pcm + n); r->t_submit = now_ms();
  {
    std::lock_guard<std::mutex> g(e.mu);
    if (e.stop) return -5;
    e.queue.push_back(r.get());
  }
  e.cv.notify_one();
  std::unique_lock<std::mutex> g(r->mu);
  r->cv.wait(g, [&] { return r->done; });
  if (r->rc) return r->rc;
  if (st) *st = r->st;
  int k = std::min((int)r->tokens.size(), cap);
  for (int i = 0; i < k; i++) out[i] = r->tokens[i];
  return (int)r->tokens.size() > cap ? -3 : k;
}

extern "C" int vcw_debug_mel(vcw_engine* h, const int16_t* pcm, int n, uint16_t* out) {
  Engine& e = h->e;
  try {
    memcpy(e.h_pcm, pcm, n * 2);
    CK(cudaMemcpyAsync(e.d_pcm, e.h_pcm, n * 2, cudaMemcpyHostToDevice, e.est));
    e.mel(0, n, e.est);
    CK(cudaMemcpyAsync(out, e.e_mel, (size_t)N_FRAMES * N_MELS * 2, cudaMemcpyDeviceToHost, e.est));
    CK(cudaStreamSynchronize(e.est));
    return 0;
  } catch (const std::exception& ex) { fprintf(stderr, "%s\n", ex.what()); return -1; }
}

extern "C" int vcw_debug_encoder(vcw_engine* h, const int16_t* pcm, int n, uint16_t* out) {
  Engine& e = h->e;
  try {
    memcpy(e.h_pcm, pcm, n * 2);
    CK(cudaMemcpyAsync(e.d_pcm, e.h_pcm, n * 2, cudaMemcpyHostToDevice, e.est));
    e.mel(0, n, e.est);
    e.encoder(1);
    CK(cudaMemcpyAsync(out, e.e_h, (size_t)T_ENC * D * 2, cudaMemcpyDeviceToHost, e.est));
    CK(cudaStreamSynchronize(e.est));
    return 0;
  } catch (const std::exception& ex) { fprintf(stderr, "%s\n", ex.what()); return -1; }
}

// S0 micro-benchmarks (call only while the engine is idle).
//  what=0: encoder forward at batch B=arg; out[0] = mean ms; out[1..8] = per-class ms of the last run
//          (0 conv stem, 1 layernorm(+residual), 2 qkv gemm, 3 FA2, 4 out-proj gemm, 5 fc1 gemm, 6 gelu, 7 fc2 gemm)
//  what=1: one decode step (graph) for bucket nb=arg with nb live slots at position 20; out[0] = mean ms
extern "C" int vcw_bench(vcw_engine* h, int what, int arg, int iters, float* out) {
  Engine& e = h->e;
  try {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    if (what == 0) {
      int B = arg; if (B < 1 || B > e.cfg.max_enc_batch) return -1;
      e.encoder(B); CK(cudaStreamSynchronize(e.est));
      CK(cudaEventRecord(a, e.est));
      for (int i = 0; i < iters; i++) e.encoder(B);
      CK(cudaEventRecord(b, e.est)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b)); out[0] = ms / iters;
      std::vector<std::pair<int, cudaEvent_t>> pv; e.prof = &pv; e.encoder(B); e.prof = nullptr;
      CK(cudaStreamSynchronize(e.est));
      for (int k = 1; k <= 8; k++) out[k] = 0.f;
      for (size_t k = 1; k < pv.size(); k++) { float t; cudaEventElapsedTime(&t, pv[k - 1].second, pv[k].second); out[1 + pv[k].first] += t; }
      for (auto& x : pv) cudaEventDestroy(x.second);
    } else if (what == 1) {
      int nb = arg; if (nb < 1 || nb > e.cfg.max_slots) return -1;
      std::vector<int> pos(e.S1, 0), status(e.S1, 0);
      for (int k = 0; k < nb; k++) {
        Request dummy; e.init_slot(k, 0, &dummy, e.st);
        pos[k] = 20; status[k] = 1;
      }
      e.active.clear(); for (int k = 0; k < nb; k++) e.active.push_back(k);
      e.rows_dirty = true;
      for (int k = 0; k < nb; k++) for (int bb = 0; bb < BEAM; bb++) { e.h_rowslot[k * BEAM + bb] = k; e.h_rowbeam[k * BEAM + bb] = bb; }
      CK(cudaMemcpyAsync(e.ds.row_slot, e.h_rowslot, nb * BEAM * 4, cudaMemcpyHostToDevice, e.st));
      CK(cudaMemcpyAsync(e.ds.row_beam, e.h_rowbeam, nb * BEAM * 4, cudaMemcpyHostToDevice, e.st));
      auto it = e.graphs.find(nb);
      float total = 0.f;
      for (int i = 0; i < iters + 1; i++) {
        CK(cudaMemcpyAsync(e.ds.pos, pos.data(), e.S1 * 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.ds.status, status.data(), e.S1 * 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaEventRecord(a, e.st));
        if (it != e.graphs.end()) CK(cudaGraphLaunch(it->second, e.st)); else e.decode_step_body(nb);
        CK(cudaEventRecord(b, e.st)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (i) total += ms;
      }
      out[0] = total / iters;
      if (iters > 0) {  // per-class breakdown of one eager (non-graph) step:
        // 0 embed+gelu, 1 layernorm, 2 qkv gemm, 3 self-attn, 4 out/xq/xo gemms, 5 cross-attn, 6 mlp gemms, 7 logits gemm, 8 topk+beam
        CK(cudaMemcpyAsync(e.ds.pos, pos.data(), e.S1 * 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.ds.status, status.data(), e.S1 * 4, cudaMemcpyHostToDevice, e.st));
        std::vector<std::pair<int, cudaEvent_t>> pv; e.prof = &pv; e.decode_step_body(nb); e.prof = nullptr;
        CK(cudaStreamSynchronize(e.st));
        for (int k = 1; k <= 9; k++) out[k] = 0.f;
        for (size_t k = 1; k < pv.size(); k++) { float t; cudaEventElapsedTime(&t, pv[k - 1].second, pv[k].second); out[1 + pv[k].first] += t; }
        for (auto& x : pv) cudaEventDestroy(x.second);
      }
      e.active.clear(); e.rows_dirty = true; e.cur_bucket = 0;
      std::vector<int> zero(e.S1, 0);
      CK(cudaMemcpy(e.ds.status, zero.data(), e.S1 * 4, cudaMemcpyHostToDevice));
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    return 0;
  } catch (const std::exception& ex) { fprintf(stderr, "%s\n", ex.what()); return -1; }
}

extern "C" void vcw_destroy(vcw_engine* h) {
  if (!h) return;
  { std::lock_guard<std::mutex> g(h->e.mu); h->e.stop = true; }
  h->e.cv.notify_all();
  if (h->e.worker.joinable()) h->e.worker.join();
  delete h;  // process exit releases device memory
}

// ------------------------------------------------------------------------------------------------
// Internal C++ API for the long-form/production decoding layer (transcribe.cc) and the server backend.
namespace {
// Builds an engine request from a window description; nullptr + rc on bad input.
std::unique_ptr<Request> make_request(Engine& e, const VcwWindowIn& in, int* rc) {
  auto r = std::make_unique<Request>();
  *rc = 0;
  if (in.mel) r->mel.assign(in.mel, in.mel + (size_t)N_FRAMES * N_MELS);
  else if (in.pcm && in.n_pcm > 0 && in.n_pcm <= MAX_SAMPLES) r->pcm.assign(in.pcm, in.pcm + in.n_pcm);
  else { *rc = -2; return nullptr; }
  r->init = in.init; r->sot_pos = in.sot_pos; r->mode = in.mode; r->temp = in.temp; r->seed = in.seed;
  r->last_step = in.max_sampled > 0 ? in.max_sampled - 1 : -1;
  r->cancel = in.cancel;
  if (!r->init.empty() && ((int)r->init.size() + 1 > e.kvp || (int)r->init.size() > MAXP - 2)) { *rc = -4; return nullptr; }
  if ((r->mode & MODE_SAMPLE) && !(r->temp > 0.f)) { *rc = -1; return nullptr; }
  if ((r->mode & MODE_SAMPLE) && (r->mode & MODE_GREEDY)) { *rc = -1; return nullptr; }
  for (int t : r->init) if (t < 0 || t >= VOCAB) { *rc = -1; return nullptr; }
  r->t_submit = now_ms();
  return r;
}
void copy_out(const Request& r, VcwWindowOut& out) {
  out.tokens.assign(r.tokens.begin(), r.tokens.end());
  out.sum_logprob = r.sum_logprob; out.no_speech = r.no_speech; out.lang = r.lang; out.st = r.st;
}
}  // namespace

int vcw_decode_window(vcw_engine* h, const VcwWindowIn& in, VcwWindowOut& out) {
  if (!h) return -1;
  Engine& e = h->e;
  int rc = 0;
  auto r = make_request(e, in, &rc);
  if (!r) return rc;
  {
    std::lock_guard<std::mutex> g(e.mu);
    if (e.stop) return -5;
    e.queue.push_back(r.get());
  }
  e.cv.notify_one();
  std::unique_lock<std::mutex> g(r->mu);
  r->cv.wait(g, [&] { return r->done; });
  if (r->rc) return r->rc;
  copy_out(*r, out);
  return 0;
}

int vcw_decode_window_async(vcw_engine* h, const VcwWindowIn& in, VcwDone done) {
  if (!h || !done) return -1;
  Engine& e = h->e;
  int rc = 0;
  auto r = make_request(e, in, &rc);
  if (!r) return rc;
  r->on_done = [done = std::move(done)](Request* q) {
    VcwWindowOut out;
    if (!q->rc) copy_out(*q, out);
    done(q->rc, std::move(out));
  };
  {
    std::lock_guard<std::mutex> g(e.mu);
    if (e.stop) return -5;
    e.queue.push_back(r.release());  // owned by the engine until complete()
  }
  e.cv.notify_one();
  return 0;
}

int vcw_full_logmel(vcw_engine* h, const float* pcm, long n, std::vector<float>& logmel, int& content, float& gmax) {
  if (!h || !pcm || n <= 0) return -1;
  Engine& e = h->e;
  MelJob j; j.pcm = pcm; j.n = n;
  {
    std::lock_guard<std::mutex> g(e.mu);
    if (e.stop) return -5;
    e.mel_jobs.push_back(&j);
  }
  e.cv.notify_one();
  std::unique_lock<std::mutex> g(j.mu);
  j.cv.wait(g, [&] { return j.done; });
  if (j.rc) return j.rc;
  logmel.swap(j.logmel); content = j.content; gmax = j.gmax;
  return 0;
}

int vcw_token_info(vcw_engine* h, VcwTokens* t) {
  if (!h || !t) return -1;
  Engine& e = h->e;
  t->eot = e.eot; t->sot = e.init_tok[0]; t->ts_begin = e.ts_begin; t->no_timestamps = e.ts_begin - 1;
  t->no_speech = e.tki.no_speech; t->sot_prev = e.ts_begin - 3; t->transcribe = e.ts_begin - 5; t->translate = e.ts_begin - 6;
  t->lang0 = e.tki.lang0; t->nlang = e.tki.nlang; t->en = e.init_tok[1]; t->sample_len = e.sample_len; t->n_text_ctx = N_TEXT_CTX;
  t->kv_positions = e.kvp;
  return 0;
}

long long vcw_device_bytes(vcw_engine* h) { return h ? h->e.dev_bytes : 0; }
