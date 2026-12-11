// vck conv family: FFMA implicit-GEMM conv1d / polyphase ConvTranspose1d with fused
// prologue (AdaIN affine, Snake, LeakyReLU) and epilogue (bias, residual, scale).
//
// GEMM view: M = cout, N = output samples, Kdim = cin * K. No im2col: a block stages one window of
// x per input channel into shared memory, and every tap reads a shifted view of it.
//
// Two tap modes:
//  * PHASE (default): dilation-phase decomposition. Outputs t = r + d*m of phase r only read inputs
//    r - pad + d*(m + k), i.e. an undilated conv over the phase's subsequence. Each thread owns 8 (co)
//    x 8 (consecutive m of one phase) outputs; its 8 + K - 1 window values are loaded once per input
//    channel and slide across the K taps: 64 FFMA per 2 float4 weight loads. ConvTranspose1d(stride s)
//    is s phases of a ceil(K/s)-tap conv (polyphase: no zero insertion, no col2im).
//  * CONTIG (large dilation and/or few channels): a block covers BN contiguous outputs; the window is
//    contiguous in memory (coalesced), thread outputs are interleaved (t = m0 + tx + TX*j), and each tap
//    reads 8 window values at offset k*d. Used where the phase gather (stride d in DRAM) wastes sectors.
//
// Pipeline (v2): chunk i+1's weights (16-byte cp.async) and input window (4-byte cp.async with
// zero-fill outside [0, lin)) are in flight while chunk i is computed; the prologue runs as an in-place
// pass over a landed window. Measured on the RTX 3060: a compute-only build of v1 ran at
// 8.8-9.9 TF/s vs 5.5-7.7 TF/s for v1, i.e. 25-37% of v1's time was unhidden staging.
//
// Numerics: fp32 FFMA, accumulator starts at 0, terms summed in (ci ascending, k ascending) order,
// then + bias, + residual, * scale. The order does not depend on B, the tile config, the tap mode or
// the grid, so output bytes are batch-invariant (and identical across tiles and modes).
#include "vck_conv1d_kern.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <array>
#include <map>
#include <mutex>

namespace {
using namespace vck_detail;

// ---- small cout (<= 4): e.g. Sano/Kokoro conv_post into 1 or few channels --------------------------
// A GEMM tile wastes >= 83% of its rows here and the op is memory-bound (it reads cin*T floats to make
// cout*T), so one thread per output sample, weights in shared memory, x read coalesced along t.
// Same arithmetic order as the GEMM kernels (acc = fma over ci asc, k asc; then +bias, +res, *scale),
// so the bytes are identical to what conv_v2_k would produce.
constexpr int kSmallCout = 4;
__global__ void __launch_bounds__(256) conv_small_cout_k(const ConvKP p) {
  extern __shared__ float wsm[];  // [ci][k][kSmallCout]
  const int K = p.tpp;            // tap count passed through tpp for this kernel
  const int b = blockIdx.y;
  for (int e = threadIdx.x; e < p.cin * K * kSmallCout; e += blockDim.x) {
    const int co = e % kSmallCout, ck = e / kSmallCout;
    wsm[e] = co < p.cout ? p.wp[(size_t)ck * p.cout_pad + co] : 0.f;
  }
  __syncthreads();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= p.lout) return;
  const float* xb = p.x + (size_t)b * p.xbs;
  float acc[kSmallCout] = {0.f, 0.f, 0.f, 0.f};
  for (int ci = 0; ci < p.cin; ++ci) {
    const float* xr = xb + (size_t)ci * p.lin;
    for (int k = 0; k < K; ++k) {
      const int src = t - p.pad + k * p.sd;
      const float xv = (src >= 0 && src < p.lin) ? pre_act(p, __ldg(xr + src), b, ci) : 0.f;
      const float* wr = &wsm[(ci * K + k) * kSmallCout];
#pragma unroll
      for (int co = 0; co < kSmallCout; ++co) acc[co] = fmaf(wr[co], xv, acc[co]);
    }
  }
  float* yb = p.y + (size_t)b * p.ybs;
  const float* rb = p.res ? p.res + (size_t)b * p.rbs : nullptr;
#pragma unroll
  for (int co = 0; co < kSmallCout; ++co) {
    if (co >= p.cout) break;
    float v = acc[co] + (p.bias ? __ldg(p.bias + co) : 0.f);
    if (rb) v = v + rb[(size_t)co * p.ycs + (size_t)t * p.yts];
    if (p.scale != 1.f) v = v * p.scale;
    yb[(size_t)co * p.ycs + (size_t)t * p.yts] = v;
  }
}

// Small cout, undilated, K in {3,5,7}.
// Why the old one was slow: one output per thread means K*cin scalar loads and K*cin*4 FMAs (3 of 4 wasted for
// cout=1) per output plus loop overhead: about 15 instructions per useful FMA, so it was issue-bound (~144 us for
// 2.6 M outputs) although the op only has to stream 10.6 MB (~30 us at DRAM speed).
// Now: each thread owns 8 consecutive outputs and keeps a sliding window of 8+K-1 inputs per channel in registers
// (K*8*COUT FMAs per 8+K-1 loads), COUT is a template constant (no wasted FMAs) and the tap loop is unrolled.
// Arithmetic order per output is unchanged (acc = fma over ci asc, k asc from 0; then +bias, +res, *scale), so the
// bytes equal conv_small_cout_k's and the GEMM kernels'.
template <int COUT, int K>
__global__ void __launch_bounds__(128) conv_small_cout_win_k(const ConvKP p) {
  extern __shared__ float wsm[];  // [ci][k][COUT]
  const int b = blockIdx.y;
  for (int e = threadIdx.x; e < p.cin * K * COUT; e += blockDim.x) {
    const int co = e % COUT, ck = e / COUT;
    wsm[e] = p.wp[(size_t)ck * p.cout_pad + co];
  }
  __syncthreads();
  const int t0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (t0 >= p.lout) return;
  const float* xb = p.x + (size_t)b * p.xbs;
  float acc[COUT][8];
#pragma unroll
  for (int co = 0; co < COUT; ++co)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[co][j] = 0.f;
  const int s0 = t0 - p.pad;
  const bool interior = s0 >= 0 && s0 + 8 + K - 1 <= p.lin;
  for (int ci = 0; ci < p.cin; ++ci) {
    const float* xr = xb + (size_t)ci * p.lin;
    float win[8 + K - 1];
    if (interior) {
#pragma unroll
      for (int i = 0; i < 8 + K - 1; ++i) win[i] = pre_act(p, __ldg(xr + s0 + i), b, ci);
    } else {
#pragma unroll
      for (int i = 0; i < 8 + K - 1; ++i) {
        const int s = s0 + i;
        win[i] = (s >= 0 && s < p.lin) ? pre_act(p, __ldg(xr + s), b, ci) : 0.f;
      }
    }
    const float* wr = &wsm[ci * K * COUT];
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int co = 0; co < COUT; ++co) {
        const float wv = wr[k * COUT + co];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[co][j] = fmaf(wv, win[j + k], acc[co][j]);
      }
  }
  float* yb = p.y + (size_t)b * p.ybs;
  const float* rb = p.res ? p.res + (size_t)b * p.rbs : nullptr;
#pragma unroll
  for (int co = 0; co < COUT; ++co) {
    const float bv = p.bias ? __ldg(p.bias + co) : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int t = t0 + j;
      if (t >= p.lout) break;
      float v = acc[co][j] + bv;
      if (rb) v = v + rb[(size_t)co * p.ycs + (size_t)t * p.yts];
      if (p.scale != 1.f) v = v * p.scale;
      yb[(size_t)co * p.ycs + (size_t)t * p.yts] = v;
    }
  }
}

template <int COUT>
bool launch_small_win(const ConvKP& p, int K, cudaStream_t s) {
  const size_t sm = sizeof(float) * (size_t)p.cin * K * COUT;
  if (sm > 48 * 1024) return false;
  const dim3 grid((p.lout + 8 * 128 - 1) / (8 * 128), p.B);
  switch (K) {
    case 3: conv_small_cout_win_k<COUT, 3><<<grid, 128, sm, s>>>(p); return true;
    case 5: conv_small_cout_win_k<COUT, 5><<<grid, 128, sm, s>>>(p); return true;
    case 7: conv_small_cout_win_k<COUT, 7><<<grid, 128, sm, s>>>(p); return true;
    default: return false;
  }
}

int g_small_win = 1;  // bench A/B: 0 = the one-output-per-thread kernel
int g_tile_limit = 0;  // bench A/B: highest tile id the tuner / auto pick may use (0 = all)

// ---- split-K second pass: y = ((P0 + P1) + ... + P_{S-1}) + bias, + res, * scale (fixed order) ----------------
__global__ void __launch_bounds__(256) conv_ksplit_reduce_k(const ConvKP p) {
  const size_t n = (size_t)p.B * p.cout * p.lout;
  const size_t plane = n;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(e % p.lout);
    const size_t r = e / p.lout;
    const int co = (int)(r % p.cout), b = (int)(r / p.cout);
    float acc = p.ws[e];
    for (int s = 1; s < p.ks; ++s) acc = acc + p.ws[(size_t)s * plane + e];
    float v = acc + (p.bias ? __ldg(p.bias + co) : 0.f);
    const size_t o = (size_t)co * p.ycs + (size_t)t * p.yts;
    if (p.res) v = v + p.res[(size_t)b * p.rbs + o];
    if (p.scale != 1.f) v = v * p.scale;
    p.y[(size_t)b * p.ybs + o] = v;
  }
}

// ---- dispatch --------------------------------------------------------------------------------------
int g_force_tile = 0;
int g_force_ct = -1;  // -1 auto, 0 PHASE, 1 CONTIG
int g_kver = 2;       // 1: v1 single-buffered, 2: v2 pipelined
int g_phase_fast = 1;

int sm_count() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    if (n <= 0) n = 28;
  }
  return n;
}

// Untuned tile choice: estimated efficiency = tile base efficiency x wave fill x cout fill x column fill.
const TileDesc& choose_tile(const ConvKP& p, int maxM, int ct, float* eff_out) {
  if (g_force_tile >= 1 && g_force_tile <= kNumTiles) {
    *eff_out = 1.f;
    return kTiles[g_force_tile - 1];
  }
  const int sms = sm_count();
  float best = -1.f;
  int bi = 0;
  for (int i = 0; i < kNumTiles; ++i) {
    const TileDesc& t = kTiles[i];
    if (g_kver == 1 && t.id > 4) continue;
    if (g_tile_limit && t.id > g_tile_limit) continue;
    if (p.ks > 1 && t.id > 3) continue;  // split-K variants exist for tiles 1-3
    if (t.TN == 16 && ct != 0) continue;  // 16-column tiles exist in PHASE tap mode only (launch_k returns -3)
    const int cot = (p.cout + t.BM - 1) / t.BM;
    const int tpp = (maxM + t.BN - 1) / t.BN;
    const long blocks = (long)cot * tpp * p.nphase * p.B;
    // resident blocks: <= 128 registers per thread for 8-column tiles, <= 255 for the 16-column ones
    const int per_wave = sms * (t.TN == 16 ? std::max(1, 256 / t.NT) : std::min(16, 512 / t.NT));
    const long waves = (blocks + per_wave - 1) / per_wave;
    const float fill = (float)blocks / (float)(waves * per_wave);
    const float co_eff = (float)p.cout / (float)(cot * t.BM);
    const float t_eff = (float)maxM / (float)(tpp * t.BN);
    const float eff = t.base_eff * fill * co_eff * t_eff;
    if (eff > best + 1e-6f) { best = eff; bi = i; }
  }
  *eff_out = best;
  return kTiles[bi];
}

// ---- per-shape autotune cache (cudnnFind-style) --------------------------------------------------
// Every (tile, mode) candidate computes the identical bytes (fixed reduction order), so tuning can only
// change speed, never output. Key: the full call geometry; value: tile id * 8 + mode.
using TuneKey = std::array<int, 11>;
std::map<TuneKey, int> g_tuned;
std::mutex g_tuned_mu;
TuneKey tune_key(const vck_conv1d_args* a) {
  return {a->B, a->cin, a->cout, a->lin, a->lout, a->K, a->dil, a->pad, a->transposed, a->pre != 0, a->ksplit};
}
thread_local int g_choice_override = -1;  // set while tuning (this thread only): tile*8 + mode

}  // namespace

namespace {
int launch_kr(int kr, ConvKP& p, const TileDesc& t, int ct, cudaStream_t s) {
  switch (kr) {
    case 1: return launch_tile_k1(p, t, ct, g_kver, s);
    case 2: return launch_tile_k2(p, t, ct, g_kver, s);
    case 3: return launch_tile_k3(p, t, ct, g_kver, s);
    case 5: return launch_tile_k5(p, t, ct, g_kver, s);
    case 7: return launch_tile_k7(p, t, ct, g_kver, s);
    case 11: return launch_tile_k11(p, t, ct, g_kver, s);
    default: return -2;  // unsupported tap count: caller falls back (pinned cuDNN)
  }
}
}  // namespace

extern "C" {

size_t vck_conv1d_packed_floats(int cin, int cout, int K) { return (size_t)cin * K * round_up(cout, kCoutPadTo); }
size_t vck_convt1d_packed_floats(int cin, int cout, int K, int stride) {
  (void)stride;  // phases carry ceil or floor(K/s) taps; the total over phases is exactly K
  return (size_t)cin * K * round_up(cout, kCoutPadTo);
}

void vck_conv1d_pack(const float* w, int cin, int cout, int K, float* packed) {
  const int cp = round_up(cout, kCoutPadTo);
  std::memset(packed, 0, sizeof(float) * (size_t)cin * K * cp);
  for (int co = 0; co < cout; ++co)
    for (int ci = 0; ci < cin; ++ci)
      for (int k = 0; k < K; ++k) packed[((size_t)ci * K + k) * cp + co] = w[((size_t)co * cin + ci) * K + k];
}

// ConvT phase r (0 <= r < s) owns taps k = r + s*j, j < Kr(r) = ceil((K - r) / s): phases r < K % s carry
// ceil(K/s) taps, the rest floor(K/s) (no zero taps, unlike a uniform ceil(K/s) layout). Layout:
// [r][ci][k'][cout_pad] with k' = Kr(r) - 1 - j (input index ascends with k'), phases back to back.
void vck_convt1d_pack(const float* w, int cin, int cout, int K, int stride, float* packed) {
  const int cp = round_up(cout, kCoutPadTo);
  const int s = stride;
  std::memset(packed, 0, sizeof(float) * (size_t)cin * K * cp);
  size_t off = 0;
  for (int r = 0; r < s; ++r) {
    const int Kr = (K - r + s - 1) / s;
    for (int ci = 0; ci < cin; ++ci)
      for (int kp = 0; kp < Kr; ++kp) {
        const int k = r + s * (Kr - 1 - kp);
        float* dst = packed + off + ((size_t)ci * Kr + kp) * cp;
        for (int co = 0; co < cout; ++co) dst[co] = w[((size_t)ci * cout + co) * K + k];
      }
    off += (size_t)cin * Kr * cp;
  }
}

void vck_conv1d_force_tile(int tile_id) { g_force_tile = tile_id; }
void vck_conv1d_debug(int mode) { g_force_ct = mode; }  // bench: -1 auto, else force tap mode 0/1/2
void vck_conv1d_kernel_version(int v) { g_kver = v; }
void vck_conv1d_phase_order(int phase_fast) { g_phase_fast = phase_fast; }
void vck_conv1d_small_win(int on) { g_small_win = on; }  // bench A/B only
void vck_conv1d_tile_limit(int n) { g_tile_limit = n; }  // bench A/B only: tune / auto-pick only tiles <= n (0 = all)

int vck_conv1d(const vck_conv1d_args* a, void* stream) {
  if (!a || !a->x || !a->y || !a->wp || a->B <= 0 || a->cin <= 0 || a->cout <= 0 || a->K <= 0 || a->dil <= 0) return -1;
  ConvKP p{};
  p.x = a->x; p.xbs = a->x_bstride; p.y = a->y; p.ybs = a->y_bstride; p.wp = a->wp; p.bias = a->bias;
  p.res = a->res; p.rbs = a->res_bstride; p.scale = a->out_scale == 0.f ? 1.f : a->out_scale;
  p.B = a->B; p.cin = a->cin; p.cout = a->cout; p.lin = a->lin; p.lout = a->lout;
  p.cout_pad = round_up(a->cout, kCoutPadTo);
  p.transposed = a->transposed; p.sd = a->dil; p.pad = a->pad;
  p.ycs = a->y_cstride ? a->y_cstride : a->lout;
  p.yts = a->y_tstride ? a->y_tstride : 1;
  p.pre = a->pre; p.slope = a->slope; p.alpha = a->alpha; p.inv = a->inv_alpha; p.asc = a->aff_scale; p.ash = a->aff_shift;
  if ((p.pre == VCK_PRE_SNAKE || p.pre == VCK_PRE_AFFINE_SNAKE) && (!p.alpha || !p.inv)) return -1;
  if ((p.pre == VCK_PRE_AFFINE_SNAKE || p.pre == VCK_PRE_AFFINE_LEAKY) && (!p.asc || !p.ash)) return -1;
  const int Kr = a->transposed ? (a->K + a->dil - 1) / a->dil : a->K;
  p.ks = 1; p.kslice = a->cin; p.ws = nullptr;
  if (a->ksplit > 1 && !(!a->transposed && a->cout <= kSmallCout)) {
    p.kslice = (a->cin + a->ksplit - 1) / a->ksplit;
    p.ks = (a->cin + p.kslice - 1) / p.kslice;  // every slice non-empty
    p.ws = a->ws;
    if (p.ks > 1 && !p.ws) return -1;
    if (g_kver == 1 && p.ks > 1) return -3;
  }
  if (!a->transposed && a->cout <= kSmallCout && g_choice_override < 0 && g_force_tile == 0) {
    if (g_small_win && a->dil == 1) {
      const cudaStream_t s = static_cast<cudaStream_t>(stream);
      bool ok = false;
      switch (a->cout) {
        case 1: ok = launch_small_win<1>(p, a->K, s); break;
        case 2: ok = launch_small_win<2>(p, a->K, s); break;
        case 3: ok = launch_small_win<3>(p, a->K, s); break;
        case 4: ok = launch_small_win<4>(p, a->K, s); break;
      }
      if (ok) return cudaGetLastError() == cudaSuccess ? 0 : -4;
    }
    const size_t sm = sizeof(float) * (size_t)a->cin * a->K * kSmallCout;
    if (sm <= 48 * 1024) {
      p.tpp = a->K;
      conv_small_cout_k<<<dim3((a->lout + 255) / 256, a->B), 256, sm, static_cast<cudaStream_t>(stream)>>>(p);
      return cudaGetLastError() == cudaSuccess ? 0 : -4;
    }
  }
  // Tap mode: CONTIG for dilated convs where the phase gather is wasteful: few channels (the block's
  // Kdim is small, so staging dominates) or a dilation large enough that a phase reads 1 float per
  // 32-byte sector. Screen-derived rule (RTX 3060).
  int ct = 0;  // tap mode (see Cfg2)
  if (!a->transposed) ct = ((a->cin <= 96) || (a->dil >= 6)) ? 1 : 0;
  if (g_force_ct >= 0) ct = g_force_ct;
  if (a->transposed && ct == 1) ct = 2;  // ConvT has no contiguous-tap form
  int choice = g_choice_override;
  if (choice < 0 && g_force_tile == 0 && g_force_ct < 0) {
    std::lock_guard<std::mutex> lk(g_tuned_mu);
    auto it = g_tuned.find(tune_key(a));
    if (it != g_tuned.end()) choice = it->second;
  }
  if (choice >= 0) ct = choice & 3;
  const int nph_all = ct == 1 ? 1 : a->dil;  // conv: d phases (or 1 in CONTIG); ConvT: s phases
  p.nphase = nph_all;
  const int maxM = (a->lout + nph_all - 1) / nph_all;
  float e0 = 0.f;
  const TileDesc& t = choice >= 0 ? kTiles[(choice >> 3) - 1] : choose_tile(p, maxM, ct, &e0);
  p.tpp = (maxM + t.BN - 1) / t.BN;
  p.phase_fast = g_phase_fast;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  // Launch groups: one for a conv; for ConvT with K % s != 0, phases [0, K % s) carry ceil(K/s) taps and
  // phases [K % s, s) carry floor(K/s), so they run as two launches with their own tap counts.
  int grp_first[2] = {0, 0}, grp_n[2] = {nph_all, 0}, grp_k[2] = {Kr, 0};
  if (a->transposed) {
    const int sst = a->dil, hi = a->K % sst;
    if (a->K < sst) return -2;
    if (hi) {
      grp_n[0] = hi; grp_k[0] = (a->K + sst - 1) / sst;
      grp_first[1] = hi; grp_n[1] = sst - hi; grp_k[1] = a->K / sst;
    } else {
      grp_k[0] = a->K / sst;
    }
    if (g_kver == 1 && hi) return -3;
  }
  long long woff = 0;
  for (int g = 0; g < 2; ++g) {
    if (grp_n[g] == 0) continue;
    p.phase0 = grp_first[g];
    p.nphase = grp_n[g];
    p.woff = woff;
    p.xp = round_up(t.BN + (grp_k[g] - 1) * a->dil, 4);
    int rc = launch_kr(grp_k[g], p, t, ct, s);
    if (rc == -6 && choice < 0 && t.id != 1) {
      // Untuned pick needs more shared memory than this device has (e.g. HIP's 64 KB LDS): the 128x128 tile always
      // fits. Same bytes (every tile sums in the same order).
      p.tpp = (maxM + kTiles[0].BN - 1) / kTiles[0].BN;
      p.xp = round_up(kTiles[0].BN + (grp_k[g] - 1) * a->dil, 4);
      rc = launch_kr(grp_k[g], p, kTiles[0], ct, s);
      p.tpp = (maxM + t.BN - 1) / t.BN;
    }
    if (rc) return rc;
    woff += (long long)grp_n[g] * p.cin * grp_k[g] * p.cout_pad;
  }
  if (p.ks > 1) {
    const size_t n = (size_t)a->B * a->cout * a->lout;
    const int blocks = (int)std::min<size_t>((n + 255) / 256, (size_t)sm_count() * 16);
    conv_ksplit_reduce_k<<<blocks, 256, 0, s>>>(p);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

size_t vck_conv1d_ws_floats(const vck_conv1d_args* a) {
  if (!a || a->ksplit <= 1 || (!a->transposed && a->cout <= kSmallCout)) return 0;
  const int kslice = (a->cin + a->ksplit - 1) / a->ksplit;
  const int ks = (a->cin + kslice - 1) / kslice;
  return ks > 1 ? (size_t)ks * a->B * a->cout * a->lout : 0;
}

int vck_conv1d_suggest_ksplit(const vck_conv1d_args* a) {
  if (!a || (!a->transposed && a->cout <= kSmallCout)) return 1;
  const int nph = a->transposed ? a->dil : (a->dil >= 6 || a->cin <= 96 ? 1 : a->dil);
  const long mtiles = ((a->lout + nph - 1) / nph + 127) / 128;
  const long blocks1 = (long)((a->cout + 127) / 128) * mtiles * nph;  // B = 1 grid of the 128x128 tile
  // Rule from the RTX 3060 screens: split only when the B = 1 grid has fewer blocks than SMs, and keep >= 192
  // reduction terms (cin x taps per phase) per slice; below that the partial writes + second pass cost more than
  // the extra blocks gain (Sano up0 2 slices 0.79x, res0 3 slices 0.81x; Sano pre 6 slices 2.25x faster).
  const int sms = sm_count();
#if defined(VCK_HIP)
  if (blocks1 >= sms) return 1;      // RX 7900 XTX screens: Sano up0 (32 blocks / 48 WGPs) 77 -> 55 us, kok_dec 414 -> 269
#else
  if (2 * blocks1 > sms) return 1;   // RTX 3060 lab: Sano res0 (27 blocks / 28 SMs) split 2-3 was 0.64-0.83x at B=4
#endif
  const int kr = a->transposed ? (a->K + a->dil - 1) / a->dil : a->K;
  int ks = (int)std::min<long>(8, (2L * sms + blocks1 - 1) / blocks1);
  ks = std::min(ks, (a->cin * kr) / 192);
  return std::max(ks, 1);
}

// Time every (tile, mode) candidate for this exact call geometry on `stream` and cache the fastest.
// Writes a->y (garbage until the final run). Returns the choice (tile*8 + mode), or a negative error.
int vck_conv1d_tune(const vck_conv1d_args* a, void* stream) {
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  // Two passes over the candidates; a candidate's time is its faster pass (one noisy pass picked a 3-5% slower
  // tile on several shapes in the screens).
  std::map<int, float> tbest;
  for (int pass = 0; pass < 2; ++pass)
    for (int tile = 1; tile <= (g_tile_limit ? std::min(g_tile_limit, kNumTiles) : kNumTiles); ++tile)
      for (int ct = 0; ct <= 2; ++ct) {
        if (ct == 1 && a->transposed) continue;
        if (ct == 2 && !a->transposed && a->dil == 1) continue;  // identical to mode 1 there
        const int c = tile * 8 + ct;
        if (pass && !tbest.count(c)) continue;
        g_choice_override = c;
        if (vck_conv1d(a, stream) != 0) { cudaGetLastError(); continue; }  // e.g. smem too large
        // >= ~1 ms of back-to-back launches per timing (3 launches of a 50 us conv were too noisy to rank tiles that
        // differ by 3-5%); per-launch time, best of the passes.
        int n = 3;
        float ms = 0.f;
        for (int cal = 0; cal < 2; ++cal) {
          cudaEventRecord(e0, st);
          for (int r = 0; r < n; ++r) vck_conv1d(a, stream);
          cudaEventRecord(e1, st);
          cudaEventSynchronize(e1);
          cudaEventElapsedTime(&ms, e0, e1);
          if (cal == 0 && ms < 1.f) n = std::min(64, std::max(3, (int)(3.f / std::max(ms, 1e-3f)) + 1));
          else break;
        }
        const float per = ms / n;
        tbest[c] = tbest.count(c) ? std::min(tbest[c], per) : per;
      }
  g_choice_override = -1;
  float best = 1e30f;
  int bestc = -1;
  for (const auto& kv : tbest)
    if (kv.second < best) { best = kv.second; bestc = kv.first; }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  if (bestc < 0) return -7;
  std::lock_guard<std::mutex> lk(g_tuned_mu);
  g_tuned[tune_key(a)] = bestc;
  return bestc;
}

}  // extern "C"
