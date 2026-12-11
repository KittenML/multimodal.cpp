// vck persistent LSTM.
//
// Problem: an LSTM layer is T dependent steps; each step is a [4H x H] x [H x B] mat-vec plus a cell
// update. Launching kernels per step (the unrolled pattern: audio.cpp/ggml issues ~10 ops per step) makes
// the layer launch-bound: at H=256 a step is ~0.26 MFLOP per row, far below one launch's cost.
//
// Design: one cooperative launch per layer (both directions). Block (dir, blk) owns UPB hidden units,
// i.e. their 4*UPB gate rows of W_hh, which it loads into REGISTERS once and keeps for all T steps
// (H=256, UPB=16: 64 rows x 256 = 64 KB per block, 64 floats per thread). Per step:
//   1. wait until every block of this direction published h_{t-1} (monotonic per-direction counter,
//      acquire by thread 0 then __syncthreads), copy h_{t-1} (B x H) from L2 into shared memory;
//   2. each lane multiplies its 8 columns of each of its rows by h, and a fixed butterfly
//      "transpose-reduce" over the 32 lanes produces each row's dot product (log2(rows) halving rounds,
//      then plain xor rounds): 16 shuffles for 16 rows instead of 80 for 16 separate reductions;
//   3. gate = gin + dot; c = f*c + i*g; h = o*tanh(c) (c lives in registers for the whole sequence);
//   4. write h_t to the exchange buffer and the output, __threadfence, then atomicAdd the counter.
// Numerics: fp32 FMA; each row's dot product uses one fixed order (lane-local ascending columns, then
// the fixed butterfly), independent of B and of other rows: batch-invariant by construction.
#include "../common/vck_runtime.h"
#include "../include/vck/vck.h"

#include <cstring>

namespace {

constexpr int kNT = 256;  // 8 warps
constexpr int kBMax = 16; // rows per launch (larger B runs in independent row groups: still batch-invariant)

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
#if !defined(VCK_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#elif !defined(VCK_HIP)
  // sm_6x has no ld.acquire (PTX ISA 6.0+ for sm_70): volatile load, then a fence orders the h reads after it.
  const unsigned v = *(volatile const unsigned*)p;
  __threadfence();
  return v;
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

// Butterfly transpose-reduce: v[0..R) are this lane's partials for R rows. After it, the lane holds the
// full 32-lane sum of row `row_of_lane(lane)` in v[0]. Order is fixed (depends only on lane and R).
template <int R>
__device__ __forceinline__ float transpose_reduce(float (&v)[R], int lane) {
  int n = R;
  int off = 16;
#pragma unroll
  for (int round = 0; round < 5; ++round) {
    if (n > 1) {
      const bool hi = (lane & off) != 0;
      const int h = n / 2;
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        if (q < h) {
          const float send = hi ? v[q] : v[q + h];
          const float keep = hi ? v[q + h] : v[q];
          const float recv = VCK_SHFL_XOR(send, off);
          v[q] = keep + recv;
        }
      }
      n = h;
    } else {
      v[0] = v[0] + VCK_SHFL_XOR(v[0], off);
    }
    off >>= 1;
  }
  return v[0];
}
// Row index whose sum lane `lane` holds after transpose_reduce<R>: halving rounds use lane bits 4,3,...
template <int R>
__device__ __forceinline__ int row_of_lane(int lane) {
  int r = 0, n = R, off = 16;
  while (n > 1) {
    if (lane & off) r += n / 2;
    n /= 2;
    off >>= 1;
  }
  return r;
}

template <int H, int UPB>
struct LCfg {
  static constexpr int R = 4 * UPB;     // rows per block (unit-major: row = u*4 + gate)
  static constexpr int RPW = R / 8;     // rows per warp
  static constexpr int UW = RPW / 4;    // units per warp
  static constexpr int CPL = H / 32;    // columns per lane
  static constexpr int NBD = H / UPB;   // blocks per direction
  static constexpr int PAIRS = (UW * kBMax + 31) / 32;  // (unit, b) pairs per lane
};

// Blocks per SM the register budget must allow so all ndir*H/UPB blocks are co-resident on 28 SMs.
template <int UPB> struct MinB { static constexpr int v = UPB >= 32 ? 1 : UPB >= 16 ? 2 : 3; };

template <int H, int UPB>
__global__ void __launch_bounds__(kNT, MinB<UPB>::v)
lstm_persist_k(const float* __restrict__ gin, const float* __restrict__ whh, const int* __restrict__ lens, int B,
               int T, int ndir, float* __restrict__ out, float* hx, unsigned* flags) {
  using C = LCfg<H, UPB>;
  static_assert(C::RPW >= 4 && (C::RPW & (C::RPW - 1)) == 0, "rows per warp must be a power of two >= 4");
  __shared__ __align__(16) float hs[kBMax * H];
  __shared__ float gs[kBMax * C::R];
  __shared__ int ls[kBMax];

  const int dir = blockIdx.x / C::NBD, blk = blockIdx.x % C::NBD;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit0 = blk * UPB;
  const size_t gstride = (size_t)ndir * 4 * H * T;  // per-row stride of gin [B][T][ndir*4H]
  const size_t grow = (size_t)ndir * 4 * H;          // per-step stride of gin
  const size_t ostride = (size_t)ndir * H * T;

  // W_hh rows of this lane, held in registers for the whole sequence.
  float w[C::RPW][C::CPL];
#pragma unroll
  for (int rr = 0; rr < C::RPW; ++rr) {
    const int lr = warp * C::RPW + rr, u = lr >> 2, g = lr & 3;
    const float* src = whh + ((size_t)dir * 4 * H + (size_t)g * H + unit0 + u) * H + lane * C::CPL;
#pragma unroll
    for (int c = 0; c < C::CPL; c += 4) {
      const float4 v = *reinterpret_cast<const float4*>(src + c);
      w[rr][c] = v.x; w[rr][c + 1] = v.y; w[rr][c + 2] = v.z; w[rr][c + 3] = v.w;
    }
  }
  if (threadIdx.x < kBMax) ls[threadIdx.x] = threadIdx.x < B ? lens[threadIdx.x] : 0;
  float cst[C::PAIRS];
#pragma unroll
  for (int q = 0; q < C::PAIRS; ++q) cst[q] = 0.f;
  int maxlen = 0;
  for (int b = 0; b < B; ++b) maxlen = max(maxlen, lens[b]);
  __syncthreads();

  const int myrow = row_of_lane<C::RPW>(lane);
  for (int s = 0; s < maxlen; ++s) {
    // gin for this lane's (unit, b) pairs: independent of h, so issued before the wait.
    float gp[C::PAIRS][4];
#pragma unroll
    for (int q = 0; q < C::PAIRS; ++q) {
      const int pr = lane + 32 * q, b = pr / C::UW, u = warp * C::UW + pr % C::UW;
#pragma unroll
      for (int g = 0; g < 4; ++g) gp[q][g] = 0.f;
      if (b < B && s < ls[b]) {
        const int tpos = dir == 0 ? s : ls[b] - 1 - s;
#pragma unroll
        for (int g = 0; g < 4; ++g)
          gp[q][g] = __ldg(gin + (size_t)b * gstride + (size_t)tpos * grow + (size_t)dir * 4 * H + (size_t)g * H + unit0 + u);
      }
    }
    // 1. wait for h_{s-1} of every block of this direction, stage it in shared memory.
    if (s > 0) {
      if (threadIdx.x == 0) {
        const unsigned need = (unsigned)(C::NBD * s);
        while (ld_acquire(flags + dir) < need) {
        }
      }
      __syncthreads();
      const float* hsrc = hx + ((size_t)(s & 1) * ndir + dir) * kBMax * H;
      for (int e = threadIdx.x; e < B * H; e += kNT) hs[e] = VCK_LDCG(hsrc + e);
    } else {
      for (int e = threadIdx.x; e < B * H; e += kNT) hs[e] = 0.f;
    }
    __syncthreads();
    // 2. dot products, one batch row at a time (fixed order per row).
    for (int b = 0; b < B; ++b) {
      float v[C::RPW];
      const float* hb = hs + b * H + lane * C::CPL;
      float hr[C::CPL];
#pragma unroll
      for (int c = 0; c < C::CPL; c += 4) {
        const float4 x = *reinterpret_cast<const float4*>(hb + c);
        hr[c] = x.x; hr[c + 1] = x.y; hr[c + 2] = x.z; hr[c + 3] = x.w;
      }
#pragma unroll
      for (int rr = 0; rr < C::RPW; ++rr) {
        float a = 0.f;
#pragma unroll
        for (int c = 0; c < C::CPL; ++c) a = fmaf(w[rr][c], hr[c], a);
        v[rr] = a;
      }
      const float sum = transpose_reduce<C::RPW>(v, lane);
      if ((lane & 1) == 0) gs[b * C::R + warp * C::RPW + myrow] = sum;
    }
    VCK_SYNCWARP();
    // 3. cell update for this warp's units; 4. publish h.
    float* hdst = hx + ((size_t)((s + 1) & 1) * ndir + dir) * kBMax * H;
#pragma unroll
    for (int q = 0; q < C::PAIRS; ++q) {
      const int pr = lane + 32 * q, b = pr / C::UW, ul = pr % C::UW, u = warp * C::UW + ul;
      if (b >= B) continue;
      const int unit = unit0 + u;
      float hnew;
      if (s < ls[b]) {
        const float* gb = gs + b * C::R + u * 4;
        const float ig = sigm(gp[q][0] + gb[0]);
        const float fg = sigm(gp[q][1] + gb[1]);
        const float gg = tanhf(gp[q][2] + gb[2]);
        const float og = sigm(gp[q][3] + gb[3]);
        cst[q] = fmaf(fg, cst[q], ig * gg);
        hnew = og * tanhf(cst[q]);
        const int tpos = dir == 0 ? s : ls[b] - 1 - s;
        out[(size_t)b * ostride + ((size_t)dir * H + unit) * T + tpos] = hnew;
      } else {
        hnew = hs[b * H + unit];
        out[(size_t)b * ostride + ((size_t)dir * H + unit) * T + s] = 0.f;
      }
      hdst[(size_t)b * H + unit] = hnew;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(flags + dir, 1u);
    }
  }
  // Positions [maxlen, T) are zero for every row.
  for (int t = maxlen; t < T; ++t)
    for (int e = threadIdx.x; e < B * UPB; e += kNT) {
      const int b = e / UPB, u = e % UPB;
      out[(size_t)b * ostride + ((size_t)dir * H + unit0 + u) * T + t] = 0.f;
    }
}

// Unrolled baseline: one launch per step, W_hh read from global (L2) every step. Same math and order.
template <int H, int UPB>
__global__ void __launch_bounds__(kNT) lstm_step_k(const float* __restrict__ gin, const float* __restrict__ whh,
                                                    const int* __restrict__ lens, int B, int T, int ndir,
                                                    float* __restrict__ out, const float* hin, float* hout,
                                                    float* cbuf, int s) {
  using C = LCfg<H, UPB>;
  __shared__ __align__(16) float hs[kBMax * H];
  __shared__ float gs[kBMax * C::R];
  const int dir = blockIdx.x / C::NBD, blk = blockIdx.x % C::NBD;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit0 = blk * UPB;
  const size_t gstride = (size_t)ndir * 4 * H * T, ostride = (size_t)ndir * H * T;
  for (int e = threadIdx.x; e < B * H; e += kNT) hs[e] = hin[(size_t)dir * kBMax * H + e];
  __syncthreads();
  const int myrow = row_of_lane<C::RPW>(lane);
  for (int b = 0; b < B; ++b) {
    float v[C::RPW];
#pragma unroll
    for (int rr = 0; rr < C::RPW; ++rr) {
      const int lr = warp * C::RPW + rr, u = lr >> 2, g = lr & 3;
      const float* src = whh + ((size_t)dir * 4 * H + (size_t)g * H + unit0 + u) * H + lane * C::CPL;
      float a = 0.f;
#pragma unroll
      for (int c = 0; c < C::CPL; ++c) a = fmaf(__ldg(src + c), hs[b * H + lane * C::CPL + c], a);
      v[rr] = a;
    }
    const float sum = transpose_reduce<C::RPW>(v, lane);
    if ((lane & 1) == 0) gs[b * C::R + warp * C::RPW + myrow] = sum;
  }
  VCK_SYNCWARP();
  for (int pr = lane; pr < C::UW * B; pr += 32) {
    const int b = pr / C::UW, u = warp * C::UW + pr % C::UW, unit = unit0 + u;
    const int len = lens[b];
    float* cp = cbuf + ((size_t)dir * kBMax + b) * H + unit;
    float hnew;
    if (s < len) {
      const int tpos = dir == 0 ? s : len - 1 - s;
      float gp[4];
      for (int g = 0; g < 4; ++g) gp[g] = gin[(size_t)b * gstride + (size_t)tpos * ndir * 4 * H + (size_t)dir * 4 * H + (size_t)g * H + unit];
      const float* gb = gs + b * C::R + u * 4;
      const float ig = sigm(gp[0] + gb[0]), fg = sigm(gp[1] + gb[1]), gg = tanhf(gp[2] + gb[2]), og = sigm(gp[3] + gb[3]);
      const float c = fmaf(fg, *cp, ig * gg);
      *cp = c;
      hnew = og * tanhf(c);
      out[(size_t)b * ostride + ((size_t)dir * H + unit) * T + tpos] = hnew;
    } else {
      hnew = hs[b * H + unit];
      out[(size_t)b * ostride + ((size_t)dir * H + unit) * T + s] = 0.f;
    }
    hout[((size_t)dir * kBMax + b) * H + unit] = hnew;
  }
}

int g_lstm_last_err = 0;  // last launch error code (diagnostics: vck_lstm_last_error)

template <int H, int UPB>
int run_persistent(const float* gin, const float* whh, const int* lens, int B, int T, int ndir, float* out,
                   float* hx, unsigned* flags, cudaStream_t st) {
  using C = LCfg<H, UPB>;
  int dev = 0, sms = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, (const void*)lstm_persist_k<H, UPB>, kNT, 0);
  const int blocks = ndir * C::NBD;
  if (per_sm * sms < blocks) return -5;  // not co-resident: caller falls back
  cudaMemsetAsync(flags, 0, sizeof(unsigned) * 2, st);
  void* args[] = {(void*)&gin, (void*)&whh, (void*)&lens, (void*)&B, (void*)&T, (void*)&ndir, (void*)&out, (void*)&hx, (void*)&flags};
#if defined(VCK_HIP)
  // ROCm under WSL2 (librocdxg on an RX 7900 XTX) reports cooperative launch as supported but every
  // hipLaunchCooperativeKernel fails with hipErrorLaunchFailure (ROCm 7.2.4): the cooperative
  // queue needs GWS, which the dxg path does not expose. The kernel only needs co-residency (it synchronises
  // with its own flags, not grid.sync), so after the first failure it uses a plain launch, and only when the grid
  // is at most half of the occupancy bound, so a concurrent kernel cannot keep a block from being scheduled.
  static int coop_broken = 0;
  if (!coop_broken) {
    const cudaError_t e = cudaLaunchCooperativeKernel((const void*)lstm_persist_k<H, UPB>, dim3(blocks), dim3(kNT), args, 0, st);
    if (e == cudaSuccess) return 0;
    g_lstm_last_err = (int)e;
    (void)hipGetLastError();
    coop_broken = 1;
  }
  if (2 * blocks > per_sm * sms) return -5;
  hipLaunchKernelGGL((lstm_persist_k<H, UPB>), dim3(blocks), dim3(kNT), 0, st, gin, whh, lens, B, T, ndir, out, hx, flags);
  return hipGetLastError() == hipSuccess ? 0 : -4;
#else
  const cudaError_t e = cudaLaunchCooperativeKernel((const void*)lstm_persist_k<H, UPB>, dim3(blocks), dim3(kNT), args, 0, st);
  if (e != cudaSuccess) g_lstm_last_err = (int)e;
  return e == cudaSuccess ? 0 : -4;
#endif
}

int g_lstm_upb = 0;  // 0 = auto

}  // namespace

extern "C" {

size_t vck_lstm_packed_floats(int H, int ndir) { return (size_t)ndir * 4 * H * H; }
void vck_lstm_pack(const float* w_hh, int H, int ndir, float* packed) {
  std::memcpy(packed, w_hh, sizeof(float) * vck_lstm_packed_floats(H, ndir));  // PyTorch layout is used as is
}
size_t vck_lstm_workspace_bytes(int B, int H, int ndir) {
  (void)B;
  // hx [2][ndir][kBMax][H] + c [ndir][kBMax][H] (unrolled) + flags
  return sizeof(float) * (size_t)3 * 2 * kBMax * H + 256;
}

void vck_lstm_force_upb(int upb) { g_lstm_upb = upb; }
int vck_lstm_last_error(void) { return g_lstm_last_err; }

int vck_lstm_persistent(const float* gin, const float* whh, const int* lens, int B, int T, int H, int ndir,
                        float* out, void* ws, void* stream) {
  if (H != 256 || ndir < 1 || ndir > 2 || B < 1 || T < 1) return -2;  // other H: instantiate below when a model needs it
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  float* hx = static_cast<float*>(ws);
  unsigned* flags = reinterpret_cast<unsigned*>(static_cast<char*>(ws) + sizeof(float) * (size_t)3 * 2 * kBMax * H);
  for (int b0 = 0; b0 < B; b0 += kBMax) {
    const int nb = B - b0 < kBMax ? B - b0 : kBMax;
    const float* g = gin + (size_t)b0 * ndir * 4 * H * T;
    float* o = out + (size_t)b0 * ndir * H * T;
    const int upb = g_lstm_upb ? g_lstm_upb : (nb <= 4 ? 8 : 16);
    int rc;
    if (upb == 8) rc = run_persistent<256, 8>(g, whh, lens + b0, nb, T, ndir, o, hx, flags, st);
    else if (upb == 16) rc = run_persistent<256, 16>(g, whh, lens + b0, nb, T, ndir, o, hx, flags, st);
    else rc = run_persistent<256, 32>(g, whh, lens + b0, nb, T, ndir, o, hx, flags, st);
    if (rc == -5 && upb != 32 && !g_lstm_upb)  // smaller GPU: fewer, fatter blocks still fit
      rc = run_persistent<256, 32>(g, whh, lens + b0, nb, T, ndir, o, hx, flags, st);
    if (rc) return rc;
  }
  return 0;
}

int vck_lstm_unrolled(const float* gin, const float* whh, const int* lens, int B, int T, int H, int ndir, float* out,
                      void* ws, void* stream) {
  if (H != 256 || B < 1 || B > kBMax) return -2;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  float* h0 = static_cast<float*>(ws);
  float* h1 = h0 + (size_t)2 * kBMax * H;
  float* cb = h1 + (size_t)2 * kBMax * H;
  cudaMemsetAsync(ws, 0, sizeof(float) * (size_t)3 * 2 * kBMax * H, st);
  int maxlen = T;  // lens live on the device; the unrolled baseline runs T steps (rows past their length idle)
  using C = LCfg<256, 16>;
  for (int s = 0; s < maxlen; ++s) {
    const float* hin = (s & 1) ? h1 : h0;
    float* hout = (s & 1) ? h0 : h1;
    lstm_step_k<256, 16><<<ndir * C::NBD, kNT, 0, st>>>(gin, whh, lens, B, T, ndir, out, hin, hout, cb, s);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

}  // extern "C"
