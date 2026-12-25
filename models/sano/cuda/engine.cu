// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
//
// SanoTTS (piperlite) on CUDA: ragged cross-request batching with fused
// direct-convolution kernels. Built with --fmad=false: every fused
// multiply-add below is explicit (__fmaf_rn), every other mul/add rounds
// separately, so the arithmetic is exactly what the source says.
//
// Layout. Requests are concatenated along time with zero gaps between them
// (kGapFrames frames at frame rate, scaled by the upsampling factor at each
// level). Every conv reads zeros in the gaps and its epilogue writes zeros
// there, so each request sees exactly the zero padding it would see alone.
// Each output's accumulation order is fixed by (tap, input channel), never by
// the tile or the batch: results are batch-invariant byte for byte.
#include "src/engine.h"  // models/sano/cuda/src (unambiguous: ../src is the shared CPU engine since sano-cpu landed; D-INT-15)

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace sano {
namespace {

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t err_ = (x);                                                                   \
        if (err_ != cudaSuccess)                                                                  \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(err_) + " at " + \
                                     __FILE__ + ":" + std::to_string(__LINE__));                  \
    } while (0)

constexpr int kGapFrames = 8;     // >= max halo at every level (res0: 36 samples = 4.5 frames)
constexpr int kGapTokens = 4;     // >= k5 halo (2) at token level
// Receptive-field halo for exact windowed (streaming) rendering, in frames. Sum of
// one-sided reaches: frame stage 4 blocks x 2 k5 convs (16) + pre k7 (3) + up0 (1) +
// res0 (45 samples / 8 = 6) + up1 (1) + res1 (1) + up2 (1) + res2/post (1) = 30; 40 for margin.
// Byte identity with whole-utterance output is tested, not assumed (sano_cli --stream-test).
constexpr int64_t kHaloFrames = 40;

enum Pre { PRE_NONE = 0, PRE_LRELU = 1 };          // lrelu slope 0.1 (bank/convT inputs)
enum Epi {
    EPI_PLAIN = 0,
    EPI_SILU = 1,        // t = silu(conv)
    EPI_RES = 2,         // y1 = conv + res
    EPI_RES_SCALED = 3,  // x' = res + scale * conv
    EPI_BANK_FIRST = 4,  // S = conv + res
    EPI_BANK_MID = 5,    // S = S + (conv + res)
    EPI_BANK_LAST = 6,   // S = (S + (conv + res)) / 3
};
enum Mode { MODE_FAST = 0, MODE_EXACT_MULADD = 1, MODE_EXACT_FMA = 2 };

struct ConvArgs {
    const float * x;
    int cin;
    float * y;
    int cout;
    int cout_pad;
    const float * res;
    float * sum;
    const float * w;     // [K][cin][cout_pad]
    const float * b;     // [cout]
    int K, dil;
    long long cols;
    int rate;            // columns per mask unit
    const uint8_t * valid;
    float scale;
};

__device__ __forceinline__ float lrelu(float v, float slope) { return v > 0.f ? v : __fmul_rn(slope, v); }

// CIN/KK/DIL > 0 make the channel count, taps and dilation compile-time constants
// (hot residual-bank shapes): shared-memory reads then use immediate offsets and
// the inner loops unroll; 0 means read them from the arguments.
#ifndef SANO_CONV_UNROLL
#define SANO_CONV_UNROLL 8      // ci-loop unroll of the direct conv (screen knob; 8 = initial default)
#endif
// __launch_bounds__ minimum resident blocks per SM for the direct conv, per arithmetic mode (updated screen, dev
// RTX 3060, offline b1-b16: exact 2 = +1.5-4.5% vs 1, 3 = -2.6% at b1; fast 3 = +0-3%, 4 = -4% everywhere).
// It caps registers per thread so more blocks stay resident; the arithmetic (and so the output bytes) is unchanged.
#ifndef SANO_CONV_MINB_EXACT
#define SANO_CONV_MINB_EXACT 2
#endif
#ifndef SANO_CONV_MINB_FAST
#define SANO_CONV_MINB_FAST 3
#endif
constexpr int kConvUnroll = SANO_CONV_UNROLL;   // #pragma unroll does not macro-expand its argument
template <int NW, int CO_T, int T_PER, int MODE, int PRE, int EPI, int CIN = 0, int KK = 0, int DIL = 0>
__global__ void __launch_bounds__(NW * 32, MODE == MODE_FAST ? SANO_CONV_MINB_FAST : SANO_CONV_MINB_EXACT)
    conv1d_kernel(ConvArgs a) {
    extern __shared__ float sx[];
    constexpr int TT = 32 * T_PER;
    const int cin = CIN > 0 ? CIN : a.cin;
    const int K = KK > 0 ? KK : a.K;
    const int dil = DIL > 0 ? DIL : a.dil;
    const int H = dil * (K / 2);
    const int W = TT + 2 * H;
    const long long t0 = static_cast<long long>(blockIdx.x) * TT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Stage the input tile (+ halo) once, pre-activation applied. Loads are issued
    // in batches of 8 independent requests per thread so DRAM latency overlaps.
    {
        const int total = cin * W;
        for (int base = threadIdx.x; base < total; base += NW * 32 * 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                v[u] = 0.f;
                if (i < total) {
                    const int r = i / W, c = i - r * W;
                    const long long t = t0 - H + c;
                    if (t >= 0 && t < a.cols) v[u] = __ldg(a.x + static_cast<long long>(r) * a.cols + t);
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                if (i < total) sx[i] = (PRE == PRE_LRELU) ? lrelu(v[u], 0.1f) : v[u];
            }
        }
    }
    __syncthreads();
    const int cob = blockIdx.y * (NW * CO_T) + warp * CO_T;
    if (cob >= a.cout) return;
    float acc[CO_T][T_PER];
#pragma unroll
    for (int c = 0; c < CO_T; ++c) {
        const float bias = (cob + c < a.cout) ? a.b[cob + c] : 0.f;
#pragma unroll
        for (int j = 0; j < T_PER; ++j) acc[c][j] = bias;   // numpy: out = bias; out += tap_k ...
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float g[CO_T][T_PER];
        if (MODE != MODE_FAST) {
#pragma unroll
            for (int c = 0; c < CO_T; ++c)
#pragma unroll
                for (int j = 0; j < T_PER; ++j) g[c][j] = 0.f;
        }
        const float * xs = sx + lane + k * dil;
        const float * wk = a.w + (static_cast<long long>(k) * cin) * a.cout_pad + cob;
#pragma unroll kConvUnroll
        for (int ci = 0; ci < cin; ++ci) {
            float wv[CO_T];
            const float4 * w4 = reinterpret_cast<const float4 *>(wk + static_cast<long long>(ci) * a.cout_pad);
#pragma unroll
            for (int q = 0; q < CO_T / 4; ++q) {
                const float4 v = __ldg(w4 + q);
                wv[4 * q] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
            }
            float xv[T_PER];
#pragma unroll
            for (int j = 0; j < T_PER; ++j) xv[j] = xs[ci * W + 32 * j];
#pragma unroll
            for (int c = 0; c < CO_T; ++c)
#pragma unroll
                for (int j = 0; j < T_PER; ++j) {
                    if (MODE == MODE_FAST) acc[c][j] = __fmaf_rn(wv[c], xv[j], acc[c][j]);
                    else if (MODE == MODE_EXACT_FMA) g[c][j] = __fmaf_rn(wv[c], xv[j], g[c][j]);
                    else g[c][j] = __fadd_rn(g[c][j], __fmul_rn(wv[c], xv[j]));
                }
        }
        if (MODE != MODE_FAST) {
#pragma unroll
            for (int c = 0; c < CO_T; ++c)
#pragma unroll
                for (int j = 0; j < T_PER; ++j) acc[c][j] = __fadd_rn(acc[c][j], g[c][j]);
        }
    }
#pragma unroll
    for (int c = 0; c < CO_T; ++c) {
        const int co = cob + c;
        if (co >= a.cout) continue;
#pragma unroll
        for (int j = 0; j < T_PER; ++j) {
            const long long t = t0 + lane + 32 * j;
            if (t >= a.cols) continue;
            const long long idx = static_cast<long long>(co) * a.cols + t;
            const float v = acc[c][j];
            float out;
            if (EPI == EPI_PLAIN) {
                out = v;
            } else if (EPI == EPI_SILU) {
                out = __fdiv_rn(v, __fadd_rn(1.f, expf(-v)));
            } else if (EPI == EPI_RES) {
                out = __fadd_rn(v, a.res[idx]);
            } else if (EPI == EPI_RES_SCALED) {
                out = __fadd_rn(a.res[idx], __fmul_rn(a.scale, v));
            } else {
                const float y2 = __fadd_rn(v, a.res[idx]);
                if (EPI == EPI_BANK_FIRST) out = y2;
                else if (EPI == EPI_BANK_MID) out = __fadd_rn(a.sum[idx], y2);
                else out = __fdiv_rn(__fadd_rn(a.sum[idx], y2), 3.0f);
            }
            if (!a.valid[t / a.rate]) out = 0.f;
            if (EPI >= EPI_BANK_FIRST) a.sum[idx] = out;
            else a.y[idx] = out;
        }
    }
}

// Exact modes: acc = bias, then per tap acc += (inner product over ci). For a 1x1
// conv this is bias + g == g + bias (one add), i.e. BLAS sgemm then + bias.

struct ConvTArgs {
    const float * x;     // [cin][cols_in]
    float * y;           // [cout][cols_in * s]
    const float * w;     // [K][cin][cout_pad]
    const float * b;
    int cin, cout, cout_pad, s, p;
    long long cols_in;
    int rate_out;
    const uint8_t * valid;
};

// ---- fused residual bank (SANO-10) -------------------------------------------
// One kernel per bank: S = mean_b( y2_b ), y2 = conv2(lrelu(y1)) + y1,
// y1 = conv1(lrelu(x)) + x, branches (K,d1,d2) = (3,1,2), (5,2,6), (7,3,12).
// x is read from DRAM once (tile + 45-sample halo, lrelu applied in shared memory);
// y1 lives in shared memory (lrelu applied) and in registers (raw, centre); the
// bank sum lives in registers; S is written once. Arithmetic per output is the same
// sequence of roundings as the unfused kernels, so outputs are bit-identical to them.
struct BankArgs {
    const float * x;      // [C][cols] bank input (raw)
    float * out;          // [C][cols] bank output
    const float * w1[3];  // [K][C][C] (co contiguous) conv1 per branch
    const float * b1[3];
    const float * w2[3];
    const float * b2[3];
    long long cols;
    int rate;
    const uint8_t * valid;
};

template <int MODE, int CO_T, int NP, int C>
__device__ __forceinline__ void tap_accumulate(float (&acc)[CO_T][NP], const float * xs, int xstride,
                                               const float * wk, const int (&pos)[NP]) {
    // acc += sum_ci w[ci][co] * x[ci][pos]  in the mode's order (caller adds per tap)
#pragma unroll 4
    for (int ci = 0; ci < C; ++ci) {
        float wv[CO_T];
#pragma unroll
        for (int q = 0; q < CO_T / 4; ++q) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(wk + ci * C) + q);
            wv[4 * q] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const float xv = xs[ci * xstride + pos[j]];
#pragma unroll
            for (int c = 0; c < CO_T; ++c) {
                if (MODE == MODE_FAST) acc[c][j] = __fmaf_rn(wv[c], xv, acc[c][j]);
                else acc[c][j] = __fadd_rn(acc[c][j], __fmul_rn(wv[c], xv));
            }
        }
    }
}

// conv over positions pos[] (smem column indices of the output, already offset so that
// tap k reads column pos + k*D), result acc = (bias + tap0) + tap1 + ... (exact) or
// FMA chain from bias (fast).
template <int MODE, int CO_T, int NP, int K, int D, int C>
__device__ __forceinline__ void conv_positions(float (&acc)[CO_T][NP], const float * xs, int xstride,
                                               const float * w, const float * b, int cob,
                                               const int (&pos)[NP]) {
#pragma unroll
    for (int c = 0; c < CO_T; ++c)
#pragma unroll
        for (int j = 0; j < NP; ++j) acc[c][j] = b[cob + c];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        int pk[NP];
#pragma unroll
        for (int j = 0; j < NP; ++j) pk[j] = pos[j] + k * D;
        const float * wk = w + static_cast<long long>(k) * C * C + cob;
        if (MODE == MODE_FAST) {
            tap_accumulate<MODE, CO_T, NP, C>(acc, xs, xstride, wk, pk);
        } else {
            float g[CO_T][NP];
#pragma unroll
            for (int c = 0; c < CO_T; ++c)
#pragma unroll
                for (int j = 0; j < NP; ++j) g[c][j] = 0.f;
            tap_accumulate<MODE, CO_T, NP, C>(g, xs, xstride, wk, pk);
#pragma unroll
            for (int c = 0; c < CO_T; ++c)
#pragma unroll
                for (int j = 0; j < NP; ++j) acc[c][j] = __fadd_rn(acc[c][j], g[c][j]);
        }
    }
}

template <int C, int NW, int T_PER, int MODE, int B, int K, int D1, int D2>
__device__ __forceinline__ void bank_branch(const BankArgs & a, const float * sxl, float * sy, long long t0,
                                            int warp, int lane, int cob, float (&S)[4][T_PER]) {
    constexpr int CO_T = 4;
    constexpr int TT = 32 * T_PER;
    constexpr int HX = 45;                 // x tile halo (max over branches)
    constexpr int WX = TT + 2 * HX;
    constexpr int H1 = D1 * (K / 2), H2 = D2 * (K / 2);
    constexpr int WY = TT + 2 * H2;
    // ---- y1 centre (registers, raw) and its lrelu into sy[.][H2 + p] ----
    float y1c[CO_T][T_PER];
    {
        int pos[T_PER];
#pragma unroll
        for (int j = 0; j < T_PER; ++j) pos[j] = HX + lane + 32 * j - H1;   // tap 0 column in sxl
        conv_positions<MODE, CO_T, T_PER, K, D1, C>(y1c, sxl, WX, a.w1[B], a.b1[B], cob, pos);
#pragma unroll
        for (int j = 0; j < T_PER; ++j) {
            const long long t = t0 + lane + 32 * j;
            const bool ok = t < a.cols && a.valid[t / a.rate];
#pragma unroll
            for (int c = 0; c < CO_T; ++c) {
                float v = 0.f;
                if (ok) v = __fadd_rn(y1c[c][j], __ldg(a.x + static_cast<long long>(cob + c) * a.cols + t));
                y1c[c][j] = v;
                sy[(cob + c) * WY + H2 + lane + 32 * j] = lrelu(v, 0.1f);
            }
        }
    }
    // ---- y1 halo: columns [-H2, 0) and [TT, TT + H2) ----
    {
        constexpr int NH = (2 * H2 + 31) / 32;
        int pos[NH];
        long long tt[NH];
        int col[NH];
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            const int h = lane + 32 * j;                       // 0 .. 2*H2-1 (guarded)
            const int rel = h < H2 ? h - H2 : TT + (h - H2);   // position relative to t0
            col[j] = h < 2 * H2 ? rel + H2 : -1;
            tt[j] = t0 + rel;
            pos[j] = HX + (h < 2 * H2 ? rel : 0) - H1;
        }
        float y1h[CO_T][NH];
        conv_positions<MODE, CO_T, NH, K, D1, C>(y1h, sxl, WX, a.w1[B], a.b1[B], cob, pos);
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            if (col[j] < 0) continue;
            const bool ok = tt[j] >= 0 && tt[j] < a.cols && a.valid[tt[j] / a.rate];
#pragma unroll
            for (int c = 0; c < CO_T; ++c) {
                float v = 0.f;
                if (ok) v = __fadd_rn(y1h[c][j], __ldg(a.x + static_cast<long long>(cob + c) * a.cols + tt[j]));
                sy[(cob + c) * WY + col[j]] = lrelu(v, 0.1f);
            }
        }
    }
    __syncthreads();
    // ---- y2 = conv2(lrelu y1) + y1 ; bank sum ----
    {
        int pos[T_PER];
#pragma unroll
        for (int j = 0; j < T_PER; ++j) pos[j] = lane + 32 * j;   // tap 0 column (centre p -> H2 + p - H2)
        float y2[CO_T][T_PER];
        conv_positions<MODE, CO_T, T_PER, K, D2, C>(y2, sy, WY, a.w2[B], a.b2[B], cob, pos);
#pragma unroll
        for (int c = 0; c < CO_T; ++c)
#pragma unroll
            for (int j = 0; j < T_PER; ++j) {
                const float v = __fadd_rn(y2[c][j], y1c[c][j]);
                if (B == 0) S[c][j] = v;
                else if (B == 1) S[c][j] = __fadd_rn(S[c][j], v);
                else S[c][j] = __fdiv_rn(__fadd_rn(S[c][j], v), 3.0f);
            }
    }
    __syncthreads();   // sy is reused by the next branch
}

template <int C, int NW, int T_PER, int MODE>
__global__ void __launch_bounds__(NW * 32) bank_fused_kernel(BankArgs a) {
    extern __shared__ float smem[];
    constexpr int TT = 32 * T_PER, HX = 45, WX = TT + 2 * HX;
    float * sxl = smem;                // [C][WX]  lrelu(x)
    float * sy = smem + C * WX;        // [C][TT + 2*36]  lrelu(y1) of the current branch
    const long long t0 = static_cast<long long>(blockIdx.x) * TT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {
        constexpr int total = C * WX;
        for (int base = threadIdx.x; base < total; base += NW * 32 * 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                v[u] = 0.f;
                if (i < total) {
                    const int r = i / WX, c = i - r * WX;
                    const long long t = t0 - HX + c;
                    if (t >= 0 && t < a.cols) v[u] = __ldg(a.x + static_cast<long long>(r) * a.cols + t);
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                if (i < total) sxl[i] = lrelu(v[u], 0.1f);
            }
        }
    }
    __syncthreads();
    const int cob = warp * 4;          // NW * 4 == C
    float S[4][T_PER];
    bank_branch<C, NW, T_PER, MODE, 0, 3, 1, 2>(a, sxl, sy, t0, warp, lane, cob, S);
    bank_branch<C, NW, T_PER, MODE, 1, 5, 2, 6>(a, sxl, sy, t0, warp, lane, cob, S);
    bank_branch<C, NW, T_PER, MODE, 2, 7, 3, 12>(a, sxl, sy, t0, warp, lane, cob, S);
#pragma unroll
    for (int j = 0; j < T_PER; ++j) {
        const long long t = t0 + lane + 32 * j;
        if (t >= a.cols) continue;
        const bool ok = a.valid[t / a.rate] != 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) a.out[static_cast<long long>(cob + c) * a.cols + t] = ok ? S[c][j] : 0.f;
    }
}

// ---- branch-merged bank (horizontal fusion) ------------------------------------
// Kernel A computes conv1 of all three branches from one staged tile of x (read
// once instead of three times; the raw centre doubles as the residual), kernel B
// computes conv2 of all three branches one after another with the bank sum held in
// registers (S written once instead of read+written per branch). No halo recompute:
// every conv output is computed exactly once, with the unfused kernels' arithmetic.
template <int MODE, int C, int T_PER, int B, int K, int D1>
__device__ __forceinline__ void conv1_branch_out(const BankArgs & a, float * y1, const float * sx, const float * sr,
                                                 long long t0, int lane, int cob) {
    constexpr int TT = 32 * T_PER, H = 9, W = TT + 2 * H, H1 = D1 * (K / 2);
    int pos[T_PER];
#pragma unroll
    for (int j = 0; j < T_PER; ++j) pos[j] = H + lane + 32 * j - H1;
    float acc[4][T_PER];
    conv_positions<MODE, 4, T_PER, K, D1, C>(acc, sx, W, a.w1[B], a.b1[B], cob, pos);
#pragma unroll
    for (int j = 0; j < T_PER; ++j) {
        const long long t = t0 + lane + 32 * j;
        if (t >= a.cols) continue;
        const bool ok = a.valid[t / a.rate] != 0;
#pragma unroll
        for (int c = 0; c < 4; ++c)
            y1[static_cast<long long>(cob + c) * a.cols + t] = ok ? __fadd_rn(acc[c][j], sr[(cob + c) * TT + lane + 32 * j]) : 0.f;
    }
}

template <int C, int NW, int T_PER, int MODE>
__global__ void __launch_bounds__(NW * 32) bank_conv1_all_kernel(BankArgs a, float * y1a, float * y1b, float * y1c) {
    extern __shared__ float smem[];
    constexpr int TT = 32 * T_PER, H = 9, W = TT + 2 * H;
    float * sx = smem;            // [C][W]  lrelu(x), halo 9 (k7 d3)
    float * sr = smem + C * W;    // [C][TT] raw x, centre (residual)
    const long long t0 = static_cast<long long>(blockIdx.x) * TT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {
        constexpr int total = C * W;
        for (int base = threadIdx.x; base < total; base += NW * 32 * 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                v[u] = 0.f;
                if (i < total) {
                    const int r = i / W, c = i - r * W;
                    const long long t = t0 - H + c;
                    if (t >= 0 && t < a.cols) v[u] = __ldg(a.x + static_cast<long long>(r) * a.cols + t);
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                if (i < total) {
                    const int r = i / W, c = i - r * W;
                    sx[i] = lrelu(v[u], 0.1f);
                    if (c >= H && c < H + TT) sr[r * TT + (c - H)] = v[u];
                }
            }
        }
    }
    __syncthreads();
    const int cob = warp * 4;
    conv1_branch_out<MODE, C, T_PER, 0, 3, 1>(a, y1a, sx, sr, t0, lane, cob);
    conv1_branch_out<MODE, C, T_PER, 1, 5, 2>(a, y1b, sx, sr, t0, lane, cob);
    conv1_branch_out<MODE, C, T_PER, 2, 7, 3>(a, y1c, sx, sr, t0, lane, cob);
}

template <int MODE, int C, int NW, int T_PER, int B, int K, int D2>
__device__ __forceinline__ void conv2_branch_acc(const BankArgs & a, const float * y1, float * sy, float * sr,
                                                 long long t0, int lane, int cob, float (&S)[4][T_PER]) {
    constexpr int TT = 32 * T_PER, H2 = D2 * (K / 2), W = TT + 2 * H2;
    {
        constexpr int total = C * W;
        for (int base = threadIdx.x; base < total; base += NW * 32 * 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                v[u] = 0.f;
                if (i < total) {
                    const int r = i / W, c = i - r * W;
                    const long long t = t0 - H2 + c;
                    if (t >= 0 && t < a.cols) v[u] = __ldg(y1 + static_cast<long long>(r) * a.cols + t);
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                if (i < total) {
                    const int r = i / W, c = i - r * W;
                    sy[i] = lrelu(v[u], 0.1f);
                    if (c >= H2 && c < H2 + TT) sr[r * TT + (c - H2)] = v[u];
                }
            }
        }
    }
    __syncthreads();
    int pos[T_PER];
#pragma unroll
    for (int j = 0; j < T_PER; ++j) pos[j] = lane + 32 * j;
    float acc[4][T_PER];
    conv_positions<MODE, 4, T_PER, K, D2, C>(acc, sy, W, a.w2[B], a.b2[B], cob, pos);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int j = 0; j < T_PER; ++j) {
            const float y2 = __fadd_rn(acc[c][j], sr[(cob + c) * TT + lane + 32 * j]);
            if (B == 0) S[c][j] = y2;
            else if (B == 1) S[c][j] = __fadd_rn(S[c][j], y2);
            else S[c][j] = __fdiv_rn(__fadd_rn(S[c][j], y2), 3.0f);
        }
    __syncthreads();
}

template <int C, int NW, int T_PER, int MODE>
__global__ void __launch_bounds__(NW * 32) bank_conv2_all_kernel(BankArgs a, const float * y1a, const float * y1b,
                                                                  const float * y1c) {
    extern __shared__ float smem[];
    constexpr int TT = 32 * T_PER;
    float * sy = smem;                    // [C][TT + 72]
    float * sr = smem + C * (TT + 72);    // [C][TT]
    const long long t0 = static_cast<long long>(blockIdx.x) * TT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cob = warp * 4;
    float S[4][T_PER];
    conv2_branch_acc<MODE, C, NW, T_PER, 0, 3, 2>(a, y1a, sy, sr, t0, lane, cob, S);
    conv2_branch_acc<MODE, C, NW, T_PER, 1, 5, 6>(a, y1b, sy, sr, t0, lane, cob, S);
    conv2_branch_acc<MODE, C, NW, T_PER, 2, 7, 12>(a, y1c, sy, sr, t0, lane, cob, S);
#pragma unroll
    for (int j = 0; j < T_PER; ++j) {
        const long long t = t0 + lane + 32 * j;
        if (t >= a.cols) continue;
        const bool ok = a.valid[t / a.rate] != 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) a.out[static_cast<long long>(cob + c) * a.cols + t] = ok ? S[c][j] : 0.f;
    }
}

// Polyphase ConvTranspose1d (K = 2s, padding p): output j has phase q = (j+p) mod s,
// tap k1 = q reads x[t1] with t1 = (j+p) div s, tap k2 = q+s reads x[t1-1]. numpy
// adds taps in ascending k: out = (bias + g(k1)) + g(k2). Each phase is a 2-tap
// GEMM over input channels: lanes run over t1 (T_PER positions per thread), warps
// over output channels, so weights are warp-uniform (broadcast loads).
// PH phases per block: grid.z = S / PH blocks share one input tile position, so short inputs (one request at c1)
// still fill the GPU. The arithmetic per output is unchanged (bytes identical for every PH).
template <int NW, int CO_T, int T_PER, int MODE, int CIN, int S, int PH = S>
__global__ void __launch_bounds__(NW * 32) convT_kernel(ConvTArgs a) {
    extern __shared__ float sx[];    // [CIN][TT+1]: lrelu(x[t0-1 .. t0+TT-1])
    constexpr int TT = 32 * T_PER, W = TT + 1;
    const long long t0 = static_cast<long long>(blockIdx.x) * TT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {
        constexpr int total = CIN * W;
        for (int base = threadIdx.x; base < total; base += NW * 32 * 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                v[u] = 0.f;
                if (i < total) {
                    const int r = i / W, c = i - r * W;
                    const long long t = t0 - 1 + c;
                    if (t >= 0 && t < a.cols_in) v[u] = __ldg(a.x + static_cast<long long>(r) * a.cols_in + t);
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u * NW * 32;
                if (i < total) sx[i] = lrelu(v[u], 0.1f);
            }
        }
    }
    __syncthreads();
    const int cob = blockIdx.y * (NW * CO_T) + warp * CO_T;
    if (cob >= a.cout) return;
    const long long cols_out = a.cols_in * S;
    float bias[CO_T];
#pragma unroll
    for (int c = 0; c < CO_T; ++c) bias[c] = a.b[min(cob + c, a.cout - 1)];
    const int q0 = static_cast<int>(blockIdx.z) * PH;
    for (int q = q0; q < q0 + PH; ++q) {
        float g1[CO_T][T_PER], g2[CO_T][T_PER];
#pragma unroll
        for (int c = 0; c < CO_T; ++c)
#pragma unroll
            for (int j = 0; j < T_PER; ++j) { g1[c][j] = 0.f; g2[c][j] = 0.f; }
        const float * w1 = a.w + (static_cast<long long>(q) * CIN) * a.cout_pad + cob;
        const float * w2 = a.w + (static_cast<long long>(q + S) * CIN) * a.cout_pad + cob;
        const float * xs = sx + lane;
#pragma unroll 4
        for (int ci = 0; ci < CIN; ++ci) {
            float x1[T_PER], x2[T_PER], u[CO_T], v[CO_T];
#pragma unroll
            for (int j = 0; j < T_PER; ++j) { x1[j] = xs[ci * W + 32 * j + 1]; x2[j] = xs[ci * W + 32 * j]; }
            const float4 * a4 = reinterpret_cast<const float4 *>(w1 + static_cast<long long>(ci) * a.cout_pad);
            const float4 * b4 = reinterpret_cast<const float4 *>(w2 + static_cast<long long>(ci) * a.cout_pad);
#pragma unroll
            for (int qq = 0; qq < CO_T / 4; ++qq) {
                const float4 uu = __ldg(a4 + qq), vv = __ldg(b4 + qq);
                u[4 * qq] = uu.x; u[4 * qq + 1] = uu.y; u[4 * qq + 2] = uu.z; u[4 * qq + 3] = uu.w;
                v[4 * qq] = vv.x; v[4 * qq + 1] = vv.y; v[4 * qq + 2] = vv.z; v[4 * qq + 3] = vv.w;
            }
#pragma unroll
            for (int c = 0; c < CO_T; ++c)
#pragma unroll
                for (int j = 0; j < T_PER; ++j) {
                    if (MODE == MODE_FAST) {
                        g1[c][j] = __fmaf_rn(u[c], x1[j], g1[c][j]);
                        g2[c][j] = __fmaf_rn(v[c], x2[j], g2[c][j]);
                    } else {
                        g1[c][j] = __fadd_rn(g1[c][j], __fmul_rn(u[c], x1[j]));
                        g2[c][j] = __fadd_rn(g2[c][j], __fmul_rn(v[c], x2[j]));
                    }
                }
        }
#pragma unroll
        for (int j = 0; j < T_PER; ++j) {
            const long long jo = (t0 + lane + 32 * j) * S + q - a.p;
            if (jo < 0 || jo >= cols_out) continue;
            const bool ok = a.valid[jo / a.rate_out] != 0;
#pragma unroll
            for (int c = 0; c < CO_T; ++c) {
                const int co = cob + c;
                if (co >= a.cout) continue;
                const float val = __fadd_rn(__fadd_rn(bias[c], g1[c][j]), g2[c][j]);
                a.y[static_cast<long long>(co) * cols_out + jo] = ok ? val : 0.f;
            }
        }
    }
}

// Single-output-channel conv: decoder.post (24->1, k7, lrelu 0.01 input, exact
// numpy order) -> tanh -> clip -> PCM16, or duration.output (64->1, 1x1, FMA
// inner product then + bias).
template <bool POST>
__global__ void conv_out1_kernel(const float * x, int cin, long long cols, const float * w /*[K][cin]*/,
                                 float bias, int K, float * out_f, int16_t * out_pcm) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= cols) return;
    float acc;
    if (POST) {
        acc = bias;
        const int H = K / 2;
        for (int k = 0; k < K; ++k) {
            const long long tt = t + k - H;
            float g = 0.f;
            for (int ci = 0; ci < cin; ++ci) {
                float v = (tt >= 0 && tt < cols) ? x[static_cast<long long>(ci) * cols + tt] : 0.f;
                v = lrelu(v, 0.01f);
                g = __fadd_rn(g, __fmul_rn(w[k * cin + ci], v));
            }
            acc = __fadd_rn(acc, g);
        }
        float y = tanhf(acc);
        y = fminf(fmaxf(y, -1.f), 1.f);
        float s = rintf(__fmul_rn(y, 32768.f));
        s = fminf(fmaxf(s, -32768.f), 32767.f);
        out_pcm[t] = static_cast<int16_t>(s);
        if (out_f) out_f[t] = y;
    } else {
        float g = 0.f;
        for (int ci = 0; ci < cin; ++ci) g = __fmaf_rn(w[ci], x[static_cast<long long>(ci) * cols + t], g);
        out_f[t] = __fadd_rn(g, bias);
    }
}

// rows [0, 64): embedding (or token context gathered by frame map), rows [64, 64+nf): host features.
__global__ void assemble_kernel(const int32_t * src_index, const float * table, int table_stride_rows,
                                bool table_is_embedding, int hidden, const float * feats, int nf,
                                long long cols, float * out) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= cols) return;
    const int s = src_index[t];
    for (int c = 0; c < hidden; ++c) {
        float v = 0.f;
        if (s >= 0) v = table_is_embedding ? table[static_cast<long long>(s) * hidden + c]
                                           : table[static_cast<long long>(c) * table_stride_rows + s];
        out[static_cast<long long>(c) * cols + t] = v;
    }
    for (int f = 0; f < nf; ++f) out[static_cast<long long>(hidden + f) * cols + t] = feats[static_cast<long long>(f) * cols + t];
}

struct DevConv {
    float * w = nullptr;   // [K][cin][cout_pad]
    float * b = nullptr;
    int cin = 0, cout = 0, cout_pad = 0, K = 0;
    float scale = 0.f;     // residual block scale (silu blocks)
    std::vector<float> host_w;   // [K][cin] for cout==1 convs
    float host_bias = 0.f;
};

// numpy linspace(0, 1, n, float64) -> float32
void linspace01(float * dst, int64_t n) {
    if (n <= 0) return;
    if (n == 1) { dst[0] = 0.f; return; }
    const double step = 1.0 / static_cast<double>(n - 1);
    for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<float>(static_cast<double>(i) * step + 0.0);
    dst[n - 1] = 1.0f;
}

}  // namespace

struct Engine::Impl {
    EngineOptions opt;
    bool specialize = true;
    int variant = 0;
    int merged_banks = 0;  // SANO_MERGED_BANKS: 0 off (default: v1 measured slower), 1 on (res1 T_PER=2), 2 res1 T_PER=4
    int fused_banks = 0;   // SANO_FUSED_BANKS: 0 off (default: v1 fused is slower), 1 res1+res2, 2 T_PER=2, 3 res2 only
    int ct_variant = 2;   // screened best: 4 co x 2 t per thread
    int ct_split = 1;     // SANO_CT_SPLIT: split ConvT phases over grid.z for short inputs (updated; 0 = off)
    int small_tiles = 1;  // SANO_SMALL_TILES: smaller conv tiles when the grid would leave SMs idle (updated)
    static constexpr long long kSMs = 28;   // RTX 3060 (GA106); only a grid-size heuristic, never correctness
    int pre_variant = 0;
    const Pack * pack = nullptr;
    cudaStream_t stream{};
    int max_dynamic_shared = 0;
    std::unordered_set<const void *> configured_kernels;
    std::map<std::string, DevConv> convs;
    float * emb_dur = nullptr;
    float * emb_ac = nullptr;
    int hidden = 64, dur_vocab = 129, ac_vocab = 145, dur_depth = 3, ac_depth = 4, ac_tdepth = 3;
    int max_tokens = 265, max_dur = 80;
    float length_scale = 1.08f;
    // token-level buffers
    int64_t tok_cap = 0;
    float *t0 = nullptr, *t1 = nullptr, *t2 = nullptr, *tctx = nullptr, *tfeat = nullptr, *logdur = nullptr;
    int32_t * tidx = nullptr;
    uint8_t * tvalid = nullptr;
    // frame/audio-level buffers
    float * B[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    float * ffeat = nullptr;
    int32_t * fmap = nullptr;
    uint8_t * fvalid = nullptr;
    int16_t * pcm = nullptr;
    int16_t * pcm_host = nullptr;
    float * logdur_host = nullptr;
    StageTimes times;

    DevConv upload(const std::string & name, bool transpose_conv, float scale = 0.f) {
        const Tensor & w = pack->at(name + ".weight");
        const Tensor & b = pack->at(name + ".bias");
        DevConv d;
        if (transpose_conv) {   // [cin][cout][K]
            d.cin = static_cast<int>(w.shape[0]); d.cout = static_cast<int>(w.shape[1]); d.K = static_cast<int>(w.shape[2]);
        } else {                // [cout][cin][K]
            d.cout = static_cast<int>(w.shape[0]); d.cin = static_cast<int>(w.shape[1]); d.K = static_cast<int>(w.shape[2]);
        }
        d.cout_pad = (d.cout + 7) / 8 * 8;
        std::vector<float> wt(static_cast<size_t>(d.K) * d.cin * d.cout_pad, 0.f);
        for (int co = 0; co < d.cout; ++co)
            for (int ci = 0; ci < d.cin; ++ci)
                for (int k = 0; k < d.K; ++k) {
                    const float v = transpose_conv ? w.data[(static_cast<size_t>(ci) * d.cout + co) * d.K + k]
                                                   : w.data[(static_cast<size_t>(co) * d.cin + ci) * d.K + k];
                    wt[(static_cast<size_t>(k) * d.cin + ci) * d.cout_pad + co] = v;
                }
        if (d.cout == 1) {
            d.host_w.resize(static_cast<size_t>(d.K) * d.cin);
            for (int k = 0; k < d.K; ++k)
                for (int ci = 0; ci < d.cin; ++ci) d.host_w[k * d.cin + ci] = w.data[static_cast<size_t>(ci) * d.K + k];
            d.host_bias = b.data[0];
        }
        CK(cudaMalloc(&d.w, wt.size() * 4));
        CK(cudaMemcpy(d.w, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d.b, d.cout_pad * 4));
        std::vector<float> bb(d.cout_pad, 0.f);
        std::copy(b.data.begin(), b.data.end(), bb.begin());
        CK(cudaMemcpy(d.b, bb.data(), d.cout_pad * 4, cudaMemcpyHostToDevice));
        if (d.cout == 1) {   // keep [K][cin] for the single-channel kernel
            CK(cudaFree(d.w));
            CK(cudaMalloc(&d.w, d.host_w.size() * 4));
            CK(cudaMemcpy(d.w, d.host_w.data(), d.host_w.size() * 4, cudaMemcpyHostToDevice));
        }
        d.scale = scale;
        convs[name] = d;
        return d;
    }

    void configure_shared_memory(const void * kernel) {
        if (configured_kernels.find(kernel) != configured_kernels.end()) return;
        CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_shared));
        configured_kernels.insert(kernel);
    }

    template <int NW, int CO_T, int T_PER, int MODE, int PRE, int EPI, int CIN = 0, int KK = 0, int DIL = 0>
    void launch_t(const ConvArgs & a) {
        constexpr int TT = 32 * T_PER;
        const int H = a.dil * (a.K / 2);
        const size_t smem = static_cast<size_t>(a.cin) * (TT + 2 * H) * sizeof(float);
        auto kern = conv1d_kernel<NW, CO_T, T_PER, MODE, PRE, EPI, CIN, KK, DIL>;
        configure_shared_memory(reinterpret_cast<const void *>(kern));
        dim3 grid(static_cast<unsigned>((a.cols + TT - 1) / TT), static_cast<unsigned>((a.cout + NW * CO_T - 1) / (NW * CO_T)));
        kern<<<grid, NW * 32, smem, stream>>>(a);
        CK(cudaGetLastError());
    }

    // Residual-bank convs with compile-time shape. conv1 (EPI_RES) and conv2
    // (bank epilogue fixed by the branch: k3 first, k5 mid, k7 last).
    template <int MODE, int C, int NW, int CO_T, int T_PER>
    bool bank_c(const ConvArgs & a, int epi) {
        const int K = a.K, d = a.dil;
#define SANO_BK(KV, DV, E) if (K == KV && d == DV && epi == E) { launch_t<NW, CO_T, T_PER, MODE, PRE_LRELU, E, C, KV, DV>(a); return true; }
        SANO_BK(3, 1, EPI_RES) SANO_BK(5, 2, EPI_RES) SANO_BK(7, 3, EPI_RES)
        SANO_BK(3, 2, EPI_BANK_FIRST) SANO_BK(5, 6, EPI_BANK_MID) SANO_BK(7, 12, EPI_BANK_LAST)
#undef SANO_BK
        return false;
    }
    template <int MODE>
    bool special(const ConvArgs & a, int pre, int epi) {
        if (pre == PRE_LRELU && a.cin == a.cout) {
            // tile variants (SANO_TILE_VARIANT) for screening; 0 is the default
            if (variant == 1) {
                if (a.cout == 24) return bank_c<MODE, 24, 3, 8, 8>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 6, 8, 8>(a, epi);
            } else if (variant == 2) {
                if (a.cout == 24) return bank_c<MODE, 24, 6, 4, 8>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 12, 4, 8>(a, epi);
            } else if (variant == 3) {
                if (a.cout == 24) return bank_c<MODE, 24, 3, 8, 2>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 6, 8, 2>(a, epi);
            } else if (variant == 7) {
                if (a.cout == 24) return bank_c<MODE, 24, 3, 8, 4>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 6, 8, 4>(a, epi);
                if (a.cout == 96) return bank_c<MODE, 96, 12, 8, 2>(a, epi);
            } else if (variant == 4) {
                if (a.cout == 24) return bank_c<MODE, 24, 6, 4, 4>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 12, 4, 4>(a, epi);
                if (a.cout == 96) return bank_c<MODE, 96, 24, 4, 2>(a, epi);
            } else if (variant == 5) {
                if (a.cout == 24) return bank_c<MODE, 24, 6, 4, 8>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 12, 4, 8>(a, epi);
                if (a.cout == 96) return bank_c<MODE, 96, 24, 4, 2>(a, epi);
            } else if (variant == 6) {
                if (a.cout == 24) return bank_c<MODE, 24, 6, 4, 2>(a, epi);
                if (a.cout == 48) return bank_c<MODE, 48, 12, 4, 2>(a, epi);
                if (a.cout == 96) return bank_c<MODE, 96, 24, 4, 1>(a, epi);
            }
            // default = screened best (v4: 4 channels x 4 positions per thread, 2x the warps)
            if (a.cout == 24) return bank_c<MODE, 24, 6, 4, 4>(a, epi);
            if (a.cout == 48) return bank_c<MODE, 48, 12, 4, 4>(a, epi);
            if (a.cout == 96) return bank_c<MODE, 96, 24, 4, 2>(a, epi);
        }
        if (pre == PRE_NONE && epi == EPI_PLAIN && a.cin == 192 && a.cout == 192 && a.K == 7 && a.dil == 1) {
            if (pre_variant == 1) { launch_t<16, 4, 2, MODE, PRE_NONE, EPI_PLAIN, 192, 7, 1>(a); return true; }
            if (pre_variant == 2) { launch_t<16, 4, 1, MODE, PRE_NONE, EPI_PLAIN, 192, 7, 1>(a); return true; }
            if (pre_variant == 3) { launch_t<8, 8, 2, MODE, PRE_NONE, EPI_PLAIN, 192, 7, 1>(a); return true; }
        }
        if (pre == PRE_NONE && a.cin == 64 && a.cout == 64 && a.K == 5 && a.dil == 1) {
            const bool small = small_tiles && (a.cols + 63) / 64 < 2 * kSMs;   // see launch_m
            if (epi == EPI_SILU) {
                if (small) launch_t<2, 8, 1, MODE, PRE_NONE, EPI_SILU, 64, 5, 1>(a);
                else launch_t<8, 8, 2, MODE, PRE_NONE, EPI_SILU, 64, 5, 1>(a);
                return true;
            }
            if (epi == EPI_RES_SCALED) {
                if (small) launch_t<2, 8, 1, MODE, PRE_NONE, EPI_RES_SCALED, 64, 5, 1>(a);
                else launch_t<8, 8, 2, MODE, PRE_NONE, EPI_RES_SCALED, 64, 5, 1>(a);
                return true;
            }
        }
        return false;
    }

    // Shape-class dispatch: (cout) picks the tile; mode/pre/epi are template params.
    template <int MODE, int PRE, int EPI>
    void launch_m(const ConvArgs & a, int tile) {
        // Short sequences (token/frame stages of one or a few requests): 2 warps x 8 channels x 32 positions per
        // block, so a 64-channel conv over ~600 frames launches ~80 blocks instead of ~10. Same per-output
        // arithmetic, so the bytes do not change.
        if (small_tiles && (tile == 0 || tile == 1)) {
            const long long big = (a.cols + 32 * (tile == 0 ? 2 : 1) - 1) / (32 * (tile == 0 ? 2 : 1)) *
                                  ((a.cout + 63) / 64);
            if (big < 2 * kSMs) { launch_t<2, 8, 1, MODE, PRE, EPI>(a); return; }
        }
        switch (tile) {
            case 0: launch_t<8, 8, 2, MODE, PRE, EPI>(a); break;    // 64-ch token/frame stages
            case 1: launch_t<8, 8, 1, MODE, PRE, EPI>(a); break;    // 192-ch (pre, latent)
            case 2: launch_t<12, 8, 2, MODE, PRE, EPI>(a); break;   // 96-ch res0
            case 3: launch_t<6, 8, 4, MODE, PRE, EPI>(a); break;    // 48-ch res1
            case 4: launch_t<3, 8, 4, MODE, PRE, EPI>(a); break;    // 24-ch res2
            default: throw std::runtime_error("bad tile");
        }
    }
    static int tile_for(int cout) {
        switch (cout) {
            case 64: return 0;
            case 192: return 1;
            case 96: return 2;
            case 48: return 3;
            case 24: return 4;
        }
        throw std::runtime_error("no tile for cout " + std::to_string(cout));
    }

    // mode: for K==1 always EXACT_FMA (BLAS sgemm order: inner product then + bias).
    void conv(const DevConv & c, int dil, const float * x, float * y, const float * res, float * sum,
              long long cols, int rate, const uint8_t * valid, int pre, int epi) {
        ConvArgs a{x, c.cin, y, c.cout, c.cout_pad, res, sum, c.w, c.b, c.K, dil, cols, rate, valid, c.scale};
        const int tile = tile_for(c.cout);
        const bool exact = opt.arith == Arith::kExact;
        if (c.K == 1) {
            if (pre != PRE_NONE || epi != EPI_PLAIN) throw std::runtime_error("1x1 conv: unsupported epilogue");
            launch_m<MODE_EXACT_FMA, PRE_NONE, EPI_PLAIN>(a, tile);
            return;
        }
#define SANO_DISPATCH(M)                                                                       \
    if (pre == PRE_NONE && epi == EPI_PLAIN) launch_m<M, PRE_NONE, EPI_PLAIN>(a, tile);        \
    else if (pre == PRE_NONE && epi == EPI_SILU) launch_m<M, PRE_NONE, EPI_SILU>(a, tile);     \
    else if (pre == PRE_NONE && epi == EPI_RES_SCALED) launch_m<M, PRE_NONE, EPI_RES_SCALED>(a, tile); \
    else if (pre == PRE_LRELU && epi == EPI_RES) launch_m<M, PRE_LRELU, EPI_RES>(a, tile);     \
    else if (pre == PRE_LRELU && epi == EPI_BANK_FIRST) launch_m<M, PRE_LRELU, EPI_BANK_FIRST>(a, tile); \
    else if (pre == PRE_LRELU && epi == EPI_BANK_MID) launch_m<M, PRE_LRELU, EPI_BANK_MID>(a, tile); \
    else if (pre == PRE_LRELU && epi == EPI_BANK_LAST) launch_m<M, PRE_LRELU, EPI_BANK_LAST>(a, tile); \
    else throw std::runtime_error("unsupported conv variant");
        if (specialize) {
            if (exact ? special<MODE_EXACT_MULADD>(a, pre, epi) : special<MODE_FAST>(a, pre, epi)) return;
        }
        if (exact) { SANO_DISPATCH(MODE_EXACT_MULADD) } else { SANO_DISPATCH(MODE_FAST) }
#undef SANO_DISPATCH
    }

    template <int NW, int CO_T, int T_PER, int CIN, int S, int PH>
    void convT_launch(const ConvTArgs & a) {
        constexpr int TT = 32 * T_PER;
        const size_t smem = static_cast<size_t>(CIN) * (TT + 1) * sizeof(float);
        dim3 grid(static_cast<unsigned>((a.cols_in + 1 + TT - 1) / TT),   // t1 runs to cols_in inclusive
                  static_cast<unsigned>((a.cout + NW * CO_T - 1) / (NW * CO_T)), static_cast<unsigned>(S / PH));
        auto k = opt.arith == Arith::kExact
            ? convT_kernel<NW, CO_T, T_PER, MODE_EXACT_MULADD, CIN, S, PH>
            : convT_kernel<NW, CO_T, T_PER, MODE_FAST, CIN, S, PH>;
        configure_shared_memory(reinterpret_cast<const void *>(k));
        k<<<grid, NW * 32, smem, stream>>>(a);
        CK(cudaGetLastError());
    }
    // Phase split by size: when the time grid alone would leave SMs idle (short inputs: one request at c1), each
    // block computes S/4 or 1 phases; long inputs keep all phases per block (one input tile load per phase set).
    template <int NW, int CO_T, int T_PER, int CIN, int S>
    void convT_t(const ConvTArgs & a) {
        constexpr int TT = 32 * T_PER;
        const long long tblocks = (a.cols_in + 1 + TT - 1) / TT * ((a.cout + NW * CO_T - 1) / (NW * CO_T));
        if (ct_split && tblocks < 4 * kSMs) {
            if (tblocks * S < 8 * kSMs || S < 8) convT_launch<NW, CO_T, T_PER, CIN, S, 1>(a);
            else convT_launch<NW, CO_T, T_PER, CIN, S, S / 4>(a);
        } else {
            convT_launch<NW, CO_T, T_PER, CIN, S, S>(a);
        }
    }

    void convT(const DevConv & c, int s, int p, const float * x, float * y, long long cols_in, int rate_out,
               const uint8_t * valid) {
        ConvTArgs a{x, y, c.w, c.b, c.cin, c.cout, c.cout_pad, s, p, cols_in, rate_out, valid};
        if (ct_variant == 1) {   // 4 channels per thread, 2x the warps (as the bank winner)
            if (c.cin == 192 && c.cout == 96 && s == 8) return convT_t<24, 4, 2, 192, 8>(a);
            if (c.cin == 96 && c.cout == 48 && s == 8) return convT_t<12, 4, 4, 96, 8>(a);
            if (c.cin == 48 && c.cout == 24 && s == 4) return convT_t<6, 4, 4, 48, 4>(a);
        } else if (ct_variant == 2) {
            if (c.cin == 192 && c.cout == 96 && s == 8) return convT_t<24, 4, 1, 192, 8>(a);
            if (c.cin == 96 && c.cout == 48 && s == 8) return convT_t<12, 4, 2, 96, 8>(a);
            if (c.cin == 48 && c.cout == 24 && s == 4) return convT_t<6, 4, 2, 48, 4>(a);
        }
        if (c.cin == 192 && c.cout == 96 && s == 8) convT_t<12, 8, 2, 192, 8>(a);
        else if (c.cin == 96 && c.cout == 48 && s == 8) convT_t<6, 8, 4, 96, 8>(a);
        else if (c.cin == 48 && c.cout == 24 && s == 4) convT_t<3, 8, 4, 48, 4>(a);
        else throw std::runtime_error("convT shape not compiled");
    }

    template <int C, int NW, int T_PER>
    bool bank_fused_t(const BankArgs & a) {
        constexpr int TT = 32 * T_PER;
        constexpr size_t smem = static_cast<size_t>(C) * ((TT + 90) + (TT + 72)) * sizeof(float);
        if (smem > static_cast<size_t>(max_dynamic_shared)) return false;
        dim3 grid(static_cast<unsigned>((a.cols + TT - 1) / TT));
        auto k = opt.arith == Arith::kExact
            ? bank_fused_kernel<C, NW, T_PER, MODE_EXACT_MULADD>
            : bank_fused_kernel<C, NW, T_PER, MODE_FAST>;
        configure_shared_memory(reinterpret_cast<const void *>(k));
        k<<<grid, NW * 32, smem, stream>>>(a);
        CK(cudaGetLastError());
        return true;
    }

    // returns false if this bank shape has no fused kernel (caller falls back)
    bool bank_fused(int stage, const float * x, float * out, long long cols, int rate, const uint8_t * valid) {
        if (fused_banks == 0) return false;
        BankArgs a{};
        a.x = x; a.out = out; a.cols = cols; a.rate = rate; a.valid = valid;
        for (int b = 0; b < 3; ++b) {
            const std::string p = "decoder.res" + std::to_string(stage) + ".0.blocks." + std::to_string(b);
            const DevConv & c1 = convs.at(p + ".conv1");
            const DevConv & c2 = convs.at(p + ".conv2");
            if (c1.cout != c1.cout_pad) return false;
            a.w1[b] = c1.w; a.b1[b] = c1.b; a.w2[b] = c2.w; a.b2[b] = c2.b;
        }
        const int C = convs.at("decoder.res" + std::to_string(stage) + ".0.blocks.0.conv1").cout;
        if (C == 24) return fused_banks == 2 ? bank_fused_t<24, 6, 2>(a) : bank_fused_t<24, 6, 4>(a);
        if (C == 48 && (fused_banks == 1 || fused_banks == 2)) return bank_fused_t<48, 12, 4>(a);
        return false;
    }

    template <int C, int NW, int T_PER>
    void bank_merged_t(const BankArgs & a, float * y1a, float * y1b, float * y1c) {
        constexpr int TT = 32 * T_PER;
        const size_t smemA = static_cast<size_t>(C) * ((TT + 18) + TT) * sizeof(float);
        const size_t smemB = static_cast<size_t>(C) * ((TT + 72) + TT) * sizeof(float);
        dim3 grid(static_cast<unsigned>((a.cols + TT - 1) / TT));
        const bool exact = opt.arith == Arith::kExact;
        auto ka = exact ? bank_conv1_all_kernel<C, NW, T_PER, MODE_EXACT_MULADD>
                        : bank_conv1_all_kernel<C, NW, T_PER, MODE_FAST>;
        auto kb = exact ? bank_conv2_all_kernel<C, NW, T_PER, MODE_EXACT_MULADD>
                        : bank_conv2_all_kernel<C, NW, T_PER, MODE_FAST>;
        configure_shared_memory(reinterpret_cast<const void *>(ka));
        configure_shared_memory(reinterpret_cast<const void *>(kb));
        ka<<<grid, NW * 32, smemA, stream>>>(a, y1a, y1b, y1c);
        CK(cudaGetLastError());
        kb<<<grid, NW * 32, smemB, stream>>>(a, y1a, y1b, y1c);
        CK(cudaGetLastError());
    }

    // Branch-merged bank: x -> (y1 x3) -> S. Needs three scratch buffers besides x and out.
    bool bank_merged(int stage, const float * x, float * out, float * y1a, float * y1b, float * y1c,
                     long long cols, int rate, const uint8_t * valid) {
        if (merged_banks == 0) return false;
        BankArgs a{};
        a.x = x; a.out = out; a.cols = cols; a.rate = rate; a.valid = valid;
        int C = 0;
        for (int b = 0; b < 3; ++b) {
            const std::string p = "decoder.res" + std::to_string(stage) + ".0.blocks." + std::to_string(b);
            const DevConv & c1 = convs.at(p + ".conv1");
            const DevConv & c2 = convs.at(p + ".conv2");
            if (c1.cout != c1.cout_pad) return false;
            a.w1[b] = c1.w; a.b1[b] = c1.b; a.w2[b] = c2.w; a.b2[b] = c2.b;
            C = c1.cout;
        }
        if (C == 24) { bank_merged_t<24, 6, 4>(a, y1a, y1b, y1c); return true; }
        if (C == 48) {
            if (merged_banks == 2) bank_merged_t<48, 12, 4>(a, y1a, y1b, y1c);
            else bank_merged_t<48, 12, 2>(a, y1a, y1b, y1c);
            return true;
        }
        if (C == 96 && merged_banks >= 1) { bank_merged_t<96, 24, 1>(a, y1a, y1b, y1c); return true; }
        return false;
    }

    void residual_stack(const std::string & prefix, int depth, float *& x, float *& tmp, float *& spare,
                        long long cols, const uint8_t * valid) {
        for (int i = 0; i < depth; ++i) {
            const std::string p = prefix + std::to_string(i);
            conv(convs.at(p + ".net.0"), 1, x, tmp, nullptr, nullptr, cols, 1, valid, PRE_NONE, EPI_SILU);
            conv(convs.at(p + ".net.2"), 1, tmp, spare, x, nullptr, cols, 1, valid, PRE_NONE, EPI_RES_SCALED);
            std::swap(x, spare);
        }
    }

    void ensure_tokens(int64_t cols) {
        if (cols <= tok_cap) return;
        for (float ** p : {&t0, &t1, &t2, &tctx, &tfeat, &logdur}) if (*p) CK(cudaFree(*p));
        if (tidx) CK(cudaFree(tidx));
        if (tvalid) CK(cudaFree(tvalid));
        if (logdur_host) CK(cudaFreeHost(logdur_host));
        tok_cap = std::max<int64_t>(cols, 8192);
        for (float ** p : {&t0, &t1, &t2, &tctx}) CK(cudaMalloc(p, tok_cap * 67 * 4));
        CK(cudaMalloc(&tfeat, tok_cap * 3 * 4));
        CK(cudaMalloc(&logdur, tok_cap * 4));
        CK(cudaMalloc(&tidx, tok_cap * 4));
        CK(cudaMalloc(&tvalid, tok_cap));
        CK(cudaMallocHost(&logdur_host, tok_cap * 4));
    }
};

Engine::Engine(const Pack & pack, EngineOptions options) : impl_(std::make_unique<Impl>()) {
    auto & m = *impl_;
    m.opt = options;
    m.pack = &pack;
    if (const char * e = std::getenv("SANO_GENERIC_KERNELS")) m.specialize = std::string(e) != "1";
    if (const char * e = std::getenv("SANO_TILE_VARIANT")) m.variant = std::atoi(e);
    if (const char * e = std::getenv("SANO_CT_VARIANT")) m.ct_variant = std::atoi(e);
    if (const char * e = std::getenv("SANO_CT_SPLIT")) m.ct_split = std::atoi(e);
    if (const char * e = std::getenv("SANO_SMALL_TILES")) m.small_tiles = std::atoi(e);
    if (const char * e = std::getenv("SANO_FUSED_BANKS")) m.fused_banks = std::atoi(e);
    if (const char * e = std::getenv("SANO_MERGED_BANKS")) m.merged_banks = std::atoi(e);
    if (const char * e = std::getenv("SANO_PRE_VARIANT")) m.pre_variant = std::atoi(e);
    CK(cudaSetDevice(options.device));
    CK(cudaDeviceGetAttribute(&m.max_dynamic_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, options.device));
    m.max_dynamic_shared = std::min(m.max_dynamic_shared, 99 * 1024);
    CK(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking));
    m.hidden = static_cast<int>(pack.cfg_i("acoustic_hidden"));
    m.dur_vocab = static_cast<int>(pack.cfg_i("duration_vocab"));
    m.ac_vocab = static_cast<int>(pack.cfg_i("acoustic_vocab"));
    m.dur_depth = static_cast<int>(pack.cfg_i("duration_depth"));
    m.ac_depth = static_cast<int>(pack.cfg_i("acoustic_depth"));
    m.ac_tdepth = static_cast<int>(pack.cfg_i("acoustic_token_depth"));
    m.max_tokens = static_cast<int>(pack.cfg_i("duration_max_tokens"));
    m.max_dur = static_cast<int>(pack.cfg_i("duration_max_frames"));
    m.length_scale = static_cast<float>(pack.cfg_d("duration_length_scale"));
    if (m.hidden != 64 || pack.cfg_i("duration_hidden") != 64) throw std::runtime_error("sano: hidden must be 64");
    auto scale_of = [&](const std::string & n) { return pack.at(n + ".scale").data.at(0); };
    m.upload("duration.input_proj", false);
    for (int i = 0; i < m.dur_depth; ++i) {
        const std::string p = "duration.blocks." + std::to_string(i);
        m.upload(p + ".net.0", false);
        m.upload(p + ".net.2", false, scale_of(p));
    }
    m.upload("duration.output", false);
    m.upload("acoustic.token_input_proj", false);
    for (int i = 0; i < m.ac_tdepth; ++i) {
        const std::string p = "acoustic.token_blocks." + std::to_string(i);
        m.upload(p + ".net.0", false);
        m.upload(p + ".net.2", false, scale_of(p));
    }
    m.upload("acoustic.frame_input_proj", false);
    for (int i = 0; i < m.ac_depth; ++i) {
        const std::string p = "acoustic.frame_blocks." + std::to_string(i);
        m.upload(p + ".net.0", false);
        m.upload(p + ".net.2", false, scale_of(p));
    }
    m.upload("acoustic.output", false);
    m.upload("decoder.pre", false);
    for (int s = 0; s < 3; ++s) {
        m.upload("decoder.up" + std::to_string(s), true);
        for (int b = 0; b < 3; ++b) {
            const std::string p = "decoder.res" + std::to_string(s) + ".0.blocks." + std::to_string(b);
            m.upload(p + ".conv1", false);
            m.upload(p + ".conv2", false);
        }
    }
    m.upload("decoder.post", false);
    const std::pair<const char *, float **> embeds[2] = {{"duration.embedding.weight", &m.emb_dur},
                                                          {"acoustic.embedding.weight", &m.emb_ac}};
    for (const auto & [name, dst] : embeds) {
        const Tensor & t = pack.at(name);
        CK(cudaMalloc(dst, t.data.size() * 4));
        CK(cudaMemcpy(*dst, t.data.data(), t.data.size() * 4, cudaMemcpyHostToDevice));
    }
    const int64_t F = options.max_frames + kGapFrames + 64;
    // 4 activation buffers; a 5th only when the (experimental) branch-merged banks are enabled.
    for (int i = 0; i < (m.merged_banks ? 5 : 4); ++i) CK(cudaMalloc(&m.B[i], F * 6144 * sizeof(float)));
    CK(cudaMalloc(&m.ffeat, F * 3 * 4));
    CK(cudaMalloc(&m.fmap, F * 4));
    CK(cudaMalloc(&m.fvalid, F));
    CK(cudaMalloc(&m.pcm, F * 256 * 2));
    CK(cudaMallocHost(&m.pcm_host, F * 256 * 2));
    m.ensure_tokens(8192);
}

Engine::~Engine() {
    auto & m = *impl_;
    for (auto & [n, c] : m.convs) { cudaFree(c.w); cudaFree(c.b); }
    for (float * p : {m.emb_dur, m.emb_ac, m.t0, m.t1, m.t2, m.tctx, m.tfeat, m.logdur, m.ffeat, m.B[0], m.B[1], m.B[2], m.B[3], m.B[4]})
        if (p) cudaFree(p);
    for (void * p : {static_cast<void *>(m.tidx), static_cast<void *>(m.tvalid), static_cast<void *>(m.fmap),
                     static_cast<void *>(m.fvalid), static_cast<void *>(m.pcm)})
        if (p) cudaFree(p);
    if (m.pcm_host) cudaFreeHost(m.pcm_host);
    if (m.logdur_host) cudaFreeHost(m.logdur_host);
    cudaStreamDestroy(m.stream);
}

StageTimes Engine::last_times() const { return impl_->times; }
const EngineOptions & Engine::options() const { return impl_->opt; }

std::vector<Result> Engine::synthesize(const std::vector<const std::vector<int32_t> *> & batch) {
    return synthesize(batch, {});
}

std::vector<Result> Engine::synthesize(const std::vector<const std::vector<int32_t> *> & batch,
                                       const std::vector<Window> & windows) {
    auto & m = *impl_;
    if (!windows.empty() && windows.size() != batch.size()) throw std::runtime_error("sano: windows size mismatch");
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();
    const int R = static_cast<int>(batch.size());
    std::vector<Result> results(R);
    if (R == 0) return results;
    // ---- token layout -------------------------------------------------------
    std::vector<int64_t> tok_off(R);
    int64_t tcols = kGapTokens;
    for (int r = 0; r < R; ++r) {
        const auto n = static_cast<int64_t>(batch[r]->size());
        // Reference mode renders texts past the trained limit single-pass like the numpy reference
        // (length hint > 1); the plugin splits anything longer than kMaxPassTokens before the engine.
        if (n < 1 || n > kMaxPassTokens) throw std::runtime_error("token count out of range");
        tok_off[r] = tcols;
        tcols += n + kGapTokens;
    }
    tcols = (tcols + 63) / 64 * 64;
    m.ensure_tokens(tcols);
    std::vector<int32_t> idx(tcols, -1);
    std::vector<float> feat(3 * tcols, 0.f);
    std::vector<uint8_t> valid(tcols, 0);
    for (int r = 0; r < R; ++r) {
        const auto & ids = *batch[r];
        const int64_t n = static_cast<int64_t>(ids.size());
        const float hint = static_cast<float>(std::log1p(static_cast<double>(n)) / std::log1p(static_cast<double>(m.max_tokens)));
        linspace01(&feat[tok_off[r]], n);
        for (int64_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            idx[tok_off[r] + i] = (id < 0 || id >= m.dur_vocab) ? (59 < m.dur_vocab ? 59 : 0) : id;
            feat[tcols + tok_off[r] + i] = hint;
            feat[2 * tcols + tok_off[r] + i] = 1.0f;
            valid[tok_off[r] + i] = 1;
        }
    }
    CK(cudaMemcpyAsync(m.tidx, idx.data(), tcols * 4, cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.tfeat, feat.data(), 3 * tcols * 4, cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.tvalid, valid.data(), tcols, cudaMemcpyHostToDevice, m.stream));
    // ---- duration stage (GPU) -------------------------------------------------
    {
        const unsigned g = static_cast<unsigned>((tcols + 127) / 128);
        assemble_kernel<<<g, 128, 0, m.stream>>>(m.tidx, m.emb_dur, 0, true, 64, m.tfeat, 3, tcols, m.t0);
        CK(cudaGetLastError());
        float *x = m.t1, *tmp = m.t2, *spare = m.tctx;
        m.conv(m.convs.at("duration.input_proj"), 1, m.t0, x, nullptr, nullptr, tcols, 1, m.tvalid, PRE_NONE, EPI_PLAIN);
        m.residual_stack("duration.blocks.", m.dur_depth, x, tmp, spare, tcols, m.tvalid);
        const DevConv & o = m.convs.at("duration.output");
        conv_out1_kernel<false><<<g, 128, 0, m.stream>>>(x, 64, tcols, o.w, o.host_bias, 1, m.logdur, nullptr);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(m.logdur_host, m.logdur, tcols * 4, cudaMemcpyDeviceToHost, m.stream));
        CK(cudaStreamSynchronize(m.stream));
    }
    const auto t_dur = clk::now();
    // ---- durations (host, numpy float32 semantics) ---------------------------
    std::vector<int64_t> frames(R, 0);
    for (int r = 0; r < R; ++r) {
        const int64_t n = static_cast<int64_t>(batch[r]->size());
        auto & d = results[r].durations;
        d.resize(n);
        for (int64_t i = 0; i < n; ++i) {
            float v = std::exp(m.logdur_host[tok_off[r] + i]);   // float32 exp
            if (!std::isfinite(v)) throw std::runtime_error("sano: non-finite duration");
            v = std::max(v, 1.0f);
            v = std::rint(v * m.length_scale);
            v = std::min(std::max(v, 1.0f), static_cast<float>(m.max_dur));
            d[i] = static_cast<int64_t>(v);
            frames[r] += d[i];
        }
        results[r].frames = frames[r];
        if (frames[r] > m.opt.max_frames) throw std::runtime_error("sano: utterance longer than max_frames");
    }
    // acoustic token features + token index (acoustic vocab clamp)
    for (int r = 0; r < R; ++r) {
        const auto & ids = *batch[r];
        const int64_t n = static_cast<int64_t>(ids.size());
        linspace01(&feat[tok_off[r]], n);
        double dmax = 1.0;
        for (auto v : results[r].durations) dmax = std::max(dmax, static_cast<double>(v));
        const double lmax = std::log1p(dmax);
        for (int64_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            idx[tok_off[r] + i] = (id < 0 || id >= m.ac_vocab) ? (59 < m.ac_vocab ? 59 : 0) : id;
            feat[tcols + tok_off[r] + i] = static_cast<float>(std::log1p(static_cast<double>(results[r].durations[i])) / lmax);
        }
    }
    CK(cudaMemcpyAsync(m.tidx, idx.data(), tcols * 4, cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.tfeat, feat.data(), 2 * tcols * 4, cudaMemcpyHostToDevice, m.stream));
    {
        const unsigned g = static_cast<unsigned>((tcols + 127) / 128);
        assemble_kernel<<<g, 128, 0, m.stream>>>(m.tidx, m.emb_ac, 0, true, 64, m.tfeat, 2, tcols, m.t0);
        CK(cudaGetLastError());
        float *x = m.t1, *tmp = m.t2, *spare = m.tctx;
        m.conv(m.convs.at("acoustic.token_input_proj"), 1, m.t0, x, nullptr, nullptr, tcols, 1, m.tvalid, PRE_NONE, EPI_PLAIN);
        m.residual_stack("acoustic.token_blocks.", m.ac_tdepth, x, tmp, spare, tcols, m.tvalid);
        if (x != m.tctx) CK(cudaMemcpyAsync(m.tctx, x, tcols * 64 * 4, cudaMemcpyDeviceToDevice, m.stream));
        // after the swap dance the context may live in tctx already; copy keeps one rule
    }
    const auto t_host = clk::now();
    // ---- frame stage + decoder, in passes of <= max_frames ---------------------
    // A window [wa, wb) is rendered from the context [ca, cb) = [wa - halo, wb + halo]
    // clipped to the utterance; the context is laid out as its own segment, so samples
    // inside the window see exactly the neighbours they see in a whole-utterance pass.
    std::vector<int64_t> wa(R), wb(R), ca(R), cb(R);
    for (int r = 0; r < R; ++r) {
        wa[r] = 0;
        wb[r] = frames[r];
        if (!windows.empty()) {
            wa[r] = std::min<int64_t>(std::max<int64_t>(windows[r].begin, 0), frames[r]);
            wb[r] = windows[r].end < 0 ? frames[r] : std::min<int64_t>(windows[r].end, frames[r]);
            if (wb[r] < wa[r]) wb[r] = wa[r];
        }
        const bool full = wa[r] == 0 && wb[r] == frames[r];
        ca[r] = full ? 0 : std::max<int64_t>(0, wa[r] - kHaloFrames);
        cb[r] = full ? frames[r] : std::min<int64_t>(frames[r], wb[r] + kHaloFrames);
        if (cb[r] - ca[r] > m.opt.max_frames) throw std::runtime_error("sano: window longer than max_frames");
    }
    int r0 = 0;
    std::vector<int64_t> f_off(R, 0);
    while (r0 < R) {
        int r1 = r0;
        int64_t fcols = kGapFrames;
        while (r1 < R && fcols + (cb[r1] - ca[r1]) + kGapFrames <= m.opt.max_frames + kGapFrames) {
            f_off[r1] = fcols;
            fcols += (cb[r1] - ca[r1]) + kGapFrames;
            ++r1;
        }
        if (r1 == r0) throw std::runtime_error("sano: request does not fit a pass");
        fcols = (fcols + 3) / 4 * 4;
        std::vector<int32_t> fmap(fcols, -1);
        std::vector<float> ff(3 * fcols, 0.f);
        std::vector<uint8_t> fv(fcols, 0);
        std::vector<float> lin;
        for (int r = r0; r < r1; ++r) {
            const int64_t n = static_cast<int64_t>(batch[r]->size());
            const auto & d = results[r].durations;
            lin.resize(frames[r]);
            linspace01(lin.data(), frames[r]);
            const double denom = static_cast<double>(std::max<int64_t>(n - 1, 1));
            int64_t f = 0;   // frame index within the utterance
            for (int64_t tk = 0; tk < n; ++tk) {
                const float tp = static_cast<float>(static_cast<double>(tk) / denom);
                for (int64_t j = 0; j < d[tk]; ++j, ++f) {
                    if (f < ca[r] || f >= cb[r]) continue;
                    const int64_t at = f_off[r] + (f - ca[r]);
                    fmap[at] = static_cast<int32_t>(tok_off[r] + tk);
                    ff[at] = lin[f];
                    ff[fcols + at] = tp;
                    ff[2 * fcols + at] = d[tk] == 1 ? 0.f : static_cast<float>(static_cast<double>(j) / static_cast<double>(d[tk] - 1));
                    fv[at] = 1;
                }
            }
        }
        CK(cudaMemcpyAsync(m.fmap, fmap.data(), fcols * 4, cudaMemcpyHostToDevice, m.stream));
        CK(cudaMemcpyAsync(m.ffeat, ff.data(), 3 * fcols * 4, cudaMemcpyHostToDevice, m.stream));
        CK(cudaMemcpyAsync(m.fvalid, fv.data(), fcols, cudaMemcpyHostToDevice, m.stream));
        float * B0 = m.B[0], * B1 = m.B[1], * B2 = m.B[2], * B3 = m.B[3];
        {
            const unsigned g = static_cast<unsigned>((fcols + 127) / 128);
            assemble_kernel<<<g, 128, 0, m.stream>>>(m.fmap, m.tctx, static_cast<int>(tcols), false, 64, m.ffeat, 3, fcols, B0);
            CK(cudaGetLastError());
        }
        float *x = B1, *tmp = B2, *spare = B3;
        m.conv(m.convs.at("acoustic.frame_input_proj"), 1, B0, x, nullptr, nullptr, fcols, 1, m.fvalid, PRE_NONE, EPI_PLAIN);
        m.residual_stack("acoustic.frame_blocks.", m.ac_depth, x, tmp, spare, fcols, m.fvalid);
        float * lat = (x == B0) ? B1 : B0;
        m.conv(m.convs.at("acoustic.output"), 1, x, lat, nullptr, nullptr, fcols, 1, m.fvalid, PRE_NONE, EPI_PLAIN);
        if (keep_debug_latent && r0 == 0) {
            debug_latent.resize(192 * frames[0]);   // valid only for full-utterance passes
            std::vector<float> all(192 * fcols);
            CK(cudaMemcpyAsync(all.data(), lat, all.size() * 4, cudaMemcpyDeviceToHost, m.stream));
            CK(cudaStreamSynchronize(m.stream));
            for (int c = 0; c < 192; ++c)
                std::memcpy(&debug_latent[c * frames[0]], &all[c * fcols + f_off[0]], frames[0] * 4);
        }
        float * cur = (lat == B0) ? B1 : B0;
        m.conv(m.convs.at("decoder.pre"), 1, lat, cur, nullptr, nullptr, fcols, 1, m.fvalid, PRE_NONE, EPI_PLAIN);
        // free buffers: everything except cur
        static const int kStride[3] = {8, 8, 4};
        static const int kPad[3] = {4, 4, 2};
        static const int kK[3] = {3, 5, 7};
        static const int kD1[3] = {1, 2, 3};
        static const int kD2[3] = {2, 6, 12};
        long long cols = fcols;
        int rate = 1;
        for (int s = 0; s < 3; ++s) {
            float * fr[4];
            int nf = 0;
            for (float * b : m.B) if (b && b != cur) fr[nf++] = b;
            float * X = fr[0], * Y1 = fr[1];
            const DevConv & up = m.convs.at("decoder.up" + std::to_string(s));
            const long long cols_out = cols * kStride[s];
            const int rate_out = rate * kStride[s];
            m.convT(up, kStride[s], kPad[s], cur, X, cols, rate_out, m.fvalid);
            float * S = cur;   // input of convT is dead now
            {
                float * extra[3];
                int ne = 0;
                for (float * b : m.B) if (b && b != cur && b != X) extra[ne++] = b;   // 5 buffers: 3 free
                if (ne == 3 && m.bank_merged(s, X, S, extra[0], extra[1], extra[2], cols_out, rate_out, m.fvalid)) {
                    cur = S;
                    cols = cols_out;
                    rate = rate_out;
                    continue;
                }
            }
            if (m.bank_fused(s, X, S, cols_out, rate_out, m.fvalid)) {
                cur = S;
                cols = cols_out;
                rate = rate_out;
                continue;
            }
            for (int b = 0; b < 3; ++b) {
                const std::string p = "decoder.res" + std::to_string(s) + ".0.blocks." + std::to_string(b);
                (void)kK;
                m.conv(m.convs.at(p + ".conv1"), kD1[b], X, Y1, X, nullptr, cols_out, rate_out, m.fvalid, PRE_LRELU, EPI_RES);
                m.conv(m.convs.at(p + ".conv2"), kD2[b], Y1, nullptr, Y1, S, cols_out, rate_out, m.fvalid, PRE_LRELU,
                       b == 0 ? EPI_BANK_FIRST : (b == 2 ? EPI_BANK_LAST : EPI_BANK_MID));
            }
            cur = S;
            cols = cols_out;
            rate = rate_out;
        }
        {
            const DevConv & post = m.convs.at("decoder.post");
            const unsigned g = static_cast<unsigned>((cols + 255) / 256);
            conv_out1_kernel<true><<<g, 256, 0, m.stream>>>(cur, 24, cols, post.w, post.host_bias, 7, nullptr, m.pcm);
            CK(cudaGetLastError());
        }
        const long long first = f_off[r0] * 256, last = (f_off[r1 - 1] + (cb[r1 - 1] - ca[r1 - 1])) * 256;
        CK(cudaMemcpyAsync(m.pcm_host + first, m.pcm + first, (last - first) * 2, cudaMemcpyDeviceToHost, m.stream));
        CK(cudaStreamSynchronize(m.stream));
        for (int r = r0; r < r1; ++r) {
            const int64_t s0 = (f_off[r] + (wa[r] - ca[r])) * 256, s1 = (f_off[r] + (wb[r] - ca[r])) * 256;
            results[r].pcm.assign(m.pcm_host + s0, m.pcm_host + s1);
        }
        r0 = r1;
    }
    const auto t_end = clk::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    m.times.duration_ms = ms(t_start, t_dur);
    m.times.host_ms = ms(t_dur, t_host);
    m.times.decoder_ms = ms(t_host, t_end);
    m.times.total_ms = ms(t_start, t_end);
    m.times.requests = R;
    m.times.tokens = tcols;
    int64_t tf = 0;
    for (auto f : frames) tf += f;
    m.times.frames = tf;
    return results;
}

}  // namespace sano
