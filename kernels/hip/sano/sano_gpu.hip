// Multimodal.cpp Sano GPU kernels for RDNA3 (gfx1100), FP32 FFMA only (X tier: the reference is fp32 math).
//
// Why these kernels exist: audio.cpp runs every conv as ggml
// im2col + GEMM with bias/lrelu/residual/mean as separate passes. That is ~0.4 GB of DRAM traffic
// and ~150 launches per request for a 2.26 GFLOP/audio-s model, so it saturates at ~55 req/s on the
// XTX at ~0.9 TFLOP/s (1.5-3% of peak). Here each conv is ONE direct-convolution kernel:
//   * the input tile (+halo) is staged once in LDS (lrelu applied while loading),
//   * every thread owns one time step and COG output channels in registers,
//   * weights are wave-uniform (same address in every lane) so they can come through the scalar unit,
//   * bias, SiLU, residual add, branch accumulation and the 1/3 mean are fused into the epilogue,
//   * ConvTranspose is polyphase (only the 2 non-zero taps per output), no zero-stuffing.
// All requests in a batch are packed as ragged segments; one launch covers every segment.
#include "sano_gpu.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <string>

#define MM_HIP_CHECK(expr)                                                                    \
    do {                                                                                      \
        const hipError_t mm_err_ = (expr);                                                    \
        if (mm_err_ != hipSuccess)                                                            \
            throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(mm_err_) + \
                                     " at " #expr);                                           \
    } while (0)

namespace vc::sano {

const char * gpu_stage_name(int s) {
    static const char * names[kStageCount] = {"upload", "frame_stage", "pre", "up0", "res0", "up1",
                                              "res1", "up2", "res2", "post", "download"};
    return s >= 0 && s < kStageCount ? names[s] : "?";
}

namespace {

enum Epi : int {
    kEpiBias = 0,      // y = conv + b
    kEpiSilu = 1,      // y = silu(conv + b)
    kEpiScaleRes = 2,  // y = res + (conv + b) * scale              (front-end ResidualConvBlock)
    kEpiRes = 3,       // y = (conv + b) + res                       (bank conv1: y1)
    kEpiResSum = 4,    // v = (conv + b) + res; s = s (+) v; last branch: s *= 1/3   (bank conv2)
};

struct Seg {
    int frame_off;
    int frames;
};
struct Tile {
    int seg;
    int t0;
};

__device__ __forceinline__ float lrelu(float x, float slope) { return x > 0.0F ? x : slope * x; }

// One output time step per thread, COG output channels per thread, input tile in LDS.
// Layout: every segment is channel-major [C][T_seg] at offset frame_off * R * C.
template <int CIN, int COUT, int K, int DIL, int COG, int TT, int EPI, int LRELU_IN>
__global__ __launch_bounds__(TT) void conv_direct(const float * __restrict__ x, float * __restrict__ y,
                                                  const float * __restrict__ res, const float * __restrict__ wT,
                                                  const float * __restrict__ bias, const Tile * __restrict__ tiles,
                                                  const Seg * __restrict__ segs, int R, float scale, int branch) {
    constexpr int HALO = DIL * (K / 2);
    constexpr int W = TT + 2 * HALO;
    static_assert(COUT % COG == 0, "COG must divide COUT");
    static_assert(CIN * W * 4 <= 65536, "LDS tile too large");
    __shared__ float lds[CIN * W];

    const Tile tile = tiles[blockIdx.x];
    const Seg sg = segs[tile.seg];
    const int T = sg.frames * R;
    const float * xs = x + static_cast<size_t>(sg.frame_off) * R * CIN;
    const int tbase = tile.t0 - HALO;
    for (int i = threadIdx.x; i < CIN * W; i += TT) {
        const int ci = i / W;
        const int j = i - ci * W;
        const int t = tbase + j;
        float v = (t >= 0 && t < T) ? xs[static_cast<size_t>(ci) * T + t] : 0.0F;
        if (LRELU_IN) v = lrelu(v, 0.1F);
        lds[i] = v;
    }
    __syncthreads();

    const int tl = threadIdx.x;
    const int co0 = blockIdx.y * COG;
    float acc[COG];
#pragma unroll
    for (int j = 0; j < COG; ++j) acc[j] = 0.0F;
    for (int ci = 0; ci < CIN; ++ci) {
        const float * lrow = lds + ci * W + tl;
        const float * wrow = wT + static_cast<size_t>(ci) * K * COUT + co0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const float xv = lrow[k * DIL];
            const float * wk = wrow + k * COUT;
#pragma unroll
            for (int j = 0; j < COG; ++j) acc[j] = fmaf(wk[j], xv, acc[j]);
        }
    }
    const int t = tile.t0 + tl;
    if (t >= T) return;
    const size_t obase = static_cast<size_t>(sg.frame_off) * R * COUT + t;
#pragma unroll
    for (int j = 0; j < COG; ++j) {
        const int co = co0 + j;
        const size_t o = obase + static_cast<size_t>(co) * T;
        float v = acc[j] + bias[co];
        if (EPI == kEpiSilu) {
            v = v / (1.0F + expf(-v));
            y[o] = v;
        } else if (EPI == kEpiScaleRes) {
            y[o] = res[o] + v * scale;
        } else if (EPI == kEpiRes) {
            y[o] = v + res[o];
        } else if (EPI == kEpiResSum) {
            v = v + res[o];
            if (branch == 0) {
                y[o] = v;
            } else if (branch == 1) {
                y[o] = y[o] + v;
            } else {
                y[o] = (y[o] + v) * (1.0F / 3.0F);
            }
        } else {
            y[o] = v;
        }
    }
}

// Polyphase ConvTranspose1d, K = 2S, padding S/2, output length S * T_in, lrelu(0.1) on the input.
// Thread q (input frame index) produces outputs q*S .. q*S+S-1; output r uses inputs q-1/q (r < S/2)
// or q/q+1 (r >= S/2). Weights are wT[ci][k][co].
template <int CIN, int COUT, int S, int COG, int TM>
__global__ __launch_bounds__(TM) void convt_poly(const float * __restrict__ x, float * __restrict__ y,
                                                 const float * __restrict__ wT, const float * __restrict__ bias,
                                                 const Tile * __restrict__ tiles, const Seg * __restrict__ segs,
                                                 int Rin) {
    constexpr int K = 2 * S;
    constexpr int P = S / 2;
    constexpr int W = TM + 2;
    static_assert(CIN * W * 4 <= 65536, "LDS tile too large");
    static_assert(S == 4 || S == 8, "vector store width");
    __shared__ float lds[CIN * W];

    const Tile tile = tiles[blockIdx.x];
    const Seg sg = segs[tile.seg];
    const int Tin = sg.frames * Rin;
    const int Tout = Tin * S;
    const float * xs = x + static_cast<size_t>(sg.frame_off) * Rin * CIN;
    for (int i = threadIdx.x; i < CIN * W; i += TM) {
        const int ci = i / W;
        const int j = i - ci * W;
        const int m = tile.t0 - 1 + j;
        const float v = (m >= 0 && m < Tin) ? xs[static_cast<size_t>(ci) * Tin + m] : 0.0F;
        lds[i] = lrelu(v, 0.1F);
    }
    __syncthreads();

    const int tl = threadIdx.x;
    const int co0 = blockIdx.y * COG;
    float acc[S][COG];
#pragma unroll
    for (int r = 0; r < S; ++r)
#pragma unroll
        for (int j = 0; j < COG; ++j) acc[r][j] = 0.0F;
    for (int ci = 0; ci < CIN; ++ci) {
        const float xm1 = lds[ci * W + tl];
        const float x0 = lds[ci * W + tl + 1];
        const float xp1 = lds[ci * W + tl + 2];
        const float * wc = wT + static_cast<size_t>(ci) * K * COUT + co0;
#pragma unroll
        for (int r = 0; r < S; ++r) {
            if (r < P) {
                const float * wa = wc + (r + P) * COUT;      // tap from x[q]
                const float * wb = wc + (r + P + S) * COUT;  // tap from x[q-1]
#pragma unroll
                for (int j = 0; j < COG; ++j) acc[r][j] = fmaf(wb[j], xm1, fmaf(wa[j], x0, acc[r][j]));
            } else {
                const float * wa = wc + (r + P - S) * COUT;  // tap from x[q+1]
                const float * wb = wc + (r + P) * COUT;      // tap from x[q]
#pragma unroll
                for (int j = 0; j < COG; ++j) acc[r][j] = fmaf(wb[j], x0, fmaf(wa[j], xp1, acc[r][j]));
            }
        }
    }
    const int q = tile.t0 + tl;
    if (q >= Tin) return;
    float * ys = y + static_cast<size_t>(sg.frame_off) * Rin * S * COUT;
#pragma unroll
    for (int j = 0; j < COG; ++j) {
        const int co = co0 + j;
        const float b = bias[co];
        float4 * dst = reinterpret_cast<float4 *>(ys + static_cast<size_t>(co) * Tout + static_cast<size_t>(q) * S);
#pragma unroll
        for (int v = 0; v < S / 4; ++v)
            dst[v] = make_float4(acc[4 * v][j] + b, acc[4 * v + 1][j] + b, acc[4 * v + 2][j] + b, acc[4 * v + 3][j] + b);
    }
}

// lrelu(0.01) -> conv k7 24->1 -> tanh -> clamp -> lrint(x * 32767) as int16 (audio.cpp server encoding).
template <int CIN, int K, int TT>
__global__ __launch_bounds__(TT) void post_pcm(const float * __restrict__ x, int16_t * __restrict__ pcm,
                                               float * __restrict__ wave_dbg, const float * __restrict__ w,
                                               const float * __restrict__ bias, const Tile * __restrict__ tiles,
                                               const Seg * __restrict__ segs) {
    constexpr int R = 256;
    constexpr int HALO = K / 2;
    constexpr int W = TT + 2 * HALO;
    __shared__ float lds[CIN * W];
    const Tile tile = tiles[blockIdx.x];
    const Seg sg = segs[tile.seg];
    const int T = sg.frames * R;
    const float * xs = x + static_cast<size_t>(sg.frame_off) * R * CIN;
    for (int i = threadIdx.x; i < CIN * W; i += TT) {
        const int ci = i / W;
        const int j = i - ci * W;
        const int t = tile.t0 - HALO + j;
        const float v = (t >= 0 && t < T) ? xs[static_cast<size_t>(ci) * T + t] : 0.0F;
        lds[i] = lrelu(v, 0.01F);
    }
    __syncthreads();
    const int tl = threadIdx.x;
    float acc = 0.0F;
    for (int ci = 0; ci < CIN; ++ci)
#pragma unroll
        for (int k = 0; k < K; ++k) acc = fmaf(w[ci * K + k], lds[ci * W + tl + k], acc);
    const int t = tile.t0 + tl;
    if (t >= T) return;
    float v = tanhf(acc + bias[0]);
    v = fminf(1.0F, fmaxf(-1.0F, v));
    const size_t o = static_cast<size_t>(sg.frame_off) * R + t;
    if (wave_dbg != nullptr) wave_dbg[o] = v;
    pcm[o] = static_cast<int16_t>(__float2int_rn(v * 32767.0F));
}

// ---- v2 kernels: same math and the same per-output FMA order as v1 (so bytes must match v1), but
// (a) the input channels go through LDS in chunks of CCH, so the LDS tile stays small (<= ~32 KB) and
//     4+ blocks fit per WGP (v1 used 50-54 KB tiles with 2 waves per block for res0/pre/up0: 1 wave
//     per SIMD, nothing to hide scalar-load and LDS latency), and
// (b) each thread owns TPT time steps (stride NT), so every wave-uniform weight feeds TPT FMAs.
template <int CIN, int COUT, int K, int DIL, int COG, int NT, int TPT, int CCH, int EPI, int LRELU_IN>
__global__ __launch_bounds__(NT) void conv_direct2(const float * __restrict__ x, float * __restrict__ y,
                                                   const float * __restrict__ res, const float * __restrict__ wT,
                                                   const float * __restrict__ bias, const Tile * __restrict__ tiles,
                                                   const Seg * __restrict__ segs, int R, float scale, int branch) {
    constexpr int HALO = DIL * (K / 2);
    constexpr int TT = NT * TPT;
    constexpr int W = TT + 2 * HALO;
    static_assert(COUT % COG == 0 && CIN % CCH == 0, "tiling");
    static_assert(CCH * W * 4 <= 65536, "LDS tile too large");
    __shared__ float lds[CCH * W];

    const Tile tile = tiles[blockIdx.x];
    const Seg sg = segs[tile.seg];
    const int T = sg.frames * R;
    const float * xs = x + static_cast<size_t>(sg.frame_off) * R * CIN;
    const int tbase = tile.t0 - HALO;
    const int tl = threadIdx.x;
    const int co0 = blockIdx.y * COG;
    float acc[TPT][COG];
#pragma unroll
    for (int p = 0; p < TPT; ++p)
#pragma unroll
        for (int j = 0; j < COG; ++j) acc[p][j] = 0.0F;
    for (int c0 = 0; c0 < CIN; c0 += CCH) {
        if (c0 != 0) __syncthreads();
        for (int i = tl; i < CCH * W; i += NT) {
            const int ci = i / W;
            const int j = i - ci * W;
            const int t = tbase + j;
            float v = (t >= 0 && t < T) ? xs[static_cast<size_t>(c0 + ci) * T + t] : 0.0F;
            if (LRELU_IN) v = lrelu(v, 0.1F);
            lds[i] = v;
        }
        __syncthreads();
        for (int ci = 0; ci < CCH; ++ci) {
            const float * lrow = lds + ci * W + tl;
            const float * wrow = wT + static_cast<size_t>(c0 + ci) * K * COUT + co0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                float xv[TPT];
#pragma unroll
                for (int p = 0; p < TPT; ++p) xv[p] = lrow[p * NT + k * DIL];
                const float * wk = wrow + k * COUT;
#pragma unroll
                for (int j = 0; j < COG; ++j) {
                    const float wv = wk[j];
#pragma unroll
                    for (int p = 0; p < TPT; ++p) acc[p][j] = fmaf(wv, xv[p], acc[p][j]);
                }
            }
        }
    }
    // The scheduler otherwise batches all COG*TPT residual loads of the (fully unrolled) epilogue at
    // once: kres.py showed 244 VGPRs for kEpiRes vs 107 for kEpiResSum (whose branch splits the batch),
    // which cut occupancy from 7 to 5 waves/SIMD. sched_barrier every 4 channels bounds that burst.
#pragma unroll
    for (int p = 0; p < TPT; ++p) {
        const int t = tile.t0 + p * NT + tl;
        if (t >= T) continue;
        const size_t obase = static_cast<size_t>(sg.frame_off) * R * COUT + t;
#pragma unroll
        for (int j = 0; j < COG; ++j) {
            const int co = co0 + j;
            const size_t o = obase + static_cast<size_t>(co) * T;
            float v = acc[p][j] + bias[co];
            if (EPI == kEpiSilu) {
                y[o] = v / (1.0F + expf(-v));
            } else if (EPI == kEpiScaleRes) {
                y[o] = res[o] + v * scale;
            } else if (EPI == kEpiRes) {
                y[o] = v + res[o];
            } else if (EPI == kEpiResSum) {
                v = v + res[o];
                if (branch == 0) {
                    y[o] = v;
                } else if (branch == 1) {
                    y[o] = y[o] + v;
                } else {
                    y[o] = (y[o] + v) * (1.0F / 3.0F);
                }
            } else {
                y[o] = v;
            }
            if ((j & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <int CIN, int COUT, int S, int COG, int NT, int CCH>
__global__ __launch_bounds__(NT) void convt_poly2(const float * __restrict__ x, float * __restrict__ y,
                                                  const float * __restrict__ wT, const float * __restrict__ bias,
                                                  const Tile * __restrict__ tiles, const Seg * __restrict__ segs,
                                                  int Rin) {
    constexpr int K = 2 * S;
    constexpr int P = S / 2;
    constexpr int W = NT + 2;
    static_assert(CIN % CCH == 0 && COUT % COG == 0, "tiling");
    static_assert(CCH * W * 4 <= 65536, "LDS tile too large");
    static_assert(S == 4 || S == 8, "vector store width");
    __shared__ float lds[CCH * W];

    const Tile tile = tiles[blockIdx.x];
    const Seg sg = segs[tile.seg];
    const int Tin = sg.frames * Rin;
    const int Tout = Tin * S;
    const float * xs = x + static_cast<size_t>(sg.frame_off) * Rin * CIN;
    const int tl = threadIdx.x;
    const int co0 = blockIdx.y * COG;
    float acc[S][COG];
#pragma unroll
    for (int r = 0; r < S; ++r)
#pragma unroll
        for (int j = 0; j < COG; ++j) acc[r][j] = 0.0F;
    for (int c0 = 0; c0 < CIN; c0 += CCH) {
        if (c0 != 0) __syncthreads();
        for (int i = tl; i < CCH * W; i += NT) {
            const int ci = i / W;
            const int j = i - ci * W;
            const int m = tile.t0 - 1 + j;
            const float v = (m >= 0 && m < Tin) ? xs[static_cast<size_t>(c0 + ci) * Tin + m] : 0.0F;
            lds[i] = lrelu(v, 0.1F);
        }
        __syncthreads();
        for (int ci = 0; ci < CCH; ++ci) {
            const float xm1 = lds[ci * W + tl];
            const float x0 = lds[ci * W + tl + 1];
            const float xp1 = lds[ci * W + tl + 2];
            const float * wc = wT + static_cast<size_t>(c0 + ci) * K * COUT + co0;
#pragma unroll
            for (int r = 0; r < S; ++r) {
                if (r < P) {
                    const float * wa = wc + (r + P) * COUT;
                    const float * wb = wc + (r + P + S) * COUT;
#pragma unroll
                    for (int j = 0; j < COG; ++j) acc[r][j] = fmaf(wb[j], xm1, fmaf(wa[j], x0, acc[r][j]));
                } else {
                    const float * wa = wc + (r + P - S) * COUT;
                    const float * wb = wc + (r + P) * COUT;
#pragma unroll
                    for (int j = 0; j < COG; ++j) acc[r][j] = fmaf(wb[j], x0, fmaf(wa[j], xp1, acc[r][j]));
                }
            }
        }
    }
    const int q = tile.t0 + tl;
    if (q >= Tin) return;
    float * ys = y + static_cast<size_t>(sg.frame_off) * Rin * S * COUT;
#pragma unroll
    for (int j = 0; j < COG; ++j) {
        const int co = co0 + j;
        const float b = bias[co];
        float4 * dst = reinterpret_cast<float4 *>(ys + static_cast<size_t>(co) * Tout + static_cast<size_t>(q) * S);
#pragma unroll
        for (int v = 0; v < S / 4; ++v)
            dst[v] = make_float4(acc[4 * v][j] + b, acc[4 * v + 1][j] + b, acc[4 * v + 2][j] + b, acc[4 * v + 3][j] + b);
    }
}

// ---- device weights --------------------------------------------------------------------------
struct DevConv {
    float * wT = nullptr;  // [cin][k][cout]
    float * b = nullptr;
};

template <class T>
T * dev_upload(const std::vector<T> & host) {
    T * p = nullptr;
    MM_HIP_CHECK(hipMalloc(&p, host.size() * sizeof(T)));
    MM_HIP_CHECK(hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

DevConv upload_conv(const ConvW & c) {
    std::vector<float> t(c.w.size());
    for (int co = 0; co < c.cout; ++co)
        for (int ci = 0; ci < c.cin; ++ci)
            for (int k = 0; k < c.k; ++k)
                t[(static_cast<size_t>(ci) * c.k + k) * c.cout + co] = c.w[(static_cast<size_t>(co) * c.cin + ci) * c.k + k];
    return {dev_upload(t), dev_upload(c.b)};
}

DevConv upload_convt(const ConvTW & c) {
    std::vector<float> t(c.w.size());
    for (int ci = 0; ci < c.cin; ++ci)
        for (int co = 0; co < c.cout; ++co)
            for (int k = 0; k < c.k; ++k)
                t[(static_cast<size_t>(ci) * c.k + k) * c.cout + co] = c.w[(static_cast<size_t>(ci) * c.cout + co) * c.k + k];
    return {dev_upload(t), dev_upload(c.b)};
}

// Tile lists, one per (rate, tile width) pair used by the launch plan.
enum TileList : int { kL1 = 0, kL8, kL64, kL256, kL1_128, kL8_128, kL8_256, kL64_256, kL256_512, kListCount };
constexpr int kListRate[kListCount] = {1, 8, 64, 256, 1, 8, 8, 64, 256};
constexpr int kListTile[kListCount] = {64, 64, 128, 256, 128, 128, 256, 256, 512};

}  // namespace

struct SanoGpu::Impl {
    int device = 0;
    hipStream_t stream = nullptr;
    // weights
    DevConv fin_proj, ac_out, pre, post;
    DevConv fb1[4], fb2[4];
    float fb_scale[4] = {};
    DevConv up[3];
    DevConv bank[3][3][2];
    // activations
    float * fa = nullptr, * fb = nullptr, * fc = nullptr;      // frame stage, 192 * max_frames each
    float * bx = nullptr, * by = nullptr, * bs = nullptr;      // bank stages, 6144 * max_frames each
    // Per-batch I/O staging, one set per in-flight batch (run-ahead 2): the host packs batch k+1 into slot B and
    // queues it behind batch k (slot A) on the same stream, so the GPU never idles while the host packs, waits,
    // copies PCM out and completes requests. Activations (fa..bs) are shared: the stream orders the batches.
    struct Slot {
        float * d_input = nullptr;   // 67 * max_frames
        int16_t * d_pcm = nullptr;   // 256 * max_frames
        Seg * d_segs = nullptr;
        Tile * d_tiles = nullptr;
        float * h_input = nullptr;   // pinned
        int16_t * h_pcm = nullptr;   // pinned
        void * h_meta = nullptr;     // pinned Seg table + tile lists
        hipEvent_t done = nullptr;
        std::vector<GpuSegment> segs;
        std::vector<int> frame_off;
        bool busy = false;
    };
    static constexpr int kSlots = 2;
    Slot slots[kSlots];
    int next_slot = 0;
    // current slot's buffers (set by launch(); the launch helpers read these when they enqueue)
    float * d_input = nullptr;
    int16_t * d_pcm = nullptr;
    float * d_wave_dbg = nullptr;
    Seg * d_segs = nullptr;
    Tile * d_tiles = nullptr;
    size_t tiles_cap = 0;
    size_t meta_cap = 0;
    hipEvent_t ev[kStageCount + 1] = {};
    bool res2_tpt4 = false;
    int sync_mode = 1;  // 0 = hipStreamSynchronize, 1 = poll hipEventQuery with 50 us sleeps
    bool debug_wave = false;
    bool kernels_v1 = false;
    int64_t small_frames = 4400;  // <= ~7 requests of ~630 frames take the SMALL plan (bench crossover B=6-8)
};

SanoGpu::SanoGpu(const SanoWeights & w, int device, int64_t max_frames, bool profile)
    : impl_(std::make_unique<Impl>()), max_frames_(max_frames), profile_(profile) {
    auto & m = *impl_;
    m.device = device;
    MM_HIP_CHECK(hipSetDevice(device));
    // Block (not spin) in hipStreamSynchronize so the waiting thread does not burn a host core.
    (void)hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
    MM_HIP_CHECK(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking));
    m.fin_proj = upload_conv(w.ac_frame_input_proj);
    for (int i = 0; i < 4; ++i) {
        m.fb1[i] = upload_conv(w.ac_frame_blocks[i].conv1);
        m.fb2[i] = upload_conv(w.ac_frame_blocks[i].conv2);
        m.fb_scale[i] = w.ac_frame_blocks[i].scale;
    }
    m.ac_out = upload_conv(w.ac_output);
    m.pre = upload_conv(w.dec_pre);
    for (int s = 0; s < 3; ++s) {
        m.up[s] = upload_convt(w.dec_up[s]);
        for (int b = 0; b < 3; ++b)
            for (int c = 0; c < 2; ++c) m.bank[s][b][c] = upload_conv(w.dec_res[s][b][c]);
    }
    {
        // post weights are [co=1][ci][k] == [ci][k]
        m.post.wT = dev_upload(w.dec_post.w);
        m.post.b = dev_upload(w.dec_post.b);
    }
    const size_t F = static_cast<size_t>(max_frames);
    MM_HIP_CHECK(hipMalloc(&m.fa, 192 * F * sizeof(float)));
    MM_HIP_CHECK(hipMalloc(&m.fb, 192 * F * sizeof(float)));
    MM_HIP_CHECK(hipMalloc(&m.fc, 192 * F * sizeof(float)));
    MM_HIP_CHECK(hipMalloc(&m.bx, 6144 * F * sizeof(float)));
    MM_HIP_CHECK(hipMalloc(&m.by, 6144 * F * sizeof(float)));
    MM_HIP_CHECK(hipMalloc(&m.bs, 6144 * F * sizeof(float)));
    // Tiles: at most sum over lists of (frames*rate/tile + segments) entries.
    // sum over lists of (F * rate / tile + segments) <= 2.5 F + 9 * 4096
    m.tiles_cap = 3 * F + kListCount * 4096 + 64;
    m.meta_cap = 4096 * sizeof(Seg) + m.tiles_cap * sizeof(Tile);
    for (auto & sl : m.slots) {
        MM_HIP_CHECK(hipMalloc(&sl.d_input, 67 * F * sizeof(float)));
        MM_HIP_CHECK(hipMalloc(&sl.d_pcm, 256 * F * sizeof(int16_t)));
        MM_HIP_CHECK(hipMalloc(&sl.d_segs, 4096 * sizeof(Seg)));
        MM_HIP_CHECK(hipMalloc(&sl.d_tiles, m.tiles_cap * sizeof(Tile)));
        MM_HIP_CHECK(hipHostMalloc(&sl.h_input, 67 * F * sizeof(float), hipHostMallocDefault));
        MM_HIP_CHECK(hipHostMalloc(&sl.h_pcm, 256 * F * sizeof(int16_t), hipHostMallocDefault));
        MM_HIP_CHECK(hipHostMalloc(&sl.h_meta, m.meta_cap, hipHostMallocDefault));
        MM_HIP_CHECK(hipEventCreateWithFlags(&sl.done, hipEventDisableTiming));
    }
    for (auto & e : m.ev) MM_HIP_CHECK(hipEventCreate(&e));
    const char * kv = std::getenv("SANO_KERNELS");
    m.kernels_v1 = kv != nullptr && std::string(kv) == "v1";
    if (const char * sf = std::getenv("SANO_SMALL_FRAMES")) m.small_frames = std::atoll(sf);
    m.res2_tpt4 = std::getenv("SANO_RES2_TPT4") != nullptr;
    if (const char * sm = std::getenv("SANO_SYNC")) m.sync_mode = std::string(sm) == "stream" ? 0 : 1;
    // WSL2/librocdxg starts two ROCr threads that busy-poll at 100% of a core each, even with the GPU
    // idle (thread_names.sh; HSA_ENABLE_INTERRUPT/MWAITX do not change it). Optionally confine every
    // thread that exists right after HIP init (all runtime threads; ours start later) to SANO_RUNTIME_CPUS.
    if (const char * rc = std::getenv("SANO_RUNTIME_CPUS")) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (const char * c = rc; *c != 0;) {
            char * end = nullptr;
            const long a = std::strtol(c, &end, 10);
            long b = a;
            if (*end == '-') b = std::strtol(end + 1, &end, 10);
            for (long i = a; i <= b; ++i) CPU_SET(static_cast<int>(i), &set);
            c = *end == ',' ? end + 1 : end;
        }
        const long self = syscall(SYS_gettid);
        if (DIR * d = opendir("/proc/self/task")) {
            while (dirent * e = readdir(d)) {
                const long tid = std::atol(e->d_name);
                if (tid > 0 && tid != self) sched_setaffinity(static_cast<pid_t>(tid), sizeof(set), &set);
            }
            closedir(d);
        }
    }
}

SanoGpu::~SanoGpu() {
    auto & m = *impl_;
    (void)hipStreamSynchronize(m.stream);
    // Process exit releases device memory; keep teardown minimal and non-throwing.
    for (auto & sl : m.slots) {
        (void)hipHostFree(sl.h_input);
        (void)hipHostFree(sl.h_pcm);
        (void)hipHostFree(sl.h_meta);
    }
    (void)hipStreamDestroy(m.stream);
}

namespace {
// v2 launch plan. SMALL = few frames in the batch (c1/c4): narrower output-channel groups and shorter
// tiles so a single 7 s request still fills ~100+ workgroups per kernel. The tiling never changes the
// per-output FMA order (ci outer, k inner), so SMALL and large plans produce identical bytes and batch
// invariance holds across the switch.
template <bool SMALL>
void launch_v2(SanoGpu::Impl & m, hipStream_t st, const int * list_off, const int * list_n, bool profile) {
    auto mark = [&](int s) {
        if (profile) MM_HIP_CHECK(hipEventRecord(m.ev[s], st));
    };
    const Seg * S = m.d_segs;
    auto L = [&](int l) { return m.d_tiles + list_off[l]; };
    constexpr int FG = SMALL ? 16 : 64;  // frame-stage output channels per thread
    constexpr int LF = SMALL ? kL1 : kL1;
    mark(kStageFrame);
    conv_direct2<67, 64, 1, 1, FG, 64, 1, 67, kEpiBias, 0><<<dim3(list_n[LF], 64 / FG), 64, 0, st>>>(
        m.d_input, m.fa, nullptr, m.fin_proj.wT, m.fin_proj.b, L(LF), S, 1, 1.0F, 0);
    float * h = m.fa;
    float * other = m.fc;
    for (int i = 0; i < 4; ++i) {
        conv_direct2<64, 64, 5, 1, FG, 64, 1, 64, kEpiSilu, 0><<<dim3(list_n[LF], 64 / FG), 64, 0, st>>>(
            h, m.fb, nullptr, m.fb1[i].wT, m.fb1[i].b, L(LF), S, 1, 1.0F, 0);
        conv_direct2<64, 64, 5, 1, FG, 64, 1, 64, kEpiScaleRes, 0><<<dim3(list_n[LF], 64 / FG), 64, 0, st>>>(
            m.fb, other, h, m.fb2[i].wT, m.fb2[i].b, L(LF), S, 1, m.fb_scale[i], 0);
        std::swap(h, other);
    }
    conv_direct2<64, 192, 1, 1, FG, 64, 1, 64, kEpiBias, 0><<<dim3(list_n[LF], 192 / FG), 64, 0, st>>>(
        h, m.fb, nullptr, m.ac_out.wT, m.ac_out.b, L(LF), S, 1, 1.0F, 0);
    mark(kStagePre);
    if (SMALL) {
        conv_direct2<192, 192, 7, 1, 16, 64, 1, 32, kEpiBias, 0><<<dim3(list_n[kL1], 12), 64, 0, st>>>(
            m.fb, m.fc, nullptr, m.pre.wT, m.pre.b, L(kL1), S, 1, 1.0F, 0);
    } else {
        conv_direct2<192, 192, 7, 1, 64, 128, 1, 32, kEpiBias, 0><<<dim3(list_n[kL1_128], 3), 128, 0, st>>>(
            m.fb, m.fc, nullptr, m.pre.wT, m.pre.b, L(kL1_128), S, 1, 1.0F, 0);
    }
    mark(kStageUp0);
    if (SMALL) {
        convt_poly2<192, 96, 8, 8, 64, 32><<<dim3(list_n[kL1], 12), 64, 0, st>>>(m.fc, m.bx, m.up[0].wT, m.up[0].b,
                                                                                 L(kL1), S, 1);
    } else {
        convt_poly2<192, 96, 8, 8, 128, 32><<<dim3(list_n[kL1_128], 12), 128, 0, st>>>(
            m.fc, m.bx, m.up[0].wT, m.up[0].b, L(kL1_128), S, 1);
    }
#define MM_BANK2(CIN_, K_, D1_, D2_, COG_, NT_, TPT_, CCH_, LIST_, R_, STAGE_, BR_)                                     \
    conv_direct2<CIN_, CIN_, K_, D1_, COG_, NT_, TPT_, CCH_, kEpiRes, 1><<<dim3(list_n[LIST_], CIN_ / COG_), NT_, 0,    \
                                                                          st>>>(                                       \
        m.bx, m.by, m.bx, m.bank[STAGE_][BR_][0].wT, m.bank[STAGE_][BR_][0].b, L(LIST_), S, R_, 1.0F, 0);               \
    conv_direct2<CIN_, CIN_, K_, D2_, COG_, NT_, TPT_, CCH_, kEpiResSum, 1><<<dim3(list_n[LIST_], CIN_ / COG_), NT_, 0, \
                                                                             st>>>(                                    \
        m.by, m.bs, m.by, m.bank[STAGE_][BR_][1].wT, m.bank[STAGE_][BR_][1].b, L(LIST_), S, R_, 1.0F, BR_)
    mark(kStageRes0);
    if (SMALL) {
        MM_BANK2(96, 3, 1, 2, 24, 64, 1, 16, kL8, 8, 0, 0);
        MM_BANK2(96, 5, 2, 6, 24, 64, 1, 16, kL8, 8, 0, 1);
        MM_BANK2(96, 7, 3, 12, 24, 64, 1, 16, kL8, 8, 0, 2);
    } else {
        MM_BANK2(96, 3, 1, 2, 48, 128, 2, 16, kL8_256, 8, 0, 0);
        MM_BANK2(96, 5, 2, 6, 48, 128, 2, 16, kL8_256, 8, 0, 1);
        MM_BANK2(96, 7, 3, 12, 48, 128, 2, 16, kL8_256, 8, 0, 2);
    }
    mark(kStageUp1);
    if (SMALL) {
        convt_poly2<96, 48, 8, 8, 64, 32><<<dim3(list_n[kL8], 6), 64, 0, st>>>(m.bs, m.bx, m.up[1].wT, m.up[1].b,
                                                                              L(kL8), S, 8);
    } else {
        convt_poly2<96, 48, 8, 8, 128, 32><<<dim3(list_n[kL8_128], 6), 128, 0, st>>>(m.bs, m.bx, m.up[1].wT,
                                                                                    m.up[1].b, L(kL8_128), S, 8);
    }
    mark(kStageRes1);
    if (SMALL) {
        MM_BANK2(48, 3, 1, 2, 24, 128, 1, 16, kL64, 64, 1, 0);
        MM_BANK2(48, 5, 2, 6, 24, 128, 1, 16, kL64, 64, 1, 1);
        MM_BANK2(48, 7, 3, 12, 24, 128, 1, 16, kL64, 64, 1, 2);
    } else {
        MM_BANK2(48, 3, 1, 2, 48, 128, 2, 16, kL64_256, 64, 1, 0);
        MM_BANK2(48, 5, 2, 6, 48, 128, 2, 16, kL64_256, 64, 1, 1);
        MM_BANK2(48, 7, 3, 12, 48, 128, 2, 16, kL64_256, 64, 1, 2);
    }
    mark(kStageUp2);
    convt_poly2<48, 24, 4, 12, 128, 48><<<dim3(list_n[kL64], 2), 128, 0, st>>>(m.bs, m.bx, m.up[2].wT, m.up[2].b,
                                                                               L(kL64), S, 64);
    mark(kStageRes2);
    if (SMALL) {
        MM_BANK2(24, 3, 1, 2, 24, 256, 1, 12, kL256, 256, 2, 0);
        MM_BANK2(24, 5, 2, 6, 24, 256, 1, 12, kL256, 256, 2, 1);
        MM_BANK2(24, 7, 3, 12, 24, 256, 1, 12, kL256, 256, 2, 2);
    } else if (m.res2_tpt4) {
        // screen variant: 128 threads x 4 time steps (same 512-step tile), each weight feeds 4 FMAs
        MM_BANK2(24, 3, 1, 2, 24, 128, 4, 12, kL256_512, 256, 2, 0);
        MM_BANK2(24, 5, 2, 6, 24, 128, 4, 12, kL256_512, 256, 2, 1);
        MM_BANK2(24, 7, 3, 12, 24, 128, 4, 12, kL256_512, 256, 2, 2);
    } else {
        MM_BANK2(24, 3, 1, 2, 24, 256, 2, 12, kL256_512, 256, 2, 0);
        MM_BANK2(24, 5, 2, 6, 24, 256, 2, 12, kL256_512, 256, 2, 1);
        MM_BANK2(24, 7, 3, 12, 24, 256, 2, 12, kL256_512, 256, 2, 2);
    }
#undef MM_BANK2
}

}  // namespace

void SanoGpu::run(const std::vector<GpuSegment> & segments) {
    if (segments.empty()) return;
    finish(launch(segments));
}

int SanoGpu::slots() const { return Impl::kSlots; }

int SanoGpu::launch(const std::vector<GpuSegment> & segments) {
    auto & m = *impl_;
    const int nseg = static_cast<int>(segments.size());
    if (nseg == 0) throw std::runtime_error("sano gpu: empty batch");
    if (nseg > 4096) throw std::runtime_error("sano gpu: too many segments in one batch");
    const int slot = m.next_slot;
    auto & sl = m.slots[slot];
    if (sl.busy) throw std::runtime_error("sano gpu: no free staging slot (finish the oldest batch first)");
    m.next_slot = (slot + 1) % Impl::kSlots;
    m.d_input = sl.d_input;
    m.d_pcm = sl.d_pcm;
    m.d_segs = sl.d_segs;
    m.d_tiles = sl.d_tiles;
    // ---- host packing: segment table, tile lists, frame inputs
    auto * h_segs = static_cast<Seg *>(sl.h_meta);
    auto * h_tiles = reinterpret_cast<Tile *>(static_cast<char *>(sl.h_meta) + 4096 * sizeof(Seg));
    int64_t total = 0;
    for (int i = 0; i < nseg; ++i) {
        h_segs[i] = {static_cast<int>(total), static_cast<int>(segments[i].frames)};
        total += segments[i].frames;
    }
    if (total > max_frames_) throw std::runtime_error("sano gpu: batch exceeds max_frames");
    int list_off[kListCount], list_n[kListCount];
    size_t nt = 0;
    for (int l = 0; l < kListCount; ++l) {
        list_off[l] = static_cast<int>(nt);
        for (int i = 0; i < nseg; ++i) {
            const int64_t T = segments[i].frames * kListRate[l];
            for (int64_t t0 = 0; t0 < T; t0 += kListTile[l]) {
                if (nt >= m.tiles_cap) throw std::runtime_error("sano gpu: tile capacity");
                h_tiles[nt++] = {i, static_cast<int>(t0)};
            }
        }
        list_n[l] = static_cast<int>(nt) - list_off[l];
    }
    for (int i = 0; i < nseg; ++i) {
        // segment-major [67][frames] blocks, packed back to back (matches the kernel layout)
        std::memcpy(sl.h_input + static_cast<size_t>(h_segs[i].frame_off) * 67, segments[i].frame_input,
                    static_cast<size_t>(segments[i].frames) * 67 * sizeof(float));
    }
    auto mark = [&](int s) {
        if (profile_) MM_HIP_CHECK(hipEventRecord(m.ev[s], m.stream));
    };
    mark(kStageUpload);
    MM_HIP_CHECK(hipMemcpyAsync(m.d_segs, h_segs, nseg * sizeof(Seg), hipMemcpyHostToDevice, m.stream));
    MM_HIP_CHECK(hipMemcpyAsync(m.d_tiles, h_tiles, nt * sizeof(Tile), hipMemcpyHostToDevice, m.stream));
    MM_HIP_CHECK(hipMemcpyAsync(m.d_input, sl.h_input, static_cast<size_t>(total) * 67 * sizeof(float),
                                hipMemcpyHostToDevice, m.stream));
    const Tile * L1 = m.d_tiles + list_off[kL1];
    const Tile * L8 = m.d_tiles + list_off[kL8];
    const Tile * L64 = m.d_tiles + list_off[kL64];
    const Tile * L256 = m.d_tiles + list_off[kL256];
    const Seg * S = m.d_segs;
    hipStream_t st = m.stream;

    if (m.kernels_v1) {
        // ---- frame-level acoustic stage (rate 1, 64 channels)
        mark(kStageFrame);
        conv_direct<67, 64, 1, 1, 64, 64, kEpiBias, 0><<<dim3(list_n[kL1], 1), 64, 0, st>>>(
            m.d_input, m.fa, nullptr, m.fin_proj.wT, m.fin_proj.b, L1, S, 1, 1.0F, 0);
        float * h = m.fa;
        float * other = m.fc;
        for (int i = 0; i < 4; ++i) {
            conv_direct<64, 64, 5, 1, 64, 64, kEpiSilu, 0><<<dim3(list_n[kL1], 1), 64, 0, st>>>(
                h, m.fb, nullptr, m.fb1[i].wT, m.fb1[i].b, L1, S, 1, 1.0F, 0);
            conv_direct<64, 64, 5, 1, 64, 64, kEpiScaleRes, 0><<<dim3(list_n[kL1], 1), 64, 0, st>>>(
                m.fb, other, h, m.fb2[i].wT, m.fb2[i].b, L1, S, 1, m.fb_scale[i], 0);
            std::swap(h, other);
        }
        conv_direct<64, 192, 1, 1, 64, 64, kEpiBias, 0><<<dim3(list_n[kL1], 3), 64, 0, st>>>(
            h, m.fb, nullptr, m.ac_out.wT, m.ac_out.b, L1, S, 1, 1.0F, 0);
        // ---- decoder.pre k7 192->192 (rate 1)
        mark(kStagePre);
        conv_direct<192, 192, 7, 1, 64, 64, kEpiBias, 0><<<dim3(list_n[kL1], 3), 64, 0, st>>>(
            m.fb, m.fc, nullptr, m.pre.wT, m.pre.b, L1, S, 1, 1.0F, 0);

        // ---- stage 0: up0 (192 -> 96, x8) + res0 bank at rate 8 (96 channels)
        mark(kStageUp0);
        convt_poly<192, 96, 8, 8, 64><<<dim3(list_n[kL1], 12), 64, 0, st>>>(m.fc, m.bx, m.up[0].wT, m.up[0].b, L1, S, 1);
        mark(kStageRes0);
    #define MM_BANK(CIN_, K_, D1_, D2_, COG_, TT_, LIST_, NY_, R_, STAGE_, BR_)                                         \
        conv_direct<CIN_, CIN_, K_, D1_, COG_, TT_, kEpiRes, 1><<<dim3(list_n[LIST_], NY_), TT_, 0, st>>>(                 \
            m.bx, m.by, m.bx, m.bank[STAGE_][BR_][0].wT, m.bank[STAGE_][BR_][0].b, m.d_tiles + list_off[LIST_], S, R_, 1.0F, \
            0);                                                                                                           \
        conv_direct<CIN_, CIN_, K_, D2_, COG_, TT_, kEpiResSum, 1><<<dim3(list_n[LIST_], NY_), TT_, 0, st>>>(              \
            m.by, m.bs, m.by, m.bank[STAGE_][BR_][1].wT, m.bank[STAGE_][BR_][1].b, m.d_tiles + list_off[LIST_], S, R_,     \
            1.0F, BR_)
        MM_BANK(96, 3, 1, 2, 48, 64, kL8, 2, 8, 0, 0);
        MM_BANK(96, 5, 2, 6, 48, 64, kL8, 2, 8, 0, 1);
        MM_BANK(96, 7, 3, 12, 48, 64, kL8, 2, 8, 0, 2);
        // ---- stage 1: up1 (96 -> 48, x8) + res1 bank at rate 64 (48 channels)
        mark(kStageUp1);
        convt_poly<96, 48, 8, 8, 64><<<dim3(list_n[kL8], 6), 64, 0, st>>>(m.bs, m.bx, m.up[1].wT, m.up[1].b, L8, S, 8);
        mark(kStageRes1);
        MM_BANK(48, 3, 1, 2, 48, 128, kL64, 1, 64, 1, 0);
        MM_BANK(48, 5, 2, 6, 48, 128, kL64, 1, 64, 1, 1);
        MM_BANK(48, 7, 3, 12, 48, 128, kL64, 1, 64, 1, 2);
        // ---- stage 2: up2 (48 -> 24, x4) + res2 bank at rate 256 (24 channels)
        mark(kStageUp2);
        convt_poly<48, 24, 4, 8, 128><<<dim3(list_n[kL64], 3), 128, 0, st>>>(m.bs, m.bx, m.up[2].wT, m.up[2].b, L64, S, 64);
        mark(kStageRes2);
        MM_BANK(24, 3, 1, 2, 24, 256, kL256, 1, 256, 2, 0);
        MM_BANK(24, 5, 2, 6, 24, 256, kL256, 1, 256, 2, 1);
        MM_BANK(24, 7, 3, 12, 24, 256, kL256, 1, 256, 2, 2);
    #undef MM_BANK
    } else if (total <= m.small_frames) {
        launch_v2<true>(m, st, list_off, list_n, profile_);
    } else {
        launch_v2<false>(m, st, list_off, list_n, profile_);
    }
    // ---- post: lrelu(0.01) -> conv k7 24->1 -> tanh -> int16
    mark(kStagePost);
    if (m.debug_wave && m.d_wave_dbg == nullptr) MM_HIP_CHECK(hipMalloc(&m.d_wave_dbg, 256 * max_frames_ * sizeof(float)));
    post_pcm<24, 7, 256><<<dim3(list_n[kL256], 1), 256, 0, st>>>(m.bs, m.d_pcm, m.debug_wave ? m.d_wave_dbg : nullptr,
                                                                  m.post.wT, m.post.b, L256, S);
    MM_HIP_CHECK(hipGetLastError());
    mark(kStageDownload);
    MM_HIP_CHECK(hipMemcpyAsync(sl.h_pcm, m.d_pcm, static_cast<size_t>(total) * 256 * sizeof(int16_t),
                                hipMemcpyDeviceToHost, st));
    if (profile_) MM_HIP_CHECK(hipEventRecord(m.ev[kStageCount], st));
    MM_HIP_CHECK(hipEventRecord(sl.done, st));
    sl.segs = segments;
    sl.frame_off.resize(static_cast<size_t>(nseg));
    for (int i = 0; i < nseg; ++i) sl.frame_off[static_cast<size_t>(i)] = h_segs[i].frame_off;
    sl.busy = true;
    return slot;
}

bool SanoGpu::ready(int slot) {
    auto & sl = impl_->slots[slot];
    const hipError_t q = hipEventQuery(sl.done);
    if (q == hipSuccess) return true;
    if (q != hipErrorNotReady) MM_HIP_CHECK(q);
    return false;
}

void SanoGpu::finish(int slot) {
    auto & m = *impl_;
    auto & sl = m.slots[slot];
    if (!sl.busy) throw std::runtime_error("sano gpu: finish on an idle slot");
    sl.busy = false;  // also on error: the stream is unusable then anyway
    if (m.sync_mode == 0) {
        MM_HIP_CHECK(hipEventSynchronize(sl.done));
    } else {
        // Blocking waits busy-wait on this platform; polling with short sleeps frees the core for the request
        // threads (front end + host stages) at a cost of <= ~0.1 ms of completion latency.
        for (;;) {
            const hipError_t q = hipEventQuery(sl.done);
            if (q == hipSuccess) break;
            if (q != hipErrorNotReady) MM_HIP_CHECK(q);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    for (size_t i = 0; i < sl.segs.size(); ++i)
        std::memcpy(sl.segs[i].pcm_out, sl.h_pcm + static_cast<size_t>(sl.frame_off[i]) * 256,
                    static_cast<size_t>(sl.segs[i].frames) * 256 * sizeof(int16_t));
    if (profile_) {
        for (int s = 0; s < kStageCount; ++s) {
            float ms = 0.0F;
            MM_HIP_CHECK(hipEventElapsedTime(&ms, m.ev[s], m.ev[s + 1]));
            last_stage_ms[s] = ms;
        }
    }
}

void SanoGpu::set_debug_wave(bool on) { impl_->debug_wave = on; }

std::vector<float> SanoGpu::debug_waveform(int64_t total_samples) {
    auto & m = *impl_;
    if (!m.debug_wave || m.d_wave_dbg == nullptr) throw std::runtime_error("sano gpu: debug wave not enabled");
    std::vector<float> out(static_cast<size_t>(total_samples));
    MM_HIP_CHECK(hipMemcpy(out.data(), m.d_wave_dbg, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    return out;
}

}  // namespace vc::sano
