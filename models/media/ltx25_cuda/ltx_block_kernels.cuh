// Fused kernels for one LTX-2.5 audio-video transformer block, written from Lightricks' reference (LTX-2 c3a7efb,
// model/transformer/). Precision: weights exactly as stored, Q8_0 or BF16; their inputs int8 with one F32 scale per
// 32 values, or BF16; residual stream, norms, modulation, bias, gates, GELU and all GEMM sums in F32 (a BF16 GEMM
// rounds its finished sums to BF16, as the reference does); attention takes F16 q/k/v and sums in F32 (softmax in
// F32, probabilities rounded to F16). Token n = batch * tokens_per_item + t.
// Every GEMM epilogue sees whole Q8_0 blocks (32 consecutive output rows of one token).
#pragma once
#ifdef __HIP__
// Radeon: Q8_0, Q4_K and Q5_K weights, widened to F16 for each multiplication, F16 inputs and F32 sums.
#include "hip_core.cuh"
#include "ltx_wmma.cuh"
using bf16 = void;
#else
#include "tensor_core.cuh"
#include <cuda_bf16.h>
using bf16 = __nv_bfloat16;
inline int row_stride(int K) { return K; }
#endif

// value(n, d) = table[d] + modulation[row(n)][d]: Lightricks' get_ada_values without materialising one row per token
struct Ada {
    const float *t = nullptr, *m = nullptr;
    int stride = 0;
    const int* idx = nullptr;
    __device__ __forceinline__ const float* mod(int n) const { return m + (size_t)idx[n] * stride; }
};

__device__ __forceinline__ void rd32(float (&v)[32], const float* p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 a = ((const float4*)p)[i];
        v[i * 4] = a.x;
        v[i * 4 + 1] = a.y;
        v[i * 4 + 2] = a.z;
        v[i * 4 + 3] = a.w;
    }
}
__device__ __forceinline__ void put4(half* p, float4 v) {
    const half2 l = __floats2half2_rn(v.x, v.y), h = __floats2half2_rn(v.z, v.w);
    *(uint2*)p = make_uint2(*(const uint32_t*)&l, *(const uint32_t*)&h);
}
#ifndef __HIP__
// Quantize 32 values (scale = absmax / 127, as ggml's Q8_1 blocks) straight into the layout the next GEMM reads. k32 =
// block index in the token.
__device__ __forceinline__ void store(XStage* X, int D, int n, int k32, const float (&v)[32]) {
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) mx = fmaxf(mx, fabsf(v[i]));
    // The last 2 of the scale's 24 significant bits are cleared: then 1.5*2^23 * d, which ltx_gemm subtracts, is exact.
    const float d = __int_as_float(__float_as_int(mx / 127.f) & ~3), id = d > 0.f ? 1.f / d : 0.f;
    XStage& s = X[(size_t)(n >> 7) * (D / 64) + (k32 >> 1)];
    const int r = n & 127, b = k32 & 1;
    s.s[r][b] = d;
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        auto q = [&](float t) { return (uint32_t)max(-127, min(127, (int)rintf(t * id))) & 255u; };
        o[i] = q(v[i * 4]) | q(v[i * 4 + 1]) << 8 | q(v[i * 4 + 2]) << 16 | q(v[i * 4 + 3]) << 24;
    }
    *(uint4*)&s.v[swz(r, b * 2)] = make_uint4(o[0], o[1], o[2], o[3]);
    *(uint4*)&s.v[swz(r, b * 2 + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
}
// The BF16 GEMMs run on cuBLAS, which reads plain rows of D values.
__device__ __forceinline__ void store(bf16* X, int D, int n, int k32, const float (&v)[32]) {
    uint4* p = (uint4*)(X + (size_t)n * D + k32 * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(v[i * 8 + j * 2], v[i * 8 + j * 2 + 1]);
            o[j] = *(const uint32_t*)&h;
        }
        p[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

__device__ __forceinline__ float4 load4(const bf16* p) {  // a BF16 value is the upper half of an F32
    const uint2 v = *(const uint2*)p;
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                       __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ float4 put4(bf16* p, float4 v) {  // returns what p then holds
    const __nv_bfloat162 l = __floats2bfloat162_rn(v.x, v.y), h = __floats2bfloat162_rn(v.z, v.w);
    const uint2 u = make_uint2(*(const uint32_t*)&l, *(const uint32_t*)&h);
    *(uint2*)p = u;
    return load4((const bf16*)&u);
}
__device__ __forceinline__ float get(const bf16* p) { return __bfloat162float(*(const __nv_bfloat16*)p); }
__device__ __forceinline__ void put(bf16* p, float v) { *(__nv_bfloat16*)p = __float2bfloat16_rn(v); }
using RowState = bf16;
#else
using RowState = float;
#endif
// RowState: the state and the outputs of GEMMs in blocks with plain rows. BF16 with BF16 weights, F32 on Radeon.
__device__ __forceinline__ float4 load4(const float* p) { return *(const float4*)p; }
__device__ __forceinline__ float4 put4(float* p, float4 v) { return *(float4*)p = v; }
__device__ __forceinline__ float get(const float* p) { return *p; }
__device__ __forceinline__ void put(float* p, float v) { *p = v; }

// ---- 1. RMS norm + (1 + scale) * x + shift, up to two differently modulated outputs of the same input ----
struct NormOut {
    Ada scale, shift;
    void* out;  // X
};
#ifndef __HIP__
template <class X, bool NORM>
__global__ __launch_bounds__(128) void ltx_norm_mod(const float* __restrict__ x, int D, int nout, NormOut o0,
                                                    NormOut o1) {
    __shared__ float part[4];
    const int n = blockIdx.x, i = threadIdx.x;
    const bool on = i * 32 < D;
    float v[32], ms = 0.f, inv = 1.f;
    if (on) rd32(v, x + (size_t)n * D + i * 32);
    if (NORM) {
        if (on)
#pragma unroll
            for (int j = 0; j < 32; ++j) ms = fmaf(v[j], v[j], ms);
#pragma unroll
        for (int s = 16; s; s >>= 1) ms += __shfl_xor_sync(~0u, ms, s);
        if ((i & 31) == 0) part[i >> 5] = ms;
        __syncthreads();
        inv = rsqrtf((part[0] + part[1] + part[2] + part[3]) / D + 1e-6f);
    }
    if (!on) return;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (o >= nout) break;
        const NormOut& a = o ? o1 : o0;
        const float *c0 = a.scale.t + i * 32, *c1 = a.scale.mod(n) + i * 32, *h0 = a.shift.t + i * 32,
                    *h1 = a.shift.mod(n) + i * 32;
        float y[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 s0 = ((const float4*)c0)[j], s1 = ((const float4*)c1)[j], t0 = ((const float4*)h0)[j],
                         t1 = ((const float4*)h1)[j];
            y[j * 4] = fmaf(v[j * 4] * inv, 1.f + (s0.x + s1.x), t0.x + t1.x);
            y[j * 4 + 1] = fmaf(v[j * 4 + 1] * inv, 1.f + (s0.y + s1.y), t0.y + t1.y);
            y[j * 4 + 2] = fmaf(v[j * 4 + 2] * inv, 1.f + (s0.z + s1.z), t0.z + t1.z);
            y[j * 4 + 3] = fmaf(v[j * 4 + 3] * inv, 1.f + (s0.w + s1.w), t0.w + t1.w);
        }
        store((X*)a.out, D, n, i, y);
    }
}
#endif

// ---- 2. GEMM epilogues ----
// Each has two forms: for 32 values of a row, and for 4, whose loads are a call of their own.
// rows = [Q][K][V][gate], any of them absent (offset < 0): q and k stay F32 (their RMS norm needs the whole row), v
// goes to F16 [batch*head][t][d]
struct EpiProj {
    int oq, ok, ov, og, D, DH, T;
    float *q, *k, *g;
    half* v;
    const float* bias;
    __device__ __forceinline__ void operator()(int m, int n, float (&y)[32]) const {
        float b[32];
        rd32(b, bias + m);
#pragma unroll
        for (int i = 0; i < 32; ++i) y[i] += b[i];
        float* f = nullptr;
        if (og >= 0 && m >= og) {
            f = g + (size_t)n * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) y[i] = 2.f / (1.f + expf(-y[i]));
        } else if (ov >= 0 && m >= ov) {
            const int d = m - ov, h = d / DH, H = D / DH;
            half2* p = (half2*)(v + ((size_t)((n / T) * H + h) * T + n % T) * DH + d % DH);
#pragma unroll
            for (int i = 0; i < 16; ++i) p[i] = __floats2half2_rn(y[i * 2], y[i * 2 + 1]);
            return;
        } else if (ok >= 0 && m >= ok)
            f = k + (size_t)n * D + m - ok;
        else
            f = q + (size_t)n * D + m - oq;
#pragma unroll
        for (int i = 0; i < 8; ++i) ((float4*)f)[i] = make_float4(y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
    }
    // the same for 4 values
    struct Loaded {
        float4 b;
    };
    __device__ __forceinline__ Loaded load(int m, int) const { return {*(const float4*)(bias + m)}; }
    __device__ __forceinline__ void operator()(int m, int n, float4 y, const Loaded& in) const {
        const float4 b = in.b;
        y = make_float4(y.x + b.x, y.y + b.y, y.z + b.z, y.w + b.w);
        float* f = q + (size_t)n * D + m - oq;
        if (og >= 0 && m >= og) {
            f = g + (size_t)n * 32 + m - og;
            y = make_float4(2.f / (1.f + expf(-y.x)), 2.f / (1.f + expf(-y.y)), 2.f / (1.f + expf(-y.z)),
                            2.f / (1.f + expf(-y.w)));
        } else if (ov >= 0 && m >= ov) {
            const int d = m - ov, h = d / DH, H = D / DH;
#ifdef __HIP__
            put_value(v + (size_t)((n / T) * H + h) * key_rows(T) * DH, DH, n % T, d % DH, y);
#else
            put4(v + ((size_t)((n / T) * H + h) * T + n % T) * DH + d % DH, y);
#endif
            return;
        } else if (ok >= 0 && m >= ok)
            f = k + (size_t)n * D + m - ok;
        *(float4*)f = y;
    }
};
// x += (y + bias) * gate. All loads come before the first store: alternating 16-byte loads and stores of the same rows
// cost 4x (1464 vs 349 us)
struct EpiResid {
    void* x;  // the state: F32 with Q8_0 weights; BF16, as in the reference, with BF16 weights
    int D;
    const float* bias;
    Ada gate;
    __device__ __forceinline__ void operator()(int m, int n, float (&y)[32]) const {
        float4 *p = (float4*)((float*)x + (size_t)n * D + m), a[8], w[8];
        const float4 *t = (const float4*)(gate.t + m), *g = (const float4*)(gate.mod(n) + m),
                     *b = (const float4*)(bias + m);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = p[i];
            const float4 u = t[i], v = g[i];
            w[i] = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            if (bias) {
                const float4 c = b[i];
                y[i * 4] += c.x;
                y[i * 4 + 1] += c.y;
                y[i * 4 + 2] += c.z;
                y[i * 4 + 3] += c.w;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            p[i] = make_float4(fmaf(y[i * 4], w[i].x, a[i].x), fmaf(y[i * 4 + 1], w[i].y, a[i].y),
                               fmaf(y[i * 4 + 2], w[i].z, a[i].z), fmaf(y[i * 4 + 3], w[i].w, a[i].w));
    }
    // the same for 4 values of a plain row; returns what the state then holds
    struct Loaded {
        float4 a, t, g, b;
    };
    __device__ __forceinline__ Loaded load(int m, int n) const {
        return {load4((const RowState*)x + (size_t)n * D + m), *(const float4*)(gate.t + m),
                *(const float4*)(gate.mod(n) + m), bias ? *(const float4*)(bias + m) : make_float4(0.f, 0.f, 0.f, 0.f)};
    }
    __device__ __forceinline__ float4 operator()(int m, int n, float4 y, const Loaded& in) const {
        const float4 a = in.a, t = in.t, g = in.g, b = in.b;
        if (bias) y = make_float4(y.x + b.x, y.y + b.y, y.z + b.z, y.w + b.w);
        return put4((RowState*)x + (size_t)n * D + m,
                    make_float4(fmaf(y.x, t.x + g.x, a.x), fmaf(y.y, t.y + g.y, a.y), fmaf(y.z, t.z + g.z, a.z),
                                fmaf(y.w, t.w + g.w, a.w)));
    }
};
// GELU (tanh form) then quantize for the second feed-forward GEMM: the wide F32 intermediate never touches memory
template <class X>
struct EpiGelu {
    X* out;
    int D;
    const float* bias;
    __device__ __forceinline__ void operator()(int m, int n, float (&y)[32]) const {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float a = bias ? y[i] + bias[m + i] : y[i];
            y[i] = 0.5f * a * (1.f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a)));
        }
        store(out, D, n, m >> 5, y);
    }
    struct Loaded {
        float4 b;
    };
    __device__ __forceinline__ Loaded load(int m, int) const {
        return {bias ? *(const float4*)(bias + m) : make_float4(0.f, 0.f, 0.f, 0.f)};
    }
    __device__ __forceinline__ void operator()(int m, int n, float4 y, const Loaded& in) const {
        const auto gelu = [](float a) {
            return 0.5f * a * (1.f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a)));
        };
        const float4 b = in.b;
        put4(out + (size_t)n * D + m, make_float4(gelu(y.x + b.x), gelu(y.y + b.y), gelu(y.z + b.z), gelu(y.w + b.w)));
    }
};

// ---- 3. Q8_0 GEMM ----
#ifndef __HIP__
// 128 rows x 128 tokens per CTA, 8 warps of 64x32. On RTX 50 cards (compute capability 12.0) a 9th warp issues hardware
// bulk copies. On older cards every thread loads its share of a stage with cp.async.
constexpr int kGemmST = 3;
#if __CUDA_ARCH__ >= 1200
constexpr int kGemmMaxThreads = 288;
#else
constexpr int kGemmMaxThreads = 256;
#endif
struct GemmSh {
    union {
        struct {
            WStage w[kGemmST];
            XStage x[kGemmST];
        } s;
        float ep[8][32][64];
    };
    uint64_t full[kGemmST], empty[kGemmST];
};
template <class Epi>
__global__ __launch_bounds__(kGemmMaxThreads, 1) void ltx_gemm(const WStage* __restrict__ W,
                                                               const XStage* __restrict__ X, int M, int N, int K,
                                                               Epi epi) {
    constexpr int ST = kGemmST;
    extern __shared__ __align__(16) char sm_[];
    GemmSh& s = *(GemmSh*)sm_;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nk = K / 64;
    const WStage* gw = W + (size_t)blockIdx.x * nk;
    const XStage* gx = X + (size_t)blockIdx.y * nk;
#if __CUDA_ARCH__ >= 1200
    if (tid == 0)
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mb_init(&s.full[i], 1);
            mb_init(&s.empty[i], 8);
        }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0)
            for (int k = 0; k < nk; ++k) {
                const int i = k % ST;
                if (k >= ST) mb_wait(&s.empty[i], (k / ST - 1) & 1);
                mb_expect(&s.full[i], sizeof(WStage) + sizeof(XStage));
                bulk(&s.s.w[i], gw + k, sizeof(WStage), &s.full[i]);
                bulk(&s.s.x[i], gx + k, sizeof(XStage), &s.full[i]);
            }
        __syncthreads();
        return;
    }
#else
    auto load = [&](int k) {
        char *dw = (char*)&s.s.w[k % ST], *dx = (char*)&s.s.x[k % ST];
        const char *pw = (const char*)(gw + k), *px = (const char*)(gx + k);
#pragma unroll
        for (int i = tid; i < (int)sizeof(WStage) / 16; i += 256) cpa16(dw + i * 16, pw + i * 16);
#pragma unroll
        for (int i = tid; i < (int)sizeof(XStage) / 16; i += 256) cpa16(dx + i * 16, px + i * 16);
        cpa_commit();
    };
#pragma unroll
    for (int k = 0; k < ST - 1; ++k) load(k);  // every K here is >= 2048, i.e. 32 stages
#endif
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32, r8 = lane >> 2, c4 = lane & 3, l8 = lane & 7,
              l16 = (lane >> 3) & 1, l32 = lane >> 4;
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
    int magic[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(magic[i]) : "n"(kMagicI));
    for (int k = 0; k < nk; ++k) {
        const int st = k % ST;
#if __CUDA_ARCH__ >= 1200
        mb_wait(&s.full[st], (k / ST) & 1);
#else
        cpa_wait<ST - 2>();
        __syncthreads();
        if (k + ST - 1 < nk)
            load(k + ST - 1);
        else
            cpa_commit();
#endif
        const WStage& w = s.s.w[st];
        const XStage& x = s.s.x[st];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t wf[4][4];
            float dw[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ldm4(wf[i], &w.v[swz(wm + i * 16 + l8 + l16 * 8, b * 2 + l32)]);
                dw[i][0] = __half2float(w.s[wm + i * 16 + r8][b]);
                dw[i][1] = __half2float(w.s[wm + i * 16 + r8 + 8][b]);
            }
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                uint32_t xf[4];
                ldm4(xf, &x.v[swz(wn + j * 8 + l8 + l32 * 8, b * 2 + l16)]);
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int n = wn + (j + jj) * 8 + 2 * c4;
                    const float d0 = x.s[n][b], d1 = x.s[n + 1][b], e0 = -kMagicF * d0, e1 = -kMagicF * d1;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int c[4];
                        mma_i8(c, wf[i], xf[jj * 2], xf[jj * 2 + 1], magic);
                        float* a = acc[i][j + jj];
                        a[0] = fmaf(fmaf(__int_as_float(c[0]), d0, e0), dw[i][0], a[0]);
                        a[1] = fmaf(fmaf(__int_as_float(c[1]), d1, e1), dw[i][0], a[1]);
                        a[2] = fmaf(fmaf(__int_as_float(c[2]), d0, e0), dw[i][1], a[2]);
                        a[3] = fmaf(fmaf(__int_as_float(c[3]), d1, e1), dw[i][1], a[3]);
                    }
                }
            }
        }
#if __CUDA_ARCH__ >= 1200
        __syncwarp();
        if (lane == 0) mb_arrive(&s.empty[st]);
#endif
    }
    __syncthreads();  // the operand buffers are free now: reuse them to hand each thread whole 32-row blocks
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) s.ep[warp][j * 8 + 2 * c4 + (l & 1)][i * 16 + r8 + (l >> 1) * 8] = acc[i][j][l];
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = blockIdx.x * 128 + wm + h * 32, n = blockIdx.y * 128 + wn + lane;
        if (m < M && n < N) {
            float y[32];
            rd32(y, &s.ep[warp][lane][h * 32]);
            epi(m, n, y);
        }
    }
}
// Threads per block for the code that the driver picked for this card, which can be older than the card.
inline int gemm_threads() {
    static const int threads = [] {
        cudaFuncAttributes built{};
        return cudaFuncGetAttributes(&built, ltx_gemm<EpiProj>) == cudaSuccess && built.ptxVersion >= 120 ? 288 : 256;
    }();
    return threads;
}
#endif
// The epilogue of a BF16 GEMM whose F32 output y[n][M] cuBLAS has written, for the rows from m0 on. Neighbouring
// threads take neighbouring float4s, so one load of a warp touches 4 cache lines. With 32 values in a row for each
// thread, as in Q8_0 blocks, it touches 32: EpiResid then ran at 690 instead of 2020 GB/s on an RTX PRO 6000.
template <class Epi>
__global__ __launch_bounds__(128) void ltx_epilogue(const RowState* __restrict__ y, int M, int m0, Epi epi) {
    for (int m = m0 + threadIdx.x * 4; m < M; m += blockDim.x * 4)
        epi(m, blockIdx.x, load4(y + (size_t)blockIdx.x * M + m), epi.load(m, blockIdx.x));
}

// ---- 4. RMS norm (learned weight) + split rotary embedding + round to F16 [batch*head][t][d] ----
// q and k in one launch
struct NormRope {
    const void* in;  // F32 for Q8_0 weights, else RowState
    const float *w, *cs, *sn;
    half* out;
    int N, T;                     // N tokens in all, T per batch item
    int row;                      // values from one token of in to the next
    const float* bias = nullptr;  // added first
};
#ifndef __HIP__
template <int DH>
__global__ __launch_bounds__(128) void ltx_qk_norm_rope(NormRope q, NormRope k, int D) {
    __shared__ float part[4];
    const bool isq = blockIdx.x < q.N;
    const int n = isq ? blockIdx.x : blockIdx.x - q.N;
    struct {
        const void* in;
        const float *w, *cs, *sn, *bias;
        half* out;
        int T, row;
    } r;  // by value: a reference would put both arguments on the stack
    r = {isq ? q.in : k.in,     isq ? q.w : k.w,     isq ? q.cs : k.cs, isq ? q.sn : k.sn,
         isq ? q.bias : k.bias, isq ? q.out : k.out, isq ? q.T : k.T,   isq ? q.row : k.row};
    constexpr int P = DH / 8, P4 = P / 4;
    const int p0 = threadIdx.x * P, h2 = DH / 2, h = p0 / h2, o = p0 % h2, H = D / DH,
              t = n % r.T;  // H is 32, so D / 256 = DH / 8 rotation pairs (d, d + DH/2) per thread: 16 or 8
    const float4 *a = (const float4*)((const float*)r.in + (size_t)n * r.row + h * DH + o),
                 *wa = (const float4*)(r.w + h * DH + o);
    const size_t f = ((size_t)h * r.T + t) * h2 + o;
    float x[P], y[P], c[P], s[P], ms = 0.f;
    auto rd = [&](float* d, const float4* p) {
        const float4 v = *p;
        d[0] = v.x;
        d[1] = v.y;
        d[2] = v.z;
        d[3] = v.w;
    };
#pragma unroll
    for (int i = 0; i < P4; ++i) {
        rd(x + i * 4, a + i);
        rd(y + i * 4, a + i + h2 / 4);
        if (r.cs) {
            rd(c + i * 4, (const float4*)(r.cs + f) + i);
            rd(s + i * 4, (const float4*)(r.sn + f) + i);
        }
    }
#pragma unroll
    for (int i = 0; i < P; ++i) {
        if (r.bias) {
            x[i] += r.bias[h * DH + o + i];
            y[i] += r.bias[h * DH + o + h2 + i];
        }
        ms = fmaf(x[i], x[i], fmaf(y[i], y[i], ms));
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) ms += __shfl_xor_sync(~0u, ms, i);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ms;
    __syncthreads();
    const float inv = rsqrtf((part[0] + part[1] + part[2] + part[3]) / D + 1e-6f);
#pragma unroll
    for (int i = 0; i < P4; ++i) {
        float u[4], v[4];
        rd(u, wa + i);
        rd(v, wa + i + h2 / 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = i * 4 + j;
            const float g = x[e] * inv * u[j], b = y[e] * inv * v[j];
            x[e] = r.cs ? g * c[e] - b * s[e] : g;
            y[e] = r.cs ? b * c[e] + g * s[e] : b;
        }
    }
    half2* z = (half2*)(r.out + ((size_t)((n / r.T) * H + h) * r.T + t) * DH + o);
#pragma unroll
    for (int i = 0; i < P / 2; ++i) {
        z[i] = __floats2half2_rn(x[i * 2], x[i * 2 + 1]);
        z[i + h2 / 2] = __floats2half2_rn(y[i * 2], y[i * 2 + 1]);
    }
}

// ---- 5. Attention: F16 operands, F32 sums, gate per head, output stored for to_out ----
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}
constexpr int kAttnST = 2;
template <int DH>
struct AttnSh {
    union {
        struct {
            half k[kAttnST][64][DH], v[kAttnST][64][DH];
        } s;
        half q[128][DH];
        float ep[8][16][DH];
    };
};
// The end of an attention kernel: divides by the softmax sums, multiplies by the gate and stores.
template <class X, int DH>
__device__ __forceinline__ void attn_store(float (&ep)[8][16][DH], const float* o, float (&sum)[2],
                                           const float* __restrict__ gate, X* __restrict__ out, int Tq, int H) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q0 = blockIdx.x * 128, bh = blockIdx.y, r8 = lane >> 2,
              c4 = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        sum[h] += __shfl_xor_sync(~0u, sum[h], 1);
        sum[h] += __shfl_xor_sync(~0u, sum[h], 2);
        sum[h] = 1.f / sum[h];
    }
#pragma unroll
    for (int j = 0; j < DH / 8; ++j)
#pragma unroll
        for (int l = 0; l < 4; ++l) ep[warp][r8 + (l >> 1) * 8][j * 8 + 2 * c4 + (l & 1)] = o[j * 4 + l] * sum[l >> 1];
    __syncwarp();
    const int r = lane & 15, t = q0 + warp * 16 + r, b = bh / H, h = bh % H;
    if (t < Tq) {
        const int n = b * Tq + t;
        const float g = gate[(size_t)n * H + h];
#pragma unroll
        for (int c = lane >> 4; c < DH / 32; c += 2) {
            float y[32];
            rd32(y, &ep[warp][r][c * 32]);
#pragma unroll
            for (int i = 0; i < 32; ++i) y[i] *= g;
            store(out, H * DH, n, h * (DH / 32) + c, y);
        }
    }
}

// ---- 5b. Attention on compute capability 9.0: WGMMA ----
// The same sums as ltx_attn, bit for bit. WGMMA (PTX ISA 9.7.17) reads its operands straight from shared memory and one
// instruction serves 4 warps, so K and V are read once for 64 queries instead of once for 16, and no thread issues
// loads for them. Only code built for sm_90a has it; the launch size is chosen by attn_shared().
template <int DH>
struct alignas(1024) AttnSh90 {
    // 128-byte swizzle: 64 columns of 8 rows are one 1 KB unit, and the 16-byte columns of row r are XORed with r & 7
    half q[2][DH / 64][64][64];
    union {
        struct {
            half k[kAttnST][DH / 64][64][64], v[kAttnST][DH / 64][64][64];
        } s;
        float ep[8][16][DH];
    };
};
#ifdef __CUDA_ARCH_FEAT_SM90_ALL
constexpr int kAttnBlocks = 2;  // on one SM at the same time: 128 registers a thread
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_finish() {
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
}
// Matrix descriptor (PTX ISA 9.7.17.5.1.2.2). lead: bytes to the next 64 values of a row, only for a transposed B.
// The next 8 rows are 1 KB further.
__device__ __forceinline__ uint64_t wg_desc(const void* p, uint32_t lead = 16) {
    return (uint64_t)((sh(p) & 0x3FFFF) >> 4) | (uint64_t)(lead >> 4) << 16 | (uint64_t)(1024 >> 4) << 32 | 1ull << 62;
}
#define LTX_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define LTX_D16(i) LTX_D4(i), LTX_D4(i + 4), LTX_D4(i + 8), LTX_D4(i + 12)
#define LTX_D32(i) LTX_D16(i), LTX_D16(i + 16)
#define LTX_R32 \
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " \
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define LTX_R64 LTX_R32 \
    ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, " \
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
// d[64][64] (+)= q[64][16] k[64][16]^T
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t q, uint64_t k, bool add) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {" LTX_R32
                 "}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : LTX_D32(0)
                 : "l"(q), "l"(k), "r"((int)add));
}
// d[64][DH] += p[64][16] v[16][DH]
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&p)[4], uint64_t v) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {" LTX_R32
                 "}, {%32, %33, %34, %35}, %36, 1, 1, 1, 1;"
                 : LTX_D32(0)
                 : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(v));
}
__device__ __forceinline__ void wg_pv(float (&d)[64], const uint32_t (&p)[4], uint64_t v) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {" LTX_R64
                 "}, {%64, %65, %66, %67}, %68, 1, 1, 1, 1;"
                 : LTX_D32(0), LTX_D32(32)
                 : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(v));
}
template <class X, int DH>
__device__ __forceinline__ void attn90(AttnSh90<DH>& s, const half* __restrict__ Q, const half* __restrict__ Kp,
                                       const half* __restrict__ V, const float* __restrict__ gate, X* __restrict__ out,
                                       int Tq, int Tk, int H) {
    constexpr int NC = DH / 8, KK = DH / 16, NJ = DH / 8;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = tid >> 7, q0 = blockIdx.x * 128,
              bh = blockIdx.y, nst = (Tk + 63) / 64, r8 = lane >> 2, c4 = lane & 3;
    const half *gq = Q + (size_t)bh * Tq * DH, *gk = Kp + (size_t)bh * Tk * DH, *gv = V + (size_t)bh * Tk * DH;
#pragma unroll
    for (int i = tid; i < 128 * NC; i += 256) {
        const int r = i / NC, c = i % NC;
        cpa16(&s.q[r >> 6][c >> 3][r & 63][((c & 7) ^ (r & 7)) * 8], gq + (size_t)min(q0 + r, Tq - 1) * DH + c * 8);
    }
    // This thread copies the 16-byte column c0 of the rows r0, r0 + RS, ..., so its addresses are one address plus
    // constants. From a loop over all pieces the compiler computed each address, 280 of a stage's 650 instructions.
    constexpr int RS = 256 / NC, kStage = 64 * DH;
    const int c0 = tid % NC, r0 = tid / NC;
    half* const d0 = &s.s.k[0][c0 >> 3][r0][((c0 & 7) ^ (r0 & 7)) * 8];
    auto load = [&](int k) {
        half *dk = d0 + k % kAttnST * kStage, *dv = dk + kAttnST * kStage;
        if ((k + 1) * 64 <= Tk) {
            const size_t g = (size_t)(k * 64 + r0) * DH + c0 * 8;
            const half *pk = gk + g, *pv = gv + g;
#pragma unroll
            for (int i = 0; i < 64; i += RS) {
                cpa16(dk + i * 64, pk + i * DH);
                cpa16(dv + i * 64, pv + i * DH);
            }
        } else {  // rows past the end repeat the last one, and the softmax leaves them out
#pragma unroll
            for (int i = 0; i < 64; i += RS) {
                const size_t g = (size_t)min(k * 64 + r0 + i, Tk - 1) * DH + c0 * 8;
                cpa16(dk + i * 64, gk + g);
                cpa16(dv + i * 64, gv + g);
            }
        }
        cpa_commit();
    };
    const uint64_t dq = wg_desc(&s.q[wg][0][0][0]);
    float o[NJ * 4], mx[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NJ * 4; ++i) o[i] = 0.f;
    const float scale = 1.4426950408889634f / sqrtf((float)DH);  // as in ltx_attn
    load(0);
    for (int k = 0; k < nst; ++k) {
        cpa_wait<0>();
        asm volatile("fence.proxy.async;" ::: "memory");  // what the threads copied is visible to WGMMA
        __syncthreads();
        if (k + 1 < nst) load(k + 1);
        const uint64_t dk = wg_desc(&s.s.k[k % kAttnST][0][0][0]),
                       dv = wg_desc(&s.s.v[k % kAttnST][0][0][0], sizeof s.s.v[0][0]);
        float c[32];
        wg_fence();
#pragma unroll
        for (int i = 0; i < KK; ++i) {  // 16 columns each: 32 bytes further, or in the next unit of 64 x 64
            const int at = ((i >> 2) * (int)sizeof s.q[0][0] + (i & 3) * 32) >> 4;
            wg_qk(c, dq + at, dk + at, i > 0);
        }
        wg_finish();
        const bool tail = (k + 1) * 64 > Tk;
        float nm[2] = {mx[0], mx[1]}, ns[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            c[j] *= scale;
            if (tail && k * 64 + (j >> 2) * 8 + 2 * c4 + (j & 1) >= Tk) c[j] = -1e30f;
        }
        uint32_t pf[4][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) nm[h] = fmaxf(nm[h], fmaxf(c[j * 4 + h * 2], c[j * 4 + h * 2 + 1]));
            nm[h] = fmaxf(nm[h], __shfl_xor_sync(~0u, nm[h], 1));
            nm[h] = fmaxf(nm[h], __shfl_xor_sync(~0u, nm[h], 2));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = ex2(c[j * 4 + h * 2] - nm[h]), b = ex2(c[j * 4 + h * 2 + 1] - nm[h]);
                ns[h] += a + b;
                pf[j >> 1][(j & 1) * 2 + h] = pack2(a, b);
            }
            const float f = ex2(mx[h] - nm[h]);
            sum[h] = fmaf(sum[h], f, ns[h]);
            mx[h] = nm[h];
#pragma unroll
            for (int i = 0; i < NJ; ++i) {
                o[i * 4 + h * 2] *= f;
                o[i * 4 + h * 2 + 1] *= f;
            }
        }
        wg_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) wg_pv(o, pf[i], dv + (i * 16 * 128 >> 4));
        wg_finish();
    }
    __syncthreads();  // attn_store writes over the last stage
    attn_store<X, DH>(s.ep, o, sum, gate, out, Tq, H);
}
#else
constexpr int kAttnBlocks = 1;
#endif

// ---- 5c. Attention elsewhere: mma.sync ----
// CTA: 128 queries of one head, 8 warps of 16; 64 keys per stage. Row r's 16-byte columns are XORed with r so that
// ldmatrix hits all banks.
template <class X, int DH>
__global__ __launch_bounds__(256, kAttnBlocks) void ltx_attn(const half* __restrict__ Q, const half* __restrict__ Kp,
                                                   const half* __restrict__ V, const float* __restrict__ gate,
                                                   X* __restrict__ out, int Tq, int Tk, int H) {
#ifdef __CUDA_ARCH_FEAT_SM90_ALL
    extern __shared__ __align__(1024) char sm_[];
    attn90<X, DH>(*(AttnSh90<DH>*)sm_, Q, Kp, V, gate, out, Tq, Tk, H);
#else
    extern __shared__ __align__(16) char sm_[];
    AttnSh<DH>& s = *(AttnSh<DH>*)sm_;
    constexpr int NC = DH / 8, KK = DH / 16,
                  NJ = DH / 8;  // 16-byte columns per row, MMA steps along d, n8 tiles along d
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q0 = blockIdx.x * 128, bh = blockIdx.y,
              nst = (Tk + 63) / 64;
    const half *gq = Q + (size_t)bh * Tq * DH, *gk = Kp + (size_t)bh * Tk * DH, *gv = V + (size_t)bh * Tk * DH;
    const int l8 = lane & 7, m4 = lane >> 3, r8 = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int i = tid; i < 128 * NC; i += 256) {
        const int r = i / NC, c = i % NC;
        cpa16(&s.q[r][(c ^ (r & 7)) * 8], gq + (size_t)min(q0 + r, Tq - 1) * DH + c * 8);
    }
    cpa_commit();
    cpa_wait<0>();
    __syncthreads();
    uint32_t qf[KK][4];
#pragma unroll
    for (int i = 0; i < KK; ++i) {
        const int r = warp * 16 + l8 + (m4 & 1) * 8;
        ldm4(qf[i], &s.q[r][((i * 2 + (m4 >> 1)) ^ (r & 7)) * 8]);
    }
    __syncthreads();
    auto load = [&](int k) {
#pragma unroll
        for (int i = tid; i < 64 * NC; i += 256) {
            const int r = i / NC, c = i % NC;
            const size_t g = (size_t)min(k * 64 + r, Tk - 1) * DH + c * 8;
            cpa16(&s.s.k[k % kAttnST][r][(c ^ (r & 7)) * 8], gk + g);
            cpa16(&s.s.v[k % kAttnST][r][(c ^ (r & 7)) * 8], gv + g);
        }
        cpa_commit();
    };
    float o[NJ][4], mx[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NJ * 4; ++i) o[i >> 2][i & 3] = 0.f;
    const float scale = 1.4426950408889634f / sqrtf((float)DH);  // log2(e) / sqrt(d): the softmax runs in powers of two
    load(0);
    for (int k = 0; k < nst; ++k) {
        if (k + 1 < nst)
            load(k + 1);
        else
            cpa_commit();
        cpa_wait<1>();
        __syncthreads();
        const int st = k % kAttnST;
        float c[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) c[j][l] = 0.f;
#pragma unroll
            for (int i = 0; i < KK; i += 2) {
                const int r = j * 8 + l8;
                uint32_t b[4];
                ldm4(b, &s.s.k[st][r][((i * 2 + m4) ^ (r & 7)) * 8]);
                mma_f16(c[j], qf[i], b[0], b[1]);
                mma_f16(c[j], qf[i + 1], b[2], b[3]);
            }
        }
        const bool tail = (k + 1) * 64 > Tk;
        float nm[2] = {mx[0], mx[1]}, ns[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                c[j][l] *= scale;
                if (tail && k * 64 + j * 8 + 2 * c4 + (l & 1) >= Tk) c[j][l] = -1e30f;
            }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) nm[h] = fmaxf(nm[h], fmaxf(c[j][h * 2], c[j][h * 2 + 1]));
            nm[h] = fmaxf(nm[h], __shfl_xor_sync(~0u, nm[h], 1));
            nm[h] = fmaxf(nm[h], __shfl_xor_sync(~0u, nm[h], 2));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                c[j][h * 2] = ex2(c[j][h * 2] - nm[h]);
                c[j][h * 2 + 1] = ex2(c[j][h * 2 + 1] - nm[h]);
                ns[h] += c[j][h * 2] + c[j][h * 2 + 1];
            }
            const float f = ex2(mx[h] - nm[h]);
            sum[h] = fmaf(sum[h], f, ns[h]);
            mx[h] = nm[h];  // sum stays per thread, reduced over the four lanes of a row at the end
#pragma unroll
            for (int i = 0; i < NJ; ++i) {
                o[i][h * 2] *= f;
                o[i][h * 2 + 1] *= f;
            }
        }
        uint32_t pf[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pf[i][0] = pack2(c[i * 2][0], c[i * 2][1]);
            pf[i][1] = pack2(c[i * 2][2], c[i * 2][3]);
            pf[i][2] = pack2(c[i * 2 + 1][0], c[i * 2 + 1][1]);
            pf[i][3] = pack2(c[i * 2 + 1][2], c[i * 2 + 1][3]);
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int i = 0; i < 4; i += 2) {
                const int r = i * 16 + m4 * 8 + l8;
                uint32_t b[4];
                ldm4t(b, &s.s.v[st][r][(j ^ (r & 7)) * 8]);
                mma_f16(o[j], pf[i], b[0], b[1]);
                mma_f16(o[j], pf[i + 1], b[2], b[3]);
            }
        __syncthreads();
    }
    attn_store<X, DH>(s.ep, o[0], sum, gate, out, Tq, H);
#endif
}

#endif

// ---- 6. Plain rows (BF16, and F16 on Radeon): sections 1 and 4 with the threads laid out as in ltx_epilogue ----
// The arithmetic and the order of the sums are the same, so the results are the same bits.
// Where the norm reads the state: from memory, or from the GEMM and residual update before it, which saves one read of
// the whole state.
template <class S>
struct FromState {
    const S* x;
    int D;
    __device__ __forceinline__ float4 operator()(int m, int n) const { return load4(x + (size_t)n * D + m); }
};
struct FromGemm {
    const RowState* y;
    EpiResid e;
    __device__ __forceinline__ float4 operator()(int m, int n) const {
        return e(m, n, load4(y + (size_t)n * e.D + m), e.load(m, n));
    }
};
template <class X, bool NORM, class From>
__global__ __launch_bounds__(128) void ltx_norm_mod_rows(From from, int D, int nout, NormOut o0, NormOut o1) {
    __shared__ __align__(16) float row[4096];
    __shared__ float part[4];
    const int n = blockIdx.x, i = threadIdx.x;
    float4 v[8];
    float inv = 1.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        if (j * 512 < D) {
            v[j] = from(j * 512 + i * 4, n);
            if (NORM) ((float4*)row)[j * 128 + i] = v[j];
        }
    if (NORM) {
        __syncthreads();
        float ms = 0.f;
        if (i * 32 < D) {
            float a[32];
            rd32(a, row + i * 32);
#pragma unroll
            for (int j = 0; j < 32; ++j) ms = fmaf(a[j], a[j], ms);
        }
#pragma unroll
        for (int s = 16; s; s >>= 1) ms += __shfl_xor_sync(~0u, ms, s, 32);
        if ((i & 31) == 0) part[i >> 5] = ms;
        __syncthreads();
        inv = rsqrtf((part[0] + part[1] + part[2] + part[3]) / D + 1e-6f);
    }
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (o >= nout) break;
        const NormOut& a = o ? o1 : o0;
        const float4 *c0 = (const float4*)a.scale.t, *c1 = (const float4*)a.scale.mod(n),
                     *h0 = (const float4*)a.shift.t, *h1 = (const float4*)a.shift.mod(n);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j * 512 < D) {
                const int c = j * 128 + i;
                const float4 s0 = c0[c], s1 = c1[c], t0 = h0[c], t1 = h1[c];
                put4((X*)a.out + (size_t)n * D + c * 4,
                     make_float4(fmaf(v[j].x * inv, 1.f + (s0.x + s1.x), t0.x + t1.x),
                                 fmaf(v[j].y * inv, 1.f + (s0.y + s1.y), t0.y + t1.y),
                                 fmaf(v[j].z * inv, 1.f + (s0.z + s1.z), t0.z + t1.z),
                                 fmaf(v[j].w * inv, 1.f + (s0.w + s1.w), t0.w + t1.w)));
            }
    }
}
template <int DH>
__global__ __launch_bounds__(128) void ltx_qk_norm_rope_rows(NormRope q, NormRope k, int D) {
    __shared__ __align__(16) float row[4096];
    __shared__ float part[4];
    const bool isq = blockIdx.x < q.N;
    const int n = isq ? blockIdx.x : blockIdx.x - q.N;
    const NormRope r = {isq ? q.in : k.in,   isq ? q.w : k.w, isq ? q.cs : k.cs, isq ? q.sn : k.sn,
                        isq ? q.out : k.out, 0,               isq ? q.T : k.T,   isq ? q.row : k.row,
                        isq ? q.bias : k.bias};
    constexpr int h2 = DH / 2, P = DH / 8;
    const int i = threadIdx.x, H = D / DH, t = n % r.T;
    const RowState* in = (const RowState*)r.in + (size_t)n * r.row;
    // chunk c: values o to o + 3 of the first half of head h; each turns with its partner in the second half
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = j * 128 + i, h = c * 4 / h2, at = h * DH + c * 4 % h2;
        if (c * 8 >= D) break;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            float4 v = load4(in + at + l * h2);
            if (r.bias) {
                const float4 b = *(const float4*)(r.bias + at + l * h2);
                v = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
            }
            *(float4*)(row + at + l * h2) = v;
        }
    }
    __syncthreads();
    float ms = 0.f;
    const float* a = row + i * P / h2 * DH + i * P % h2;
#pragma unroll
    for (int e = 0; e < P; ++e) ms = fmaf(a[e], a[e], fmaf(a[e + h2], a[e + h2], ms));
#pragma unroll
    for (int s = 16; s; s >>= 1) ms += __shfl_xor_sync(~0u, ms, s, 32);
    if ((i & 31) == 0) part[i >> 5] = ms;
    __syncthreads();
    const float inv = rsqrtf((part[0] + part[1] + part[2] + part[3]) / D + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = j * 128 + i, h = c * 4 / h2, o = c * 4 % h2, at = h * DH + o;
        if (c * 8 >= D) break;
        const float4 x = *(const float4*)(row + at), y = *(const float4*)(row + at + h2),
                     u = *(const float4*)(r.w + at), v = *(const float4*)(r.w + at + h2);
        float4 g = make_float4(x.x * inv * u.x, x.y * inv * u.y, x.z * inv * u.z, x.w * inv * u.w),
               b = make_float4(y.x * inv * v.x, y.y * inv * v.y, y.z * inv * v.z, y.w * inv * v.w);
        if (r.cs) {
            const size_t f = ((size_t)h * r.T + t) * h2 + o;
            const float4 cs = *(const float4*)(r.cs + f), sn = *(const float4*)(r.sn + f), p = g;
            g = make_float4(p.x * cs.x - b.x * sn.x, p.y * cs.y - b.y * sn.y, p.z * cs.z - b.z * sn.z,
                            p.w * cs.w - b.w * sn.w);
            b = make_float4(b.x * cs.x + p.x * sn.x, b.y * cs.y + p.y * sn.y, b.z * cs.z + p.z * sn.z,
                            b.w * cs.w + p.w * sn.w);
        }
        half* z = r.out + ((size_t)((n / r.T) * H + h) * r.T + t) * DH + o;
        put4(z, g);
        put4(z + h2, b);
    }
}
