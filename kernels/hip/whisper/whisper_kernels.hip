// Multimodal.cpp Whisper large-v3-turbo HIP kernels (lane-owned: kernels/hip/whisper/).
// Numerics tier T0 (reference class): fp16 storage of activations and weights, fp32 arithmetic
// inside every kernel (LayerNorm, softmax, GELU, attention dot products), fp16 rounding on store.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include "whisper_kernels.h"

#define CHECK_LAUNCH() do {} while (0)

namespace {

__device__ __forceinline__ float h2f(__half h) { return __half2float(h); }
__device__ __forceinline__ __half f2h(float f) { return __float2half(f); }

// Exact-erf GELU, as torch.nn.GELU() (approximate='none').
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float* sh) {
    // wave32 or wave64 agnostic: shared-memory tree reduction.
    int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
#pragma unroll
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

template <int BLOCK>
__device__ __forceinline__ float block_max(float v, float* sh) {
    int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
#pragma unroll
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] = fmaxf(sh[t], sh[t + s]);
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------- LayerNorm
// y = (x - mean) / sqrt(var + eps) * g + b ; fp32 math, fp16 out. One block per row.
template <int BLOCK>
__global__ void layernorm_kernel(const __half* __restrict__ x, __half* __restrict__ y, const float* __restrict__ g,
                                 const float* __restrict__ b, int n, float eps) {
    __shared__ float sh[BLOCK];
    const __half* xr = x + (size_t)blockIdx.x * n;
    __half* yr = y + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += BLOCK) s += h2f(xr[i]);
    float mean = block_sum<BLOCK>(s, sh) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += BLOCK) { float d = h2f(xr[i]) - mean; v += d * d; }
    float var = block_sum<BLOCK>(v, sh) / n;
    float rstd = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += BLOCK) yr[i] = f2h((h2f(xr[i]) - mean) * rstd * g[i] + b[i]);
}

// ---------------------------------------------------------------- bias / GELU / residual epilogues
// y[r][c] = act(y[r][c] + bias[c]) ; act = gelu or identity. Vectorised by 2.
__global__ void bias_act_kernel(__half* __restrict__ y, const float* __restrict__ bias, size_t rows, int cols, int gelu) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n2 = rows * (size_t)cols / 2;
    if (i >= n2) return;
    int c = (int)((2 * i) % cols);
    __half2 v = reinterpret_cast<__half2*>(y)[i];
    float a = __low2float(v) + (bias ? bias[c] : 0.f);
    float b = __high2float(v) + (bias ? bias[c + 1] : 0.f);
    if (gelu) { a = gelu_erf(a); b = gelu_erf(b); }
    reinterpret_cast<__half2*>(y)[i] = __floats2half2_rn(a, b);
}

// x[r][c] = x[r][c] + round16(t[r][c] + bias[c])  (reference: x = x + Linear(...), both fp16 tensors)
__global__ void bias_residual_kernel(__half* __restrict__ x, const __half* __restrict__ t, const float* __restrict__ bias,
                                     size_t rows, int cols) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n2 = rows * (size_t)cols / 2;
    if (i >= n2) return;
    int c = (int)((2 * i) % cols);
    __half2 xv = reinterpret_cast<__half2*>(x)[i];
    __half2 tv = reinterpret_cast<const __half2*>(t)[i];
    float t0 = __half2float(__float2half(__low2float(tv) + bias[c]));
    float t1 = __half2float(__float2half(__high2float(tv) + bias[c + 1]));
    reinterpret_cast<__half2*>(x)[i] = __floats2half2_rn(__low2float(xv) + t0, __high2float(xv) + t1);
}

// ---------------------------------------------------------------- encoder stem
// im2col for conv1d k=3 pad=1 with stride s. in: [Cin][Tin] (layout cin_major=1) or [Tin][Cin] (cin_major=0).
// out: [Tout][Cin*3] with column cin*3+k = in[cin][t*s + k - 1].
__global__ void im2col_k3_kernel(const __half* __restrict__ in, __half* __restrict__ out, int cin, int tin, int tout,
                                 int stride, int cin_major) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)tout * cin * 3;
    if (i >= total) return;
    int col = (int)(i % ((size_t)cin * 3));
    int t = (int)(i / ((size_t)cin * 3));
    int c = col / 3, k = col % 3;
    int ti = t * stride + k - 1;
    __half v = __float2half(0.f);
    if (ti >= 0 && ti < tin) v = cin_major ? in[(size_t)c * tin + ti] : in[(size_t)ti * cin + c];
    out[i] = v;
}

// y = gelu(y + bias[c]) then + pos[t][c] (fp32 add, fp16 round): conv2 epilogue + positional embedding.
// Reference: x = gelu(conv2(x)) (fp16) ; x = (x.permute + pos_f32).to(fp16)
__global__ void conv_gelu_pos_kernel(__half* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ pos,
                                     size_t rows, int cols) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (size_t)cols) return;
    int c = (int)(i % cols);
    float a = __half2float(y[i]) + bias[c];
    a = __half2float(__float2half(gelu_erf(a)));
    if (pos) a += pos[i];
    y[i] = __float2half(a);
}

// ---------------------------------------------------------------- encoder softmax
// Rows of fp32 scores (already scaled) -> fp16 probabilities. One block per row.
template <int BLOCK>
__global__ void softmax_rows_kernel(const float* __restrict__ s, __half* __restrict__ p, int n) {
    __shared__ float sh[BLOCK];
    const float* sr = s + (size_t)blockIdx.x * n;
    __half* pr = p + (size_t)blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += BLOCK) m = fmaxf(m, sr[i]);
    m = block_max<BLOCK>(m, sh);
    float z = 0.f;
    for (int i = threadIdx.x; i < n; i += BLOCK) z += __expf(sr[i] - m);
    z = block_sum<BLOCK>(z, sh);
    float inv = 1.f / z;
    for (int i = threadIdx.x; i < n; i += BLOCK) pr[i] = __float2half(__expf(sr[i] - m) * inv);
}

// ---------------------------------------------------------------- decoder embedding
// x[r] = tok_emb[token[r]] + pos_emb[pos[r]]  (fp16 + fp32 -> fp16)
__global__ void embed_kernel(const __half* __restrict__ tok_emb, const float* __restrict__ pos_emb, const int* __restrict__ tokens,
                             const int* __restrict__ positions, __half* __restrict__ x, int d) {
    int r = blockIdx.x;
    const __half* te = tok_emb + (size_t)tokens[r] * d;
    const float* pe = pos_emb + (size_t)positions[r] * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) x[(size_t)r * d + i] = __float2half(__half2float(te[i]) + pe[i]);
}

// ---------------------------------------------------------------- decoder self-attention
// qkv: [R][3*D] (q | k | v). Writes this row's k,v into its cache slot at positions[r], then attends over 0..pos.
// cache layout per slot: [layer][2][ctx][D] fp16; slot_base = cache + slot*slot_stride + layer*2*ctx*D.
// One block per (row, head); BLOCK threads. HD = 64.
template <int BLOCK>
__global__ void self_attn_kernel(const __half* __restrict__ qkv, __half* __restrict__ out, __half* __restrict__ cache,
                                 const int* __restrict__ slots, const int* __restrict__ positions, int layer, int ctx,
                                 size_t slot_stride, int D, int H, float scale) {
    const int HD = 64;
    int r = blockIdx.x, h = blockIdx.y;
    int pos = positions[r];
    __half* kc = cache + (size_t)slots[r] * slot_stride + (size_t)layer * 2 * ctx * D;
    __half* vc = kc + (size_t)ctx * D;
    const __half* q = qkv + (size_t)r * 3 * D + h * HD;
    const __half* k = q + D;
    const __half* v = q + 2 * D;
    // write k, v at pos (only head slice)
    for (int i = threadIdx.x; i < HD; i += BLOCK) {
        kc[(size_t)pos * D + h * HD + i] = k[i];
        vc[(size_t)pos * D + h * HD + i] = v[i];
    }
    __shared__ float qs[64];
    __shared__ float sc[512];
    __shared__ float red[BLOCK];
    for (int i = threadIdx.x; i < HD; i += BLOCK) qs[i] = __half2float(q[i]);
    __syncthreads();
    int n = pos + 1;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += BLOCK) {
        const __half* kj = kc + (size_t)j * D + h * HD;
        float acc = 0.f;
#pragma unroll 8
        for (int i = 0; i < HD; i += 2) {
            __half2 kk = *reinterpret_cast<const __half2*>(kj + i);
            acc += qs[i] * __low2float(kk) + qs[i + 1] * __high2float(kk);
        }
        acc *= scale;
        sc[j] = acc;
        m = fmaxf(m, acc);
    }
    m = block_max<BLOCK>(m, red);
    float z = 0.f;
    for (int j = threadIdx.x; j < n; j += BLOCK) { float e = __expf(sc[j] - m); sc[j] = e; z += e; }
    z = block_sum<BLOCK>(z, red);
    float inv = 1.f / z;
    // output: threads split as (dim, key-part)
    const int parts = BLOCK / HD;
    int d = threadIdx.x % HD, part = threadIdx.x / HD;
    float acc = 0.f;
    for (int j = part; j < n; j += parts) acc += sc[j] * __half2float(vc[(size_t)j * D + h * HD + d]);
    red[threadIdx.x] = acc;
    __syncthreads();
    if (part == 0) {
        float s = 0.f;
        for (int p2 = 0; p2 < parts; ++p2) s += red[p2 * HD + d];
        out[(size_t)r * D + h * HD + d] = __float2half(s * inv);
    }
}

// ---------------------------------------------------------------- decoder cross-attention
// Rows of a request are contiguous groups: group g has rows [row0[g], row0[g]+nrows[g]) and cross K/V base ptr index ckv[g].
// q: [R][D]. cross: per request slot [T][KVW] where layer K at col layer*2*D, V at layer*2*D + D.
// One block per (group, head). Up to 8 rows per group.
template <int BLOCK>
__global__ void cross_attn_kernel(const __half* __restrict__ q, __half* __restrict__ out, const __half* __restrict__ cross,
                                  const int* __restrict__ grp_row0, const int* __restrict__ grp_nrows, const int* __restrict__ grp_slot,
                                  size_t cross_slot_stride, int layer, int T, int KVW, int D, float scale) {
    const int HD = 64;
    const int MAXR = 8;
    int g = blockIdx.x, h = blockIdx.y;
    int r0 = grp_row0[g], nr = grp_nrows[g];
    const __half* K = cross + (size_t)grp_slot[g] * cross_slot_stride + (size_t)layer * 2 * D + h * HD;
    const __half* V = K + D;
    __shared__ float qs[MAXR][64];
    extern __shared__ float sc[];  // [nr][T]
    __shared__ float red[BLOCK];
    for (int i = threadIdx.x; i < nr * HD; i += BLOCK) qs[i / HD][i % HD] = __half2float(q[(size_t)(r0 + i / HD) * D + h * HD + i % HD]);
    __syncthreads();
    for (int j = threadIdx.x; j < T; j += BLOCK) {
        const __half* kj = K + (size_t)j * KVW;
        float acc[MAXR];
#pragma unroll
        for (int r = 0; r < MAXR; ++r) acc[r] = 0.f;
#pragma unroll 4
        for (int i = 0; i < HD; i += 2) {
            __half2 kk = *reinterpret_cast<const __half2*>(kj + i);
            float k0 = __low2float(kk), k1 = __high2float(kk);
#pragma unroll
            for (int r = 0; r < MAXR; ++r) if (r < nr) acc[r] += qs[r][i] * k0 + qs[r][i + 1] * k1;
        }
        for (int r = 0; r < nr; ++r) sc[r * T + j] = acc[r] * scale;
    }
    __syncthreads();
    __shared__ float inv[MAXR];
    for (int r = 0; r < nr; ++r) {
        float m = -INFINITY;
        for (int j = threadIdx.x; j < T; j += BLOCK) m = fmaxf(m, sc[r * T + j]);
        m = block_max<BLOCK>(m, red);
        float z = 0.f;
        for (int j = threadIdx.x; j < T; j += BLOCK) { float e = __expf(sc[r * T + j] - m); sc[r * T + j] = e; z += e; }
        z = block_sum<BLOCK>(z, red);
        if (threadIdx.x == 0) inv[r] = 1.f / z;
    }
    __syncthreads();
    const int parts = BLOCK / HD;
    int d = threadIdx.x % HD, part = threadIdx.x / HD;
    float acc[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) acc[r] = 0.f;
    for (int j = part; j < T; j += parts) {
        float vv = __half2float(V[(size_t)j * KVW + d]);
#pragma unroll
        for (int r = 0; r < MAXR; ++r) if (r < nr) acc[r] += sc[r * T + j] * vv;
    }
    for (int r = 0; r < nr; ++r) {
        red[threadIdx.x] = acc[r];
        __syncthreads();
        if (part == 0) {
            float s = 0.f;
            for (int p2 = 0; p2 < parts; ++p2) s += red[p2 * HD + d];
            out[(size_t)(r0 + r) * D + h * HD + d] = __float2half(s * inv[r]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- logits -> log-softmax -> top-K
// logits fp16 [R][V] (reference: fp16 GEMM output, then .float()). Suppressed ids get -inf; blank-suppress rows
// additionally suppress blank ids. Output per row: K best (logprob, id) sorted descending, ties -> lower id first.
template <int BLOCK, int K>
__global__ void logsoftmax_topk_kernel(const __half* __restrict__ logits, int V, const int* __restrict__ suppress, int nsup,
                                       const int* __restrict__ blank_rows, const int* __restrict__ blank_ids, int nblank,
                                       float* __restrict__ out_lp, int* __restrict__ out_id) {
    int r = blockIdx.x;
    const __half* lr = logits + (size_t)r * V;
    extern __shared__ unsigned int maskw[];  // (V+31)/32 words: bit set = suppressed
    __shared__ float red[BLOCK];
    __shared__ float tv[BLOCK * K];
    __shared__ int ti[BLOCK * K];
    const int W = (V + 31) / 32;
    for (int i = threadIdx.x; i < W; i += BLOCK) maskw[i] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < nsup; i += BLOCK) atomicOr(&maskw[suppress[i] >> 5], 1u << (suppress[i] & 31));
    if (blank_rows[r]) for (int i = threadIdx.x; i < nblank; i += BLOCK) atomicOr(&maskw[blank_ids[i] >> 5], 1u << (blank_ids[i] & 31));
    __syncthreads();
#define VCK_MASKED(i) ((maskw[(i) >> 5] >> ((i) & 31)) & 1u)
    float m = -INFINITY;
    float lv[K]; int li[K];
#pragma unroll
    for (int k = 0; k < K; ++k) { lv[k] = -INFINITY; li[k] = 0x7fffffff; }
    for (int i = threadIdx.x; i < V; i += BLOCK) {
        if (VCK_MASKED(i)) continue;
        float x = __half2float(lr[i]);
        m = fmaxf(m, x);
        // insert into local top-K (strictly greater; equal values keep the lower id which came first per thread)
        if (x > lv[K - 1]) {
            int p = K - 1;
            while (p > 0 && x > lv[p - 1]) { lv[p] = lv[p - 1]; li[p] = li[p - 1]; --p; }
            lv[p] = x; li[p] = i;
        }
    }
    m = block_max<BLOCK>(m, red);
    float z = 0.f;
    for (int i = threadIdx.x; i < V; i += BLOCK) if (!VCK_MASKED(i)) z += expf(__half2float(lr[i]) - m);
    z = block_sum<BLOCK>(z, red);
    float lse = m + logf(z);
#pragma unroll
    for (int k = 0; k < K; ++k) { tv[threadIdx.x * K + k] = lv[k]; ti[threadIdx.x * K + k] = li[k]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv[K]; int bi[K];
        for (int k = 0; k < K; ++k) { bv[k] = -INFINITY; bi[k] = 0x7fffffff; }
        for (int t = 0; t < BLOCK * K; ++t) {
            float x = tv[t]; int id = ti[t];
            if (id == 0x7fffffff) continue;
            // better if larger value, or equal value with smaller id
            int p = K;
            while (p > 0 && (x > bv[p - 1] || (x == bv[p - 1] && id < bi[p - 1]))) --p;
            if (p < K) {
                for (int q2 = K - 1; q2 > p; --q2) { bv[q2] = bv[q2 - 1]; bi[q2] = bi[q2 - 1]; }
                bv[p] = x; bi[p] = id;
            }
        }
        for (int k = 0; k < K; ++k) { out_lp[r * K + k] = bv[k] - lse; out_id[r * K + k] = bi[k]; }
    }
}

// ---------------------------------------------------------------- beam KV reorder
// For each (dst_slot, src_slot) pair copy positions [0, len) of all layers' k and v.
__global__ void kv_copy_kernel(__half* __restrict__ cache, const int* __restrict__ dst, const int* __restrict__ src,
                               const int* __restrict__ lens, size_t slot_stride, int layers, int ctx, int D) {
    int pair = blockIdx.y;
    int len = lens[pair];
    size_t per_layer = (size_t)len * D;  // elements per (layer, k|v)
    size_t total = (size_t)layers * 2 * per_layer;
    const __half* s = cache + (size_t)src[pair] * slot_stride;
    __half* d = cache + (size_t)dst[pair] * slot_stride;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total / 2; i += (size_t)gridDim.x * blockDim.x) {
        size_t e = i * 2;
        size_t lk = e / per_layer, off = e % per_layer;  // lk = layer*2 + kv
        size_t idx = lk * (size_t)ctx * D + off;
        *reinterpret_cast<__half2*>(d + idx) = *reinterpret_cast<const __half2*>(s + idx);
    }
}


// ---------------------------------------------------------------- encoder flash attention (RDNA3 WMMA, wave32)
// Non-causal attention over T keys, head dim 64, fused QK^T -> online softmax (fp32) -> PV, so the T x T score
// matrix never touches DRAM. Block = 4 waves; each wave owns 16 query rows; block owns 64 query rows of one head.
// WMMA 16x16x16 f16->f32 lane layout (RDNA3): A: lane%16 = row, 16 K values; B: lane%16 = column, 16 K values;
// C: lane%16 = column, rows 2*e + lane/16 for e in 0..7. Lanes 16..31 replicate A/B of lanes 0..15.
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef float float8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ half16_t ld16(const _Float16* p) {  // p is 16-byte aligned
    half8_t a = *reinterpret_cast<const half8_t*>(p);
    half8_t b = *reinterpret_cast<const half8_t*>(p + 8);
    return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

#define FA_KT 64
#define FA_LD 72   // LDS row stride in halves (144 B: 16-byte aligned, 4-bank skew per row)

__global__ void __launch_bounds__(128) enc_flash_attn_kernel(const __half* __restrict__ qkv_all, __half* __restrict__ out_all,
                                                             int T, int D, float scale_log2e) {
    const int h = blockIdx.y;
    const int z = blockIdx.z;
    const _Float16* qkv = reinterpret_cast<const _Float16*>(qkv_all) + (size_t)z * T * 3 * D;
    _Float16* out = reinterpret_cast<_Float16*>(out_all) + (size_t)z * T * D;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int q0 = blockIdx.x * 64 + w * 16;
    __shared__ __attribute__((aligned(16))) _Float16 Ks[FA_KT * FA_LD];
    __shared__ __attribute__((aligned(16))) _Float16 Vt[64 * FA_LD];
    __shared__ __attribute__((aligned(16))) _Float16 Ps[4][16 * FA_LD];

    // Q fragments (A layout): row q0 + l16, d chunks of 16
    half16_t qf[4];
    {
        int qr = q0 + l16;
        if (qr < T) {
            const _Float16* qp = qkv + (size_t)qr * 3 * D + h * 64;
#pragma unroll
            for (int c = 0; c < 4; ++c) qf[c] = ld16(qp + c * 16);
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) qf[c] = (half16_t)(_Float16)0;
        }
    }
    float8_t o[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) o[c] = (float8_t)0.f;
    float m[8], ls[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { m[e] = -INFINITY; ls[e] = 0.f; }

    const int ntiles = (T + FA_KT - 1) / FA_KT;
    for (int kt = 0; kt < ntiles; ++kt) {
        const int k0 = kt * FA_KT;
        __syncthreads();
        // cooperative tile loads: 64 keys x 64 dims for K (row-major) and V (transposed into Vt[d][key])
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int chunk = threadIdx.x + it * 128;   // 512 chunks of 8 halves
            int kr = chunk >> 3, dc = (chunk & 7) * 8;
            int key = k0 + kr;
            half8_t kv, vv;
            if (key < T) {
                const _Float16* base = qkv + (size_t)key * 3 * D + h * 64 + dc;
                kv = *reinterpret_cast<const half8_t*>(base + D);
                vv = *reinterpret_cast<const half8_t*>(base + 2 * D);
            } else {
                kv = (half8_t)(_Float16)0; vv = (half8_t)(_Float16)0;
            }
            *reinterpret_cast<half8_t*>(&Ks[kr * FA_LD + dc]) = kv;
#pragma unroll
            for (int i = 0; i < 8; ++i) Vt[(dc + i) * FA_LD + kr] = vv[i];
        }
        __syncthreads();
        // S = Q K^T for 4 sub-tiles of 16 keys
        float8_t s[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j] = (float8_t)0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half16_t b = ld16(&Ks[(j * 16 + l16) * FA_LD + c * 16]);
                s[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], b, s[j]);
            }
        }
        // mask keys beyond T, scale into log2 domain, row max across the 16 lanes of each half-wave
        float mx[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) mx[e] = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bool valid = (k0 + j * 16 + l16) < T;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = valid ? s[j][e] * scale_log2e : -INFINITY;
                s[j][e] = v;
                mx[e] = fmaxf(mx[e], v);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) mx[e] = fmaxf(mx[e], __shfl_xor(mx[e], off, 16));
        }
        float alpha[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float mn = fmaxf(m[e], mx[e]);
            alpha[e] = exp2f(m[e] - mn);   // m = -inf on the first tile -> 0
            m[e] = mn;
            ls[e] *= alpha[e];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) o[c][e] *= alpha[e];
        // P = exp2(s - m) -> fp16 into this wave's LDS block [16 rows][64 keys]
        _Float16* P = Ps[w];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float pv = exp2f(s[j][e] - m[e]);
                ls[e] += pv;
                P[(2 * e + hi) * FA_LD + j * 16 + l16] = (_Float16)pv;
            }
        __syncthreads();
        // O += P V
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            half16_t a = ld16(&P[l16 * FA_LD + j * 16]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half16_t b = ld16(&Vt[(c * 16 + l16) * FA_LD + j * 16]);
                o[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o[c]);
            }
        }
    }
    // final normalisation: reduce per-lane partial row sums across the 16 lanes
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) ls[e] += __shfl_xor(ls[e], off, 16);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int qr = q0 + 2 * e + hi;
        if (qr >= T) continue;
        float inv = 1.f / ls[e];
        _Float16* op = out + (size_t)qr * D + h * 64;
#pragma unroll
        for (int c = 0; c < 4; ++c) op[c * 16 + l16] = (_Float16)(o[c][e] * inv);
    }
}

// ---------------------------------------------------------------- decoder cross-attention, split over keys
// Flash-decoding style: grid (group, head, split). Each block handles a fixed key range (fixed split boundaries ->
// batch invariant), all rows of its group (<= 8 beams), and writes (m, l, o[64]) partials; a combine kernel merges.
#ifndef CA_SPLITS
#define CA_SPLITS 8
#endif
template <int BLOCK>
__global__ void cross_attn_split_kernel(const __half* __restrict__ q, const __half* __restrict__ cross,
                                        const int* __restrict__ grp_row0, const int* __restrict__ grp_nrows, const int* __restrict__ grp_slot,
                                        size_t cross_slot_stride, int layer, int T, int KVW, int D, float scale,
                                        float* __restrict__ part) {
    const int HD = 64, MAXR = 8;
    int g = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    int r0 = grp_row0[g], nr = grp_nrows[g];
    int per = (T + CA_SPLITS - 1) / CA_SPLITS;
    int j0 = sp * per, j1 = min(T, j0 + per);
    const __half* K = cross + (size_t)grp_slot[g] * cross_slot_stride + (size_t)layer * 2 * D + h * HD;
    const __half* V = K + D;
    __shared__ float qs[MAXR][64];
    __shared__ float sc[MAXR][256];
    __shared__ float red[BLOCK];
    __shared__ float mrow[MAXR], lrow[MAXR];
    for (int i = threadIdx.x; i < nr * HD; i += BLOCK) qs[i / HD][i % HD] = __half2float(q[(size_t)(r0 + i / HD) * D + h * HD + i % HD]) * scale;
    __syncthreads();
    for (int j = j0 + threadIdx.x; j < j1; j += BLOCK) {
        const __half* kj = K + (size_t)j * KVW;
        float acc[MAXR];
#pragma unroll
        for (int r = 0; r < MAXR; ++r) acc[r] = 0.f;
#pragma unroll
        for (int i = 0; i < HD; i += 8) {
            float4 raw = *reinterpret_cast<const float4*>(kj + i);  // 8 halves
            const __half2* k2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = __low2float(k2[u]), k1 = __high2float(k2[u]);
#pragma unroll
                for (int r = 0; r < MAXR; ++r) if (r < nr) acc[r] += qs[r][i + 2 * u] * k0 + qs[r][i + 2 * u + 1] * k1;
            }
        }
        for (int r = 0; r < nr; ++r) sc[r][j - j0] = acc[r];
    }
    __syncthreads();
    int n = j1 - j0;
    for (int r = 0; r < nr; ++r) {
        float m = -INFINITY;
        for (int j = threadIdx.x; j < n; j += BLOCK) m = fmaxf(m, sc[r][j]);
        m = block_max<BLOCK>(m, red);
        float z = 0.f;
        for (int j = threadIdx.x; j < n; j += BLOCK) { float e = __expf(sc[r][j] - m); sc[r][j] = e; z += e; }
        z = block_sum<BLOCK>(z, red);
        if (threadIdx.x == 0) { mrow[r] = m; lrow[r] = z; }
    }
    __syncthreads();
    const int parts = BLOCK / HD;
    int d = threadIdx.x % HD, pt = threadIdx.x / HD;
    float acc[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) acc[r] = 0.f;
    for (int j = pt; j < n; j += parts) {
        float vv = __half2float(V[(size_t)(j0 + j) * KVW + d]);
#pragma unroll
        for (int r = 0; r < MAXR; ++r) if (r < nr) acc[r] += sc[r][j] * vv;
    }
    // partial layout: [group][head][split][row MAXR][66] = o[64], m, l
    float* pb = part + ((((size_t)g * gridDim.y + h) * CA_SPLITS + sp) * MAXR) * 66;
    for (int r = 0; r < nr; ++r) {
        red[threadIdx.x] = acc[r];
        __syncthreads();
        if (pt == 0) {
            float s2 = 0.f;
            for (int p2 = 0; p2 < parts; ++p2) s2 += red[p2 * HD + d];
            pb[r * 66 + d] = s2;
            if (d == 0) { pb[r * 66 + 64] = mrow[r]; pb[r * 66 + 65] = lrow[r]; }
        }
        __syncthreads();
    }
}

__global__ void cross_attn_combine_kernel(const float* __restrict__ part, __half* __restrict__ out, const int* __restrict__ grp_row0,
                                          const int* __restrict__ grp_nrows, int D) {
    const int MAXR = 8;
    int g = blockIdx.x, h = blockIdx.y, d = threadIdx.x;  // 64 threads
    int r0 = grp_row0[g], nr = grp_nrows[g];
    const float* pb = part + (((size_t)g * gridDim.y + h) * CA_SPLITS) * MAXR * 66;
    for (int r = 0; r < nr; ++r) {
        float M = -INFINITY;
        for (int sp = 0; sp < CA_SPLITS; ++sp) M = fmaxf(M, pb[(sp * MAXR + r) * 66 + 64]);
        float L = 0.f, O = 0.f;
        for (int sp = 0; sp < CA_SPLITS; ++sp) {
            const float* x = pb + (sp * MAXR + r) * 66;
            float wgt = __expf(x[64] - M);
            L += wgt * x[65]; O += wgt * x[d];
        }
        out[(size_t)(r0 + r) * D + h * 64 + d] = __float2half(O / L);
    }
}

// ---------------------------------------------------------------- fused residual + LayerNorm
// x = x + round16(t + bias) ; y = LN(x) (fp32 math). One block of 256 threads per row; n <= 256*8.
template <int BLOCK, int PER>
__global__ void resid_ln_kernel(__half* __restrict__ x, const __half* __restrict__ t, const float* __restrict__ bias,
                                const float* __restrict__ g, const float* __restrict__ b, __half* __restrict__ y, int n, float eps) {
    __shared__ float sh[BLOCK];
    __half* xr = x + (size_t)blockIdx.x * n;
    const __half* tr = t + (size_t)blockIdx.x * n;
    __half* yr = y + (size_t)blockIdx.x * n;
    float v[PER];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        int i = threadIdx.x + k * BLOCK;
        v[k] = 0.f;
        if (i < n) {
            float tb = __half2float(__float2half(__half2float(tr[i]) + bias[i]));
            __half nx = __float2half(__half2float(xr[i]) + tb);
            xr[i] = nx;
            v[k] = __half2float(nx);
            s += v[k];
        }
    }
    float mean = block_sum<BLOCK>(s, sh) / n;
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) { int i = threadIdx.x + k * BLOCK; if (i < n) { float d = v[k] - mean; q += d * d; } }
    float rstd = rsqrtf(block_sum<BLOCK>(q, sh) / n + eps);
#pragma unroll
    for (int k = 0; k < PER; ++k) { int i = threadIdx.x + k * BLOCK; if (i < n) yr[i] = __float2half((v[k] - mean) * rstd * g[i] + b[i]); }
}

// ---------------------------------------------------------------- log-softmax + top-K v2
// Static suppression mask lives in global memory (bit set = suppressed); blank ids checked inline (<= 4).
// Top-K merge: per-thread sorted lists -> per-wave merge by repeated arg-max over lanes -> one thread merges waves.
__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

template <int BLOCK, int K>
__global__ void logsoftmax_topk2_kernel(const __half* __restrict__ logits, int V, const unsigned int* __restrict__ supmask,
                                        const int* __restrict__ blank_rows, const int* __restrict__ blank_ids, int nblank,
                                        float* __restrict__ out_lp, int* __restrict__ out_id) {
    const int WS = 32, NW = BLOCK / WS;
    int r = blockIdx.x;
    const __half* lr = logits + (size_t)r * V;
    __shared__ float red[BLOCK];
    __shared__ float wv[NW * K];
    __shared__ int wi[NW * K];
    int b0 = -1, b1 = -1, b2 = -1, b3 = -1;
    if (blank_rows[r]) { if (nblank > 0) b0 = blank_ids[0]; if (nblank > 1) b1 = blank_ids[1]; if (nblank > 2) b2 = blank_ids[2]; if (nblank > 3) b3 = blank_ids[3]; }
    float m = -INFINITY;
    float lv[K]; int li[K];
#pragma unroll
    for (int k = 0; k < K; ++k) { lv[k] = -INFINITY; li[k] = 0x7fffffff; }
    for (int i = threadIdx.x; i < V; i += BLOCK) {
        if ((supmask[i >> 5] >> (i & 31)) & 1u) continue;
        if (i == b0 || i == b1 || i == b2 || i == b3) continue;
        float x = __half2float(lr[i]);
        m = fmaxf(m, x);
        if (x > lv[K - 1]) {
            int p = K - 1;
            while (p > 0 && x > lv[p - 1]) { lv[p] = lv[p - 1]; li[p] = li[p - 1]; --p; }
            lv[p] = x; li[p] = i;
        }
    }
    m = block_max<BLOCK>(m, red);
    float z = 0.f;
    for (int i = threadIdx.x; i < V; i += BLOCK) {
        if ((supmask[i >> 5] >> (i & 31)) & 1u) continue;
        if (i == b0 || i == b1 || i == b2 || i == b3) continue;
        z += expf(__half2float(lr[i]) - m);
    }
    z = block_sum<BLOCK>(z, red);
    float lse = m + logf(z);
    // wave merge
    int lane = threadIdx.x % WS, wid = threadIdx.x / WS;
    int hp = 0;
    for (int k = 0; k < K; ++k) {
        float v = hp < K ? lv[hp] : -INFINITY;
        int id = hp < K ? li[hp] : 0x7fffffff;
        float bv = v; int bi = id;
#pragma unroll
        for (int off = WS / 2; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, WS); int oi = __shfl_xor(bi, off, WS);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (hp < K && id == bi && bi != 0x7fffffff) ++hp;
        if (lane == 0) { wv[wid * K + k] = bv; wi[wid * K + k] = bi; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv[K]; int bi[K];
        for (int k = 0; k < K; ++k) { bv[k] = -INFINITY; bi[k] = 0x7fffffff; }
        for (int t = 0; t < NW * K; ++t) {
            float x = wv[t]; int id = wi[t];
            if (id == 0x7fffffff) continue;
            int p2 = K;
            while (p2 > 0 && better(x, id, bv[p2 - 1], bi[p2 - 1])) --p2;
            if (p2 < K) { for (int q2 = K - 1; q2 > p2; --q2) { bv[q2] = bv[q2 - 1]; bi[q2] = bi[q2 - 1]; } bv[p2] = x; bi[p2] = id; }
        }
        for (int k = 0; k < K; ++k) { out_lp[r * K + k] = bv[k] - lse; out_id[r * K + k] = bi[k]; }
    }
}

// ---------------------------------------------------------------- decoder cross-attention v3 (memory-level parallel)
// Same split/combine contract as v2 (fixed CA_SPLITS boundaries, same partial layout) but: 64 threads (2 waves),
// every K row is fetched with 8 independent 16-byte loads (up to 3 keys in flight per thread), softmax reductions use
// wave shuffles, and the PV loop reads V as half2 with 4-way unrolling so loads overlap instead of serialising.
__device__ __forceinline__ float wave_max32(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32)); return v; }
__device__ __forceinline__ float wave_sum32(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32); return v; }

__global__ void __launch_bounds__(64) cross_attn_v3_kernel(const __half* __restrict__ q, const __half* __restrict__ cross,
                                        const int* __restrict__ grp_row0, const int* __restrict__ grp_nrows, const int* __restrict__ grp_slot,
                                        size_t cross_slot_stride, int layer, int T, int KVW, int D, float scale,
                                        float* __restrict__ part) {
    const int HD = 64, MAXR = 8, NT = 64;
    int g = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    int r0 = grp_row0[g], nr = grp_nrows[g];
    int per = (T + CA_SPLITS - 1) / CA_SPLITS;
    int j0 = sp * per, j1 = min(T, j0 + per);
    int n = j1 - j0;
    const __half* K = cross + (size_t)grp_slot[g] * cross_slot_stride + (size_t)layer * 2 * D + h * HD;
    const __half* V = K + D;
    __shared__ float qs[MAXR][64];
    __shared__ float sc[MAXR][192];
    __shared__ float wred[2][MAXR];
    __shared__ float mrow[MAXR], lrow[MAXR];
    __shared__ float2 ored[MAXR][32];
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    for (int i = tid; i < nr * HD; i += NT) qs[i / HD][i % HD] = __half2float(q[(size_t)(r0 + i / HD) * D + h * HD + i % HD]) * scale;
    __syncthreads();
    // scores: thread handles keys tid, tid+64, tid+128
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        int jj = tid + u * NT;
        if (jj >= n) break;
        const float4* kp = reinterpret_cast<const float4*>(K + (size_t)(j0 + jj) * KVW);
        float4 raw[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) raw[c] = kp[c];
        float acc[MAXR];
#pragma unroll
        for (int r = 0; r < MAXR; ++r) acc[r] = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const __half2* k2 = reinterpret_cast<const __half2*>(&raw[c]);
#pragma unroll
            for (int w2 = 0; w2 < 4; ++w2) {
                float k0 = __low2float(k2[w2]), k1 = __high2float(k2[w2]);
                int i = c * 8 + w2 * 2;
#pragma unroll
                for (int r = 0; r < MAXR; ++r) if (r < nr) acc[r] += qs[r][i] * k0 + qs[r][i + 1] * k1;
            }
        }
        for (int r = 0; r < nr; ++r) sc[r][jj] = acc[r];
    }
    __syncthreads();
    // softmax stats per row: wave-local then across the 2 waves
    for (int r = 0; r < nr; ++r) {
        float m = -INFINITY;
        for (int j = tid; j < n; j += NT) m = fmaxf(m, sc[r][j]);
        m = wave_max32(m);
        if (lane == 0) wred[wv][r] = m;
    }
    __syncthreads();
    for (int r = 0; r < nr; ++r) {
        float m = fmaxf(wred[0][r], wred[1][r]);
        float z = 0.f;
        for (int j = tid; j < n; j += NT) { float e = __expf(sc[r][j] - m); sc[r][j] = e; z += e; }
        z = wave_sum32(z);
        if (lane == 0) { if (wv == 0) mrow[r] = m; }
        __syncthreads();
        if (lane == 0) wred[wv][r] = z;
    }
    __syncthreads();
    // PV: lane covers dims 2*lane, 2*lane+1; wave wv covers keys of parity wv
    float2 acc[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) acc[r] = make_float2(0.f, 0.f);
    const __half2* V2 = reinterpret_cast<const __half2*>(V) + lane;
    const size_t vstride = (size_t)KVW / 2;
    int j = wv;
#pragma unroll 1
    for (; j + 6 < n; j += 8) {
        __half2 v0 = V2[(size_t)(j0 + j) * vstride], v1 = V2[(size_t)(j0 + j + 2) * vstride];
        __half2 v2 = V2[(size_t)(j0 + j + 4) * vstride], v3 = V2[(size_t)(j0 + j + 6) * vstride];
        float2 f0 = __half22float2(v0), f1 = __half22float2(v1), f2 = __half22float2(v2), f3 = __half22float2(v3);
#pragma unroll
        for (int r = 0; r < MAXR; ++r) if (r < nr) {
            float p0 = sc[r][j], p1 = sc[r][j + 2], p2 = sc[r][j + 4], p3 = sc[r][j + 6];
            acc[r].x += p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x;
            acc[r].y += p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y;
        }
    }
    for (; j < n; j += 2) {
        float2 f0 = __half22float2(V2[(size_t)(j0 + j) * vstride]);
        for (int r = 0; r < nr; ++r) { float p0 = sc[r][j]; acc[r].x += p0 * f0.x; acc[r].y += p0 * f0.y; }
    }
    float* pb = part + ((((size_t)g * gridDim.y + h) * CA_SPLITS + sp) * MAXR) * 66;
    if (wv == 1) for (int r = 0; r < nr; ++r) ored[r][lane] = acc[r];
    __syncthreads();
    if (wv == 0) {
        for (int r = 0; r < nr; ++r) {
            float2 o2 = ored[r][lane];
            pb[r * 66 + 2 * lane] = acc[r].x + o2.x;
            pb[r * 66 + 2 * lane + 1] = acc[r].y + o2.y;
            if (lane == 0) { pb[r * 66 + 64] = mrow[r]; pb[r * 66 + 65] = wred[0][r] + wred[1][r]; }
        }
    }
}

// ---------------------------------------------------------------- encoder flash attention v2
// As v1, but NW waves per block share each K/V tile (NW*16 query rows per block, halving tile traffic per FLOP at
// NW=8), and the q/v projection biases are added while loading (the separate bias pass over the 1500x3840 qkv
// buffer is skipped). Rounding is identical to v1 + bias kernel: round16(round16(gemm) + bias).
template <int NW>
__global__ void __launch_bounds__(NW * 32) enc_flash_attn2_kernel(const __half* __restrict__ qkv_all, const float* __restrict__ bqkv,
                                                                  __half* __restrict__ out_all, int T, int D, float scale_log2e) {
    const int h = blockIdx.y;
    const int z = blockIdx.z;
    const _Float16* qkv = reinterpret_cast<const _Float16*>(qkv_all) + (size_t)z * T * 3 * D;
    _Float16* out = reinterpret_cast<_Float16*>(out_all) + (size_t)z * T * D;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int q0 = blockIdx.x * (NW * 16) + w * 16;
    __shared__ __attribute__((aligned(16))) _Float16 Ks[FA_KT * FA_LD];
    __shared__ __attribute__((aligned(16))) _Float16 Vt[64 * FA_LD];
    __shared__ __attribute__((aligned(16))) _Float16 Ps[NW][16 * FA_LD];
    const float* bq = bqkv + h * 64;
    const float* bv = bqkv + 2 * D + h * 64;
    half16_t qf[4];
    {
        int qr = q0 + l16;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (qr < T) {
                half16_t t = ld16(qkv + (size_t)qr * 3 * D + h * 64 + c * 16);
#pragma unroll
                for (int i = 0; i < 16; ++i) t[i] = (_Float16)((float)t[i] + bq[c * 16 + i]);
                qf[c] = t;
            } else qf[c] = (half16_t)(_Float16)0;
        }
    }
    float8_t o[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) o[c] = (float8_t)0.f;
    float m[8], ls[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { m[e] = -INFINITY; ls[e] = 0.f; }
    const int ntiles = (T + FA_KT - 1) / FA_KT;
    for (int kt = 0; kt < ntiles; ++kt) {
        const int k0 = kt * FA_KT;
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 512 / (NW * 32); ++it) {
            int chunk = threadIdx.x + it * NW * 32;
            int kr = chunk >> 3, dc = (chunk & 7) * 8;
            int key = k0 + kr;
            half8_t kv, vv;
            if (key < T) {
                const _Float16* base = qkv + (size_t)key * 3 * D + h * 64 + dc;
                kv = *reinterpret_cast<const half8_t*>(base + D);
                vv = *reinterpret_cast<const half8_t*>(base + 2 * D);
#pragma unroll
                for (int i = 0; i < 8; ++i) vv[i] = (_Float16)((float)vv[i] + bv[dc + i]);
            } else {
                kv = (half8_t)(_Float16)0; vv = (half8_t)(_Float16)0;
            }
            *reinterpret_cast<half8_t*>(&Ks[kr * FA_LD + dc]) = kv;
#pragma unroll
            for (int i = 0; i < 8; ++i) Vt[(dc + i) * FA_LD + kr] = vv[i];
        }
        __syncthreads();
        float8_t sacc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sacc[j] = (float8_t)0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half16_t b = ld16(&Ks[(j * 16 + l16) * FA_LD + c * 16]);
                sacc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], b, sacc[j]);
            }
        }
        float mx[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) mx[e] = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bool valid = (k0 + j * 16 + l16) < T;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = valid ? sacc[j][e] * scale_log2e : -INFINITY;
                sacc[j][e] = v;
                mx[e] = fmaxf(mx[e], v);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) mx[e] = fmaxf(mx[e], __shfl_xor(mx[e], off, 16));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float mn = fmaxf(m[e], mx[e]);
            float alpha = exp2f(m[e] - mn);
            m[e] = mn;
            ls[e] *= alpha;
#pragma unroll
            for (int c = 0; c < 4; ++c) o[c][e] *= alpha;
        }
        _Float16* P = Ps[w];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float pv = exp2f(sacc[j][e] - m[e]);
                ls[e] += pv;
                P[(2 * e + hi) * FA_LD + j * 16 + l16] = (_Float16)pv;
            }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            half16_t a = ld16(&P[l16 * FA_LD + j * 16]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half16_t b = ld16(&Vt[(c * 16 + l16) * FA_LD + j * 16]);
                o[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o[c]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) ls[e] += __shfl_xor(ls[e], off, 16);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int qr = q0 + 2 * e + hi;
        if (qr >= T) continue;
        float inv = 1.f / ls[e];
        _Float16* op = out + (size_t)qr * D + h * 64;
#pragma unroll
        for (int c = 0; c < 4; ++c) op[c * 16 + l16] = (_Float16)(o[c][e] * inv);
    }
}

// ---------------------------------------------------------------- encoder flash attention v3 (transposed scores)
// Same math and the same rounding as v2, laid out so the softmax never leaves registers: the scores are computed
// transposed, S^T = K Q^T (K tile = WMMA A operand, the query fragment = B operand), so in the WMMA C layout a lane
// owns ONE query (column l16) and 8 of the 16 keys of each 16-key subtile (rows 2e + hi). Consequences:
//  * the tile row max is a lane-local max over 32 values plus one exchange with the partner lane (lane ^ 16), instead
//    of a 16-lane xor tree per query row (32 ds_bpermute per tile in v2);
//  * P^T is the B operand of O^T = V^T P^T: the two half-waves swap their 8 fp16 probabilities (4 dword shuffles per
//    subtile) and interleave them into the 16 keys of the column, so P never goes through LDS (v2: 32 ds_write_b16 +
//    4 ds_read_b128 per lane per tile and a block barrier);
//  * the online-softmax state is one (max) per lane; the row sums are kept as 8 partial sums per lane, one per key lane
//    l = 2e + hi of v2, and reduced at the end with v2's exact pairing (l^1, l^2, l^4, l^8), so the sums, P, O and the
//    output are bitwise those of v2 as long as the WMMA unit's per-element dot product does not depend on operand role
//    (checked against v2 by VCW_ATTN_CHECK=3 on real data).
template <int NW>
__global__ void __launch_bounds__(NW * 32) enc_flash_attn3_kernel(const __half* __restrict__ qkv_all, const float* __restrict__ bqkv,
                                                                  __half* __restrict__ out_all, int T, int D, float scale_log2e) {
    const int h = blockIdx.y;
    const int z = blockIdx.z;
    const _Float16* qkv = reinterpret_cast<const _Float16*>(qkv_all) + (size_t)z * T * 3 * D;
    _Float16* out = reinterpret_cast<_Float16*>(out_all) + (size_t)z * T * D;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int q0 = blockIdx.x * (NW * 16) + w * 16;
    __shared__ __attribute__((aligned(16))) _Float16 Ks[FA_KT * FA_LD];
    __shared__ __attribute__((aligned(16))) _Float16 Vt[64 * FA_LD];
    const float* bq = bqkv + h * 64;
    const float* bv = bqkv + 2 * D + h * 64;
    half16_t qf[4];  // B operand: column = query q0 + l16, K = 16 dims of chunk c (same data as v2's A operand)
    {
        int qr = q0 + l16;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (qr < T) {
                half16_t t = ld16(qkv + (size_t)qr * 3 * D + h * 64 + c * 16);
#pragma unroll
                for (int i = 0; i < 16; ++i) t[i] = (_Float16)((float)t[i] + bq[c * 16 + i]);
                qf[c] = t;
            } else qf[c] = (half16_t)(_Float16)0;
        }
    }
    float8_t o[4];  // O^T: lane = query l16, element e = dim c*16 + 2e + hi
#pragma unroll
    for (int c = 0; c < 4; ++c) o[c] = (float8_t)0.f;
    float m = -INFINITY;
    float ls[8];  // partial row sums of key lane l = 2e + hi (v2's per-lane sums)
#pragma unroll
    for (int e = 0; e < 8; ++e) ls[e] = 0.f;
    const int ntiles = (T + FA_KT - 1) / FA_KT;
    for (int kt = 0; kt < ntiles; ++kt) {
        const int k0 = kt * FA_KT;
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 512 / (NW * 32); ++it) {
            int chunk = threadIdx.x + it * NW * 32;
            int kr = chunk >> 3, dc = (chunk & 7) * 8;
            int key = k0 + kr;
            half8_t kv, vv;
            if (key < T) {
                const _Float16* base = qkv + (size_t)key * 3 * D + h * 64 + dc;
                kv = *reinterpret_cast<const half8_t*>(base + D);
                vv = *reinterpret_cast<const half8_t*>(base + 2 * D);
#pragma unroll
                for (int i = 0; i < 8; ++i) vv[i] = (_Float16)((float)vv[i] + bv[dc + i]);
            } else {
                kv = (half8_t)(_Float16)0; vv = (half8_t)(_Float16)0;
            }
            *reinterpret_cast<half8_t*>(&Ks[kr * FA_LD + dc]) = kv;
#pragma unroll
            for (int i = 0; i < 8; ++i) Vt[(dc + i) * FA_LD + kr] = vv[i];
        }
        __syncthreads();
        float8_t sacc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sacc[j] = (float8_t)0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half16_t a = ld16(&Ks[(j * 16 + l16) * FA_LD + c * 16]);
                sacc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, qf[c], sacc[j]);
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                bool valid = (k0 + j * 16 + 2 * e + hi) < T;
                float v = valid ? sacc[j][e] * scale_log2e : -INFINITY;
                sacc[j][e] = v;
                mx = fmaxf(mx, v);
            }
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        {
            float mn = fmaxf(m, mx);
            float alpha = exp2f(m - mn);
            m = mn;
#pragma unroll
            for (int e = 0; e < 8; ++e) ls[e] *= alpha;
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int e = 0; e < 8; ++e) o[c][e] *= alpha;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            _Float16 own[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float pv = exp2f(sacc[j][e] - m);
                ls[e] += pv;
                own[e] = (_Float16)pv;
            }
            unsigned int pk[4], pp[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pk[i] = (unsigned int)__builtin_bit_cast(unsigned short, own[2 * i]) |
                        ((unsigned int)__builtin_bit_cast(unsigned short, own[2 * i + 1]) << 16);
                pp[i] = (unsigned int)__shfl_xor((int)pk[i], 16, 32);
            }
            half16_t b;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                _Float16 p0 = __builtin_bit_cast(_Float16, (unsigned short)(pp[i] & 0xffffu));
                _Float16 p1 = __builtin_bit_cast(_Float16, (unsigned short)(pp[i] >> 16));
                // keys of this subtile: lane hi=0 owns the even keys 2e, hi=1 the odd keys 2e+1
                if (hi == 0) { b[4 * i + 0] = own[2 * i]; b[4 * i + 1] = p0; b[4 * i + 2] = own[2 * i + 1]; b[4 * i + 3] = p1; }
                else         { b[4 * i + 0] = p0; b[4 * i + 1] = own[2 * i]; b[4 * i + 2] = p1; b[4 * i + 3] = own[2 * i + 1]; }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                half16_t a = ld16(&Vt[(c * 16 + l16) * FA_LD + j * 16]);
                o[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o[c]);
            }
        }
    }
    // row sum with v2's exact pairing over key lanes l (xor 1, 2, 4, 8): l^1 is the partner lane (same e), then e^1, e^2, e^4
    float t1[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) t1[e] = ls[e] + __shfl_xor(ls[e], 16, 32);
    float t2[8], t3[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) t2[e] = t1[e] + t1[e ^ 1];
#pragma unroll
    for (int e = 0; e < 8; ++e) t3[e] = t2[e] + t2[e ^ 2];
    const float tot = t3[0] + t3[4];
    const int qr = q0 + l16;
    if (qr < T) {
        const float inv = 1.f / tot;
        _Float16* op = out + (size_t)qr * D + h * 64;
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) op[c * 16 + 2 * e + hi] = (_Float16)(o[c][e] * inv);
    }
}

// ---------------------------------------------------------------- cross K/V head-major relayout (+ bias)
// in: [T][L*2*D] (GEMM output, K|V per layer); out: [L][2][H][T][64] so one (layer, k|v, head) is a contiguous
// T x 128 B block and the decoder's per-split key range is one sequential 24 KB read. Adds the projection bias (K has none).
__global__ void cross_relayout_kernel(const __half* __restrict__ in, const float* __restrict__ bias, __half* __restrict__ out,
                                      int T, int L, int D, int H) {
    // one thread per 8-half chunk
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int W = L * 2 * D;
    size_t total = (size_t)T * W / 8;
    if (i >= total) return;
    int t = (int)(i / (W / 8));
    int col = (int)(i % (W / 8)) * 8;
    int lk = col / D, within = col % D;          // lk = layer*2 + kv
    int h = within / 64, d = within % 64;
    half8_t v = *reinterpret_cast<const half8_t*>(reinterpret_cast<const _Float16*>(in) + (size_t)t * W + col);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (_Float16)((float)v[k] + bias[col + k]);
    _Float16* o = reinterpret_cast<_Float16*>(out) + (((size_t)lk * H + h) * T + t) * 64 + d;
    *reinterpret_cast<half8_t*>(o) = v;
}

// ---------------------------------------------------------------- decoder cross-attention v4 (head-major K/V)
// Same algorithm as v3; K/V for (layer, head) are contiguous [T][64] blocks, so a split's keys are one sequential range.
__global__ void __launch_bounds__(64) cross_attn_v4_kernel(const __half* __restrict__ q, const __half* __restrict__ cross,
                                        const int* __restrict__ grp_row0, const int* __restrict__ grp_nrows, const int* __restrict__ grp_slot,
                                        size_t cross_slot_stride, int layer, int T, int D, int H, float scale,
                                        float* __restrict__ part) {
    const int HD = 64, MAXR = 8, NT = 64;
    int g = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    int r0 = grp_row0[g], nr = grp_nrows[g];
    int per = (T + CA_SPLITS - 1) / CA_SPLITS;
    int j0 = sp * per, j1 = min(T, j0 + per);
    int n = j1 - j0;
    const __half* base = cross + (size_t)grp_slot[g] * cross_slot_stride;
    const __half* K = base + (((size_t)(layer * 2 + 0) * H + h) * T) * HD;
    const __half* V = base + (((size_t)(layer * 2 + 1) * H + h) * T) * HD;
    __shared__ float qs[MAXR][64];
    __shared__ float sc[MAXR][192];
    __shared__ float wred[2][MAXR];
    __shared__ float mrow[MAXR];
    __shared__ float2 ored[MAXR][32];
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    for (int i = tid; i < nr * HD; i += NT) qs[i / HD][i % HD] = __half2float(q[(size_t)(r0 + i / HD) * D + h * HD + i % HD]) * scale;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        int jj = tid + u * NT;
        if (jj >= n) break;
        const float4* kp = reinterpret_cast<const float4*>(K + (size_t)(j0 + jj) * HD);
        float4 raw[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) raw[c] = kp[c];
        float acc[MAXR];
#pragma unroll
        for (int r = 0; r < MAXR; ++r) acc[r] = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const __half2* k2 = reinterpret_cast<const __half2*>(&raw[c]);
#pragma unroll
            for (int w2 = 0; w2 < 4; ++w2) {
                float k0 = __low2float(k2[w2]), k1 = __high2float(k2[w2]);
                int i = c * 8 + w2 * 2;
#pragma unroll
                for (int r = 0; r < MAXR; ++r) if (r < nr) acc[r] += qs[r][i] * k0 + qs[r][i + 1] * k1;
            }
        }
        for (int r = 0; r < nr; ++r) sc[r][jj] = acc[r];
    }
    __syncthreads();
    for (int r = 0; r < nr; ++r) {
        float m = -INFINITY;
        for (int j = tid; j < n; j += NT) m = fmaxf(m, sc[r][j]);
        m = wave_max32(m);
        if (lane == 0) wred[wv][r] = m;
    }
    __syncthreads();
    for (int r = 0; r < nr; ++r) {
        float m = fmaxf(wred[0][r], wred[1][r]);
        float z = 0.f;
        for (int j = tid; j < n; j += NT) { float e = __expf(sc[r][j] - m); sc[r][j] = e; z += e; }
        z = wave_sum32(z);
        if (lane == 0 && wv == 0) mrow[r] = m;
        __syncthreads();
        if (lane == 0) wred[wv][r] = z;
    }
    __syncthreads();
    float2 acc[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) acc[r] = make_float2(0.f, 0.f);
    const __half2* V2 = reinterpret_cast<const __half2*>(V + (size_t)j0 * HD) + lane;
    int j = wv;
#pragma unroll 1
    for (; j + 6 < n; j += 8) {
        float2 f0 = __half22float2(V2[(size_t)j * 32]), f1 = __half22float2(V2[(size_t)(j + 2) * 32]);
        float2 f2 = __half22float2(V2[(size_t)(j + 4) * 32]), f3 = __half22float2(V2[(size_t)(j + 6) * 32]);
#pragma unroll
        for (int r = 0; r < MAXR; ++r) if (r < nr) {
            float p0 = sc[r][j], p1 = sc[r][j + 2], p2 = sc[r][j + 4], p3 = sc[r][j + 6];
            acc[r].x += p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x;
            acc[r].y += p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y;
        }
    }
    for (; j < n; j += 2) {
        float2 f0 = __half22float2(V2[(size_t)j * 32]);
        for (int r = 0; r < nr; ++r) { float p0 = sc[r][j]; acc[r].x += p0 * f0.x; acc[r].y += p0 * f0.y; }
    }
    float* pb = part + ((((size_t)g * gridDim.y + h) * CA_SPLITS + sp) * MAXR) * 66;
    if (wv == 1) for (int r = 0; r < nr; ++r) ored[r][lane] = acc[r];
    __syncthreads();
    if (wv == 0) {
        for (int r = 0; r < nr; ++r) {
            float2 o2 = ored[r][lane];
            pb[r * 66 + 2 * lane] = acc[r].x + o2.x;
            pb[r * 66 + 2 * lane + 1] = acc[r].y + o2.y;
            if (lane == 0) { pb[r * 66 + 64] = mrow[r]; pb[r * 66 + 65] = wred[0][r] + wred[1][r]; }
        }
    }
}
}  // namespace

// ================================================================ host launchers
extern "C" {

void vcwk_layernorm(const void* x, void* y, const float* g, const float* b, int rows, int n, float eps, hipStream_t st) {
    hipLaunchKernelGGL((layernorm_kernel<256>), dim3(rows), dim3(256), 0, st, (const __half*)x, (__half*)y, g, b, n, eps);
}

void vcwk_bias_act(void* y, const float* bias, size_t rows, int cols, int gelu, hipStream_t st) {
    size_t n2 = rows * (size_t)cols / 2;
    hipLaunchKernelGGL(bias_act_kernel, dim3((unsigned)((n2 + 255) / 256)), dim3(256), 0, st, (__half*)y, bias, rows, cols, gelu);
}

void vcwk_bias_residual(void* x, const void* t, const float* bias, size_t rows, int cols, hipStream_t st) {
    size_t n2 = rows * (size_t)cols / 2;
    hipLaunchKernelGGL(bias_residual_kernel, dim3((unsigned)((n2 + 255) / 256)), dim3(256), 0, st, (__half*)x, (const __half*)t, bias, rows, cols);
}

void vcwk_im2col_k3(const void* in, void* out, int cin, int tin, int tout, int stride, int cin_major, hipStream_t st) {
    size_t total = (size_t)tout * cin * 3;
    hipLaunchKernelGGL(im2col_k3_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, st, (const __half*)in, (__half*)out, cin, tin, tout, stride, cin_major);
}

void vcwk_conv_gelu_pos(void* y, const float* bias, const float* pos, size_t rows, int cols, hipStream_t st) {
    size_t total = rows * (size_t)cols;
    hipLaunchKernelGGL(conv_gelu_pos_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, st, (__half*)y, bias, pos, rows, cols);
}

void vcwk_softmax_rows(const float* s, void* p, int rows, int n, hipStream_t st) {
    hipLaunchKernelGGL((softmax_rows_kernel<256>), dim3(rows), dim3(256), 0, st, s, (__half*)p, n);
}

void vcwk_embed(const void* tok_emb, const float* pos_emb, const int* tokens, const int* positions, void* x, int rows, int d, hipStream_t st) {
    hipLaunchKernelGGL(embed_kernel, dim3(rows), dim3(256), 0, st, (const __half*)tok_emb, pos_emb, tokens, positions, (__half*)x, d);
}

void vcwk_self_attn(const void* qkv, void* out, void* cache, const int* slots, const int* positions, int layer, int ctx,
                   size_t slot_stride, int rows, int D, int H, float scale, hipStream_t st) {
    hipLaunchKernelGGL((self_attn_kernel<128>), dim3(rows, H), dim3(128), 0, st, (const __half*)qkv, (__half*)out, (__half*)cache,
                       slots, positions, layer, ctx, slot_stride, D, H, scale);
}

void vcwk_cross_attn(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                    int groups, int max_rows, size_t cross_slot_stride, int layer, int T, int KVW, int D, int H, float scale, hipStream_t st) {
    size_t shmem = (size_t)max_rows * T * sizeof(float);
    hipLaunchKernelGGL((cross_attn_kernel<256>), dim3(groups, H), dim3(256), shmem, st, (const __half*)q, (__half*)out, (const __half*)cross,
                       grp_row0, grp_nrows, grp_slot, cross_slot_stride, layer, T, KVW, D, scale);
}

void vcwk_logsoftmax_top6(const void* logits, int rows, int V, const int* suppress, int nsup, const int* blank_rows, const int* blank_ids,
                         int nblank, float* out_lp, int* out_id, hipStream_t st) {
    hipLaunchKernelGGL((logsoftmax_topk_kernel<256, 6>), dim3(rows), dim3(256), (size_t)((V + 31) / 32) * 4, st, (const __half*)logits, V, suppress, nsup,
                       blank_rows, blank_ids, nblank, out_lp, out_id);
}

void vcwk_kv_copy(void* cache, const int* dst, const int* src, const int* lens, int pairs, size_t slot_stride, int layers, int ctx, int D, hipStream_t st) {
    hipLaunchKernelGGL(kv_copy_kernel, dim3(64, pairs), dim3(256), 0, st, (__half*)cache, dst, src, lens, slot_stride, layers, ctx, D);
}

void vcwk_enc_flash_attn(const void* qkv, void* out, int T, int D, int H, int batch, float scale, hipStream_t st) {
    hipLaunchKernelGGL(enc_flash_attn_kernel, dim3((T + 63) / 64, H, batch), dim3(128), 0, st, (const __half*)qkv, (__half*)out, T, D,
                       scale * 1.4426950408889634f);
}

void vcwk_cross_attn_split(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                          int groups, size_t cross_slot_stride, int layer, int T, int KVW, int D, int H, float scale, float* part, hipStream_t st) {
    hipLaunchKernelGGL((cross_attn_split_kernel<128>), dim3(groups, H, CA_SPLITS), dim3(128), 0, st, (const __half*)q, (const __half*)cross,
                       grp_row0, grp_nrows, grp_slot, cross_slot_stride, layer, T, KVW, D, scale, part);
    hipLaunchKernelGGL(cross_attn_combine_kernel, dim3(groups, H), dim3(64), 0, st, (const float*)part, (__half*)out, grp_row0, grp_nrows, D);
}

size_t vcwk_cross_attn_part_floats(int groups, int H) { return (size_t)groups * H * CA_SPLITS * 8 * 66; }

void vcwk_resid_ln(void* x, const void* t, const float* bias, const float* g, const float* b, void* y, int rows, int n, float eps, hipStream_t st) {
    hipLaunchKernelGGL((resid_ln_kernel<256, 5>), dim3(rows), dim3(256), 0, st, (__half*)x, (const __half*)t, bias, g, b, (__half*)y, n, eps);
}

void vcwk_logsoftmax_top6_v2(const void* logits, int rows, int V, const unsigned int* supmask, const int* blank_rows, const int* blank_ids,
                            int nblank, float* out_lp, int* out_id, hipStream_t st) {
    hipLaunchKernelGGL((logsoftmax_topk2_kernel<256, 6>), dim3(rows), dim3(256), 0, st, (const __half*)logits, V, supmask, blank_rows, blank_ids,
                       nblank, out_lp, out_id);
}

void vcwk_cross_attn_v3(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                       int groups, size_t cross_slot_stride, int layer, int T, int KVW, int D, int H, float scale, float* part, hipStream_t st) {
    hipLaunchKernelGGL(cross_attn_v3_kernel, dim3(groups, H, CA_SPLITS), dim3(64), 0, st, (const __half*)q, (const __half*)cross,
                       grp_row0, grp_nrows, grp_slot, cross_slot_stride, layer, T, KVW, D, scale, part);
    hipLaunchKernelGGL(cross_attn_combine_kernel, dim3(groups, H), dim3(64), 0, st, (const float*)part, (__half*)out, grp_row0, grp_nrows, D);
}

void vcwk_enc_flash_attn2(const void* qkv, const float* bqkv, void* out, int T, int D, int H, int batch, float scale, int waves, hipStream_t st) {
    const float sl2 = scale * 1.4426950408889634f;
    if (waves == 8)
        hipLaunchKernelGGL((enc_flash_attn2_kernel<8>), dim3((T + 127) / 128, H, batch), dim3(256), 0, st, (const __half*)qkv, bqkv, (__half*)out, T, D, sl2);
    else
        hipLaunchKernelGGL((enc_flash_attn2_kernel<4>), dim3((T + 63) / 64, H, batch), dim3(128), 0, st, (const __half*)qkv, bqkv, (__half*)out, T, D, sl2);
}

void vcwk_enc_flash_attn3(const void* qkv, const float* bqkv, void* out, int T, int D, int H, int batch, float scale, hipStream_t st) {
    const float sl2 = scale * 1.4426950408889634f;
    hipLaunchKernelGGL((enc_flash_attn3_kernel<8>), dim3((T + 127) / 128, H, batch), dim3(256), 0, st, (const __half*)qkv, bqkv, (__half*)out, T, D, sl2);
}

void vcwk_cross_relayout(const void* in, const float* bias, void* out, int T, int L, int D, int H, hipStream_t st) {
    size_t total = (size_t)T * L * 2 * D / 8;
    hipLaunchKernelGGL(cross_relayout_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, st, (const __half*)in, bias, (__half*)out, T, L, D, H);
}

void vcwk_cross_attn_v4(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                       int groups, size_t cross_slot_stride, int layer, int T, int D, int H, float scale, float* part, hipStream_t st) {
    hipLaunchKernelGGL(cross_attn_v4_kernel, dim3(groups, H, CA_SPLITS), dim3(64), 0, st, (const __half*)q, (const __half*)cross,
                       grp_row0, grp_nrows, grp_slot, cross_slot_stride, layer, T, D, H, scale, part);
    hipLaunchKernelGGL(cross_attn_combine_kernel, dim3(groups, H), dim3(64), 0, st, (const float*)part, (__half*)out, grp_row0, grp_nrows, D);
}

}  // extern "C"
