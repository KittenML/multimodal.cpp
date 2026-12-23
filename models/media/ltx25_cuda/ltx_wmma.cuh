// The LTX-2.5 matrix kernels for Radeon RX 7000 (gfx11) and RX 9000 (gfx12), in place of the tensor core ones. WMMA:
// c[16][16] += a[16][16] * b[16][16]^T, F16 operands and F32 sums, for a wave of 32 lanes. A lane holds
//   gfx11: 16 values of row `lane % 16` of a and of b, and of c the rows 2 * l + lane / 16 (l < 8) of column lane % 16;
//   gfx12: 8 values, from column lane / 16 * 8 on, and of c the rows lane / 16 * 8 + l.
// (GPUOpen, "Using the matrix cores of AMD RDNA 4"; LLVM's __builtin_amdgcn_wmma_*.)
#pragma once
#include <string>
template <class T, int N>
using vec = T __attribute__((ext_vector_type(N)));
typedef vec<_Float16, 8> h8;
typedef vec<float, 8> f8;

// The chips of LTX_WMMA below. For any other chip the kernels are compiled empty, so the denoiser must not open there.
inline bool ltx_wmma_chip(const std::string& name) {
    const std::string chip = name.substr(0, name.find(':'));  // HIP can add features, for example gfx942:sramecc+
    return chip == "gfx1100" || chip == "gfx1101" || chip == "gfx1102" || chip == "gfx1200" || chip == "gfx1201";
}
#if defined(__gfx1200__) || defined(__gfx1201__)
#define LTX_WMMA 12
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#define LTX_WMMA 11
#endif
#ifdef LTX_WMMA
#if LTX_WMMA == 12
typedef h8 frag;
__device__ __forceinline__ frag read_frag(const h8* lo, const h8* hi, int lane) { return *(lane < 16 ? lo : hi); }
__device__ __forceinline__ f8 wmma(frag a, frag b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int c_row(int l, int lane) { return (lane >> 4) * 8 + l; }
#define LTX_LDS_WAIT "s_wait_dscnt 0"
#else
typedef vec<_Float16, 16> frag;
__device__ __forceinline__ frag read_frag(const h8* lo, const h8* hi, int) {
    frag f;
    f.lo = *lo;
    f.hi = *hi;
    return f;
}
__device__ __forceinline__ f8 wmma(frag a, frag b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ int c_row(int l, int lane) { return l * 2 + (lane >> 4); }
#define LTX_LDS_WAIT "s_waitcnt lgkmcnt(0)"
#endif
// The value of the lane 16 away.
__device__ __forceinline__ uint32_t other(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float other(float v) { return __uint_as_float(other(__float_as_uint(v))); }
// c with the rows lane / 16 * 8 + l in every lane, on both generations.
__device__ __forceinline__ f8 whole_rows(f8 c, int lane) {
#if LTX_WMMA == 11
    f8 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const float mine = lane < 16 ? c[l] : c[l + 4], theirs = other(lane < 16 ? c[l + 4] : c[l]);
        r[l * 2] = lane < 16 ? mine : theirs;
        r[l * 2 + 1] = lane < 16 ? theirs : mine;
    }
    return r;
#else
    return c;
#endif
}
// The waves of a workgroup sit on two compute units, whose local memory accesses are not ordered against each other: wait
// for this wave's own before the barrier.
__device__ __forceinline__ void lds_barrier() {
    asm volatile(LTX_LDS_WAIT ::: "memory");
    __syncthreads();
}
// Finish these sums before the reads that follow. Else the compiler moves the local reads of later products up, and they
// do not fit in the registers.
template <int N>
__device__ __forceinline__ void finish(f8 (&c)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+v"(c[i])::"memory");
}
#endif

// Weights are widened to F16 rows for each multiplication. Rows of 16384 values are 32 KiB apart, so all rows of a tile
// would share a few cache sets (9.6 instead of 5.4 ms on an RX 9070 XT): a gap of one cache line spreads them.
inline __host__ __device__ int row_stride(int K) { return K + 64; }
// Values [v, v + 8) of a block of 256.
__device__ __forceinline__ h8 decode8(const block_q8_0* b, int v) {
    b += v / 32;
    const float d = *(const _Float16*)&b->d;
    h8 r;
#pragma unroll
    for (int l = 0; l < 8; ++l) r[l] = (_Float16)(d * b->qs[v % 32 + l]);
    return r;
}
// Q4_K and Q5_K: eight groups of 32 values with a 6-bit scale and minimum each
template <class B>
__device__ __forceinline__ h8 decode8_k(const B* b, int v) {
    const int s = v / 32, i = v % 32, g = s & 3, at = v / 64 * 32 + i;
    const uint8_t* c = b->scales;
    const int scale = s < 4 ? c[g] & 63 : (c[8 + g] & 15) | (c[g] >> 6) << 4,
              low = s < 4 ? c[4 + g] & 63 : c[8 + g] >> 4 | (c[4 + g] >> 6) << 4;
    const float d = *(const _Float16*)&b->d * scale, m = *(const _Float16*)&b->dmin * low;
    h8 r;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        int q = b->qs[at + l] >> (s & 1) * 4 & 15;
        if constexpr (std::is_same<B, block_q5_K>::value) q |= (b->qh[i + l] >> s & 1) << 4;
        r[l] = (_Float16)(d * q - m);
    }
    return r;
}
__device__ __forceinline__ h8 decode8(const block_q4_K* b, int v) { return decode8_k(b, v); }
__device__ __forceinline__ h8 decode8(const block_q5_K* b, int v) { return decode8_k(b, v); }
template <class B>
__global__ __launch_bounds__(256) void ltx_widen_rows(const void* w, half* out, int M, int K) {
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), v = (threadIdx.x & 31) * 8;
    constexpr int kPer = 256 / (sizeof(B) == sizeof(block_q8_0) ? 32 : 256);
    if (m >= M) return;
    const B* b = (const B*)w + (size_t)m * (K / 256) * kPer;
    h8* o = (h8*)(out + (size_t)m * row_stride(K) + v);
    for (int k = 0; k < K / 256; ++k) o[k * 32] = decode8(b + k * kPer, v);
}
inline void widen_rows(int type, const void* w, half* out, int M, int K, hipStream_t st) {
    const int n = (M + 7) / 8;
    if (type == GGML_TYPE_Q8_0) ltx_widen_rows<block_q8_0><<<n, 256, 0, st>>>(w, out, M, K);
    if (type == GGML_TYPE_Q5_K) ltx_widen_rows<block_q5_K><<<n, 256, 0, st>>>(w, out, M, K);
    if (type == GGML_TYPE_Q4_K) ltx_widen_rows<block_q4_K><<<n, 256, 0, st>>>(w, out, M, K);
}

// y[N][M] = x[N][K] * w[M][K]^T, then the epilogue. A workgroup makes TM x TN values with 16 waves; K streams through two
// windows of local memory. Each window is requested two windows ahead and waits in registers, which hides the latency.
// SX: distance between the rows of X.
constexpr int kGemmThreads = 512, kTM = 256, kTN = 128;
template <class Epi>
__global__ __launch_bounds__(kGemmThreads) void ltx_gemm(const half* __restrict__ W, const half* __restrict__ X, int SX,
                                                         int M, int N, int K, Epi epi) {
#ifdef LTX_WMMA
    constexpr int KC = 32, C = KC / 8, WM = 4, SM = kTM / WM, SN = kTN / (kGemmThreads / 32 / WM), IM = SM / 16, IN = SN / 16,
                  QW = kTM * C / kGemmThreads, QX = kTN * C / kGemmThreads;
    static_assert(QW * kGemmThreads == kTM * C && QX * kGemmThreads == kTN * C, "whole loads for every thread");
    __shared__ __align__(16) h8 lw[2][C][kTM];
    __shared__ __align__(16) h8 lx[2][C][kTN];
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, wm = (tid >> 5) % WM * SM, wn = (tid >> 5) / WM * SN,
              m0 = blockIdx.y * kTM, n0 = blockIdx.x * kTN;
    h8 w[QW], x[QX], w2[QW] = {}, x2[QX] = {};
    auto fetch = [&](h8(&w)[QW], h8(&x)[QX], int k) {
#pragma unroll
        for (int q = 0; q < QW; ++q) {
            const int i = tid + q * kGemmThreads, r = m0 + i / C;
            w[q] = r < M ? *(const h8*)(W + (size_t)r * row_stride(K) + k + i % C * 8) : h8(0);
        }
#pragma unroll
        for (int q = 0; q < QX; ++q) {
            const int i = tid + q * kGemmThreads, r = n0 + i / C;
            x[q] = r < N ? *(const h8*)(X + (size_t)r * SX + k + i % C * 8) : h8(0);
        }
    };
    auto put = [&](int b) {
#pragma unroll
        for (int q = 0; q < QW; ++q) lw[b][(tid + q * kGemmThreads) % C][(tid + q * kGemmThreads) / C] = w[q];
#pragma unroll
        for (int q = 0; q < QX; ++q) lx[b][(tid + q * kGemmThreads) % C][(tid + q * kGemmThreads) / C] = x[q];
    };
    f8 acc[IN][IM] = {};
    fetch(w, x, 0);
    put(0);
    fetch(w, x, KC);
    int b = 0;
#pragma clang loop unroll(disable)
    for (int k = 0; k < K; k += KC) {
        lds_barrier();
        if (k + 2 * KC < K) fetch(w2, x2, k + 2 * KC);
#pragma unroll
        for (int c = 0; c < C; c += 2) {
            frag fw[IM], fx[IN];
#pragma unroll
            for (int i = 0; i < IM; ++i) fw[i] = read_frag(&lw[b][c][wm + i * 16 + l16], &lw[b][c + 1][wm + i * 16 + l16], lane);
#pragma unroll
            for (int j = 0; j < IN; ++j) fx[j] = read_frag(&lx[b][c][wn + j * 16 + l16], &lx[b][c + 1][wn + j * 16 + l16], lane);
#pragma unroll
            for (int j = 0; j < IN; ++j)
#pragma unroll
                for (int i = 0; i < IM; ++i) acc[j][i] = wmma(fw[i], fx[j], acc[j][i]);
#pragma unroll
            for (int j = 0; j < IN; ++j) finish(acc[j]);
        }
        b ^= 1;
        if (k + KC < K) put(b);
#pragma unroll
        for (int q = 0; q < QW; ++q) w[q] = w2[q];
#pragma unroll
        for (int q = 0; q < QX; ++q) x[q] = x2[q];
    }
    // Two products at a time, all loads before the first store: a load after a store waits for memory again.
#pragma unroll
    for (int j = 0; j < IN; ++j)
#pragma unroll
        for (int i = 0; i < IM; i += 2) {
            const int m = m0 + wm + i * 16 + (lane >> 4) * 8, n = n0 + wn + j * 16 + l16;
            if (n >= N) continue;
            typename Epi::Loaded in[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                if (m + (h >> 1) * 16 < M) in[h] = epi.load(m + (h >> 1) * 16 + (h & 1) * 4, n);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const f8 y = whole_rows(acc[j][i + h], lane);
                if (m + h * 16 >= M) continue;
                epi(m + h * 16, n, make_float4(y[0], y[1], y[2], y[3]), in[h * 2]);
                epi(m + h * 16 + 4, n, make_float4(y[4], y[5], y[6], y[7]), in[h * 2 + 1]);
            }
        }
#endif
}

// Attention values are stored for the kernel below: [batch * head][keys / 32][slot][d][8 keys]. A slot holds the 8 keys that
// a lane multiplies with its own softmax weights: neighbours on gfx12, the even or the odd ones of 16 on gfx11.
constexpr int kKeys = 32;
inline __host__ __device__ int key_rows(int T) { return (T + kKeys - 1) / kKeys * kKeys; }
template <class V>
__device__ __forceinline__ void put_value(half* v, int DH, int key, int d, const V& y) {
#ifdef LTX_WMMA
    _Float16* p = (_Float16*)v + (size_t)(key / kKeys) * kKeys * DH;
    const int r = key % kKeys;
#if LTX_WMMA == 12
    p += (r / 8 * DH + d) * 8 + r % 8;
#else
    p += ((r / 16 * 2 + r % 2) * DH + d) * 8 + r % 16 / 2;
#endif
    p[0] = (_Float16)y.x;
    p[8] = (_Float16)y.y;
    p[16] = (_Float16)y.z;
    p[24] = (_Float16)y.w;
#endif
}

// out[token][head * DH + d] = gate * softmax(q k^T / sqrt(DH)) v. A wave owns 16 queries of one head: its queries and its
// 16 x DH sums stay in registers, keys and values stream through two windows of local memory that 16 waves share.
constexpr int kAttnQ = 256;
template <int DH>
__global__ __launch_bounds__(kAttnQ * 2) void ltx_attn(const half* __restrict__ Q, const half* __restrict__ Kp,
                                                       const half* __restrict__ V, const float* __restrict__ gate,
                                                       half* __restrict__ out, int Tq, int Tk, int H) {
#ifdef LTX_WMMA
    constexpr int D = DH / 16, L = kKeys * DH / 8, T = kAttnQ * 2;  // L: loads of 8 values in a window
    // The lanes of a wave read neighbouring keys: they must lie next to each other, or all lanes wait for the same bank.
    __shared__ __align__(16) h8 lk[2][DH / 8][kKeys];
    __shared__ __align__(16) h8 lv[2][kKeys / 8][DH];
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, bh = blockIdx.y, chunks = (Tk + kKeys - 1) / kKeys,
              query = blockIdx.x * kAttnQ + (tid >> 5) * 16 + l16;
    const h8 *gq = (const h8*)Q + ((size_t)bh * Tq + min(query, Tq - 1)) * (DH / 8), *gk = (const h8*)Kp + (size_t)bh * Tk * (DH / 8),
             *gv = (const h8*)V + (size_t)bh * chunks * L;
    frag q[D];
#pragma unroll
    for (int t = 0; t < D; ++t) q[t] = read_frag(gq + 2 * t, gq + 2 * t + 1, lane);
    auto fetch = [&](h8& k, h8& v, int c) {
        if (tid >= L) return;
        k = gk[(size_t)min(c * kKeys + tid / (DH / 8), Tk - 1) * (DH / 8) + tid % (DH / 8)];
        v = gv[(size_t)c * L + tid];
    };
    auto put = [&](int b, h8 k, h8 v) {
        if (tid >= L) return;
        lk[b][tid % (DH / 8)][tid / (DH / 8)] = k;
        ((h8*)lv[b])[tid] = v;
    };
    static_assert(L <= T, "one load for every thread");
    f8 o[D] = {};
    float sum = 0.f, top = -INFINITY;
    const float scale = 1.4426950408889634f / sqrtf((float)DH);  // log2(e) / sqrt(d): the softmax runs in powers of two
    h8 k1 = {}, v1 = {}, k2 = {}, v2 = {};
    fetch(k1, v1, 0);
    put(0, k1, v1);
    if (chunks > 1) fetch(k1, v1, 1);
#pragma clang loop unroll(disable)
    for (int c = 0; c < chunks; ++c) {
        const int b = c & 1;
        lds_barrier();
        if (c + 2 < chunks) fetch(k2, v2, c + 2);
#pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            f8 sums[1] = {}, &s = sums[0];
#pragma unroll
            for (int t = 0; t < D; ++t) {
                s = wmma(read_frag(&lk[b][2 * t][j * 16 + l16], &lk[b][2 * t + 1][j * 16 + l16], lane), q[t], s);
                finish(sums);
            }
            s *= scale;
            if (c + 1 == chunks)
#pragma unroll
                for (int l = 0; l < 8; ++l)
                    if (c * kKeys + j * 16 + c_row(l, lane) >= Tk) s[l] = -INFINITY;
            float m = s[0];
#pragma unroll
            for (int l = 1; l < 8; ++l) m = fmaxf(m, s[l]);
            m = fmaxf(m, other(m));
            if (m > top) {
                const float f = __builtin_amdgcn_exp2f(top - m);
#pragma unroll
                for (int t = 0; t < D; ++t) o[t] *= f;
                sum *= f;
                top = m;
            }
            union {
                h8 h;
                uint32_t u[4];
            } p;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                p.h[l] = (_Float16)__builtin_amdgcn_exp2f(s[l] - top);
                sum += (float)p.h[l];
            }
#if LTX_WMMA == 12
            const frag w = p.h;
#else
            decltype(p) even, odd;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t theirs = other(p.u[l]);
                even.u[l] = lane < 16 ? p.u[l] : theirs;
                odd.u[l] = lane < 16 ? theirs : p.u[l];
            }
            frag w;
            w.lo = even.h;
            w.hi = odd.h;
#endif
#pragma unroll
            for (int t = 0; t < D; ++t) {
                o[t] = wmma(read_frag(&lv[b][j * 2][t * 16 + l16], &lv[b][j * 2 + 1][t * 16 + l16], lane), w, o[t]);
                asm volatile("" : "+v"(o[t])::"memory");
            }
        }
        if (c + 1 < chunks) put(b ^ 1, k1, v1);
        k1 = k2;
        v1 = v2;
    }
    if (query >= Tq) return;
    const int n = bh / H * Tq + query, h = bh % H;
    const float g = gate[(size_t)n * H + h] / (sum + other(sum));
#pragma unroll
    for (int t = 0; t < D; ++t)
        *(h8*)((_Float16*)out + ((size_t)n * H + h) * DH + t * 16 + (lane >> 4) * 8) = __builtin_convertvector(whole_rows(o[t], lane) * g, h8);
#endif
}
