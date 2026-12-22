// Q4_K and Q5_K GEMM for the LTX-2.5 blocks. The weights stay in the file's format; right before a block runs, ltx_tile_k
// writes them as int8 tiles into one slot that all blocks share. One scale per 256 weights then holds the format's 6-bit
// scales and minimums:
//   weight = d * sc * q - dmin * m = D * w8,  w8 = (q * A + B) >> 8,  A = 256 d sc / D,  B = 256 (128 - dmin m / D) + 128
// The inputs are those of the Q8_0 GEMM: an XStage has one scale per 32 values.
#pragma once
#include "ltx_block_kernels.cuh"

// 128 rows x 64 columns of weights in swz order, and the scale of each row (the same in the 4 stages of 256 columns)
struct alignas(16) KStage {
    int8_t v[128 * 64];
    half D[128];
};
// A matrix of M rows from ggml's block_q4_K (B = 4, 144 bytes) or block_q5_K (B = 5, 176 bytes): F16 d and
// dmin, 12 bytes of 6-bit scales and minimums, 32 bytes of fifth bits (Q5_K), 128 bytes of nibbles. A thread takes one block.
template <int B>
__global__ __launch_bounds__(128) void ltx_tile_k(const uint4* __restrict__ q, KStage* __restrict__ out, int M, int K) {
    constexpr int n4 = B == 5 ? 11 : 9;
    const int m = blockIdx.x * 128 + threadIdx.x, k = blockIdx.y, r = threadIdx.x;
    if (m >= M) return;
    uint4 in[n4];
#pragma unroll
    for (int i = 0; i < n4; ++i) in[i] = q[((size_t)m * (K / 256) + k) * n4 + i];
    const uint32_t* w = (const uint32_t*)in;
    const float2 dm = __half22float2(*(const half2*)&w[0]);
    uint32_t ab[8];
    float sc[8], mn[8], top = 0.f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {  // see get_scale_min_k4 in ggml-quants.c
        const uint32_t lo = w[1] >> (g & 3) * 8, mid = w[2] >> (g & 3) * 8, hi = w[3] >> (g & 3) * 8;
        const uint32_t s6 = g < 4 ? lo & 63u : (hi & 15u) | (lo >> 2 & 48u), m6 = g < 4 ? mid & 63u : (hi >> 4 & 15u) | (mid >> 2 & 48u);
        sc[g] = dm.x * s6;
        mn[g] = dm.y * m6;
        top = fmaxf(top, fmaxf(fabsf(mn[g]), fabsf(sc[g] * ((1 << B) - 1) - mn[g])));
    }
    const half D = __float2half_ru(top / 127.f);
    const float f = top > 0.f ? 256.f / __half2float(D) : 0.f;
#pragma unroll
    for (int g = 0; g < 8; ++g)
        ab[g] = (uint32_t)rintf(sc[g] * f) | (uint32_t)rintf(32768.f + 128.f - mn[g] * f) << 16;
    KStage* t = out + (size_t)blockIdx.x * (K / 64) + k * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t o[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {  // four columns of group g
            const int g = c >> 3, l = c & 7;
            uint32_t v = w[4 + (B - 4) * 8 + s * 8 + l] >> g * 4 & 0x0F0F0F0Fu;
            if (B == 5) v |= (w[4 + l] >> (s * 2 + g) & 0x01010101u) << 4;
            const uint32_t a = ab[s * 2 + g] & 0xffffu, z = (ab[s * 2 + g] >> 16) * 0x00010001u;
            const uint32_t e = (v & 0x00ff00ffu) * a + z, u = (v >> 8 & 0x00ff00ffu) * a + z;  // two 16-bit lanes each
            o[c] = ((e >> 8 & 0x00ff00ffu) | (u & 0xff00ff00u)) ^ 0x80808080u;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
            *(uint4*)&t[s].v[swz(r, c)] = make_uint4(o[c * 4], o[c * 4 + 1], o[c * 4 + 2], o[c * 4 + 3]);
        t[s].D[r] = D;
    }
}

struct KBoth {  // one stage of both operands, copied as one piece
    KStage w;
    XStage x;
};
constexpr int kKST = 3, kKN = 4;
union KSh {
    KBoth s[kKST];
    float ep[8][32][32];
};
// 128 rows x 128 tokens per block, 8 warps of 32 x 64. Blocks run in groups of kKN token blocks, so that neighbours find
// weights and inputs in the L2 cache.
template <class Epi>
__global__ __launch_bounds__(256, 1) void ltx_gemm_k(const KStage* __restrict__ W, const XStage* __restrict__ X, int M,
                                                     int N, int K, Epi epi) {
    constexpr int ST = kKST;
    extern __shared__ __align__(16) char sm_[];
    KSh& s = *(KSh*)sm_;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nk = K / 64, nm = (M + 127) / 128,
              nn = (N + 127) / 128, strip = blockIdx.x / (nm * kKN), in = blockIdx.x % (nm * kKN),
              width = min(kKN, nn - strip * kKN), bm = in / width, bn = strip * kKN + in % width;
    const char *gw = (const char*)(W + (size_t)bm * nk), *gx = (const char*)(X + (size_t)bn * nk);
    auto load = [&](int k) {
        constexpr int nw = sizeof(KStage) / 16, all = sizeof(KBoth) / 16;
        char* d = (char*)&s.s[k % ST] + tid * 16;
        const char *pw = gw + (size_t)k * sizeof(KStage) + tid * 16,
                   *px = gx + (size_t)k * sizeof(XStage) + tid * 16 - nw * 16;
        // Every thread takes the same path but for one select and the last piece: a loop that starts at tid made the
        // compiler emit a dozen branches a stage, 0.48 of 1.96 ms.
#pragma unroll
        for (int i = 0; i < (all + 255) / 256; ++i) {
            const int at = i * 256 + tid;
            if (i * 256 + 255 < all || at < all) cpa16(d + i * 4096, (at < nw ? pw : px) + i * 4096);
        }
        cpa_commit();
    };
#pragma unroll
    for (int k = 0; k < ST - 1; ++k) load(k);  // every K here is >= 2048, i.e. 32 stages
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64, r8 = lane >> 2, c4 = lane & 3, l8 = lane & 7,
              l16 = (lane >> 3) & 1, l32 = lane >> 4;
    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 5][(i >> 2) & 7][i & 3] = 0.f;
    int magic[4];  // each MMA starts from these: 4 registers instead of 64 moves
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(magic[i]) : "n"(kMagicI));
    // The sums of an MMA are converted just before the next MMA of the same tile, 32 columns later, writes over them: they
    // are ready then, and the tensor cores work on while the F32 units add.
    int c[2][8][4];
    float dx[8][2], D[2][2];
#pragma unroll
    for (int i = 0; i < 64; ++i) c[i >> 5][(i >> 2) & 7][i & 3] = magic[i & 3];
#pragma unroll
    for (int i = 0; i < 16; ++i) dx[i >> 1][i & 1] = D[(i >> 1) & 1][i & 1] = 0.f;
    auto add = [&](int j) {
        const float e0 = -kMagicF * dx[j][0], e1 = -kMagicF * dx[j][1];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float* a = acc[i][j];
            const int* z = c[i][j];
            a[0] = fmaf(fmaf(__int_as_float(z[0]), dx[j][0], e0), D[i][0], a[0]);
            a[1] = fmaf(fmaf(__int_as_float(z[1]), dx[j][1], e1), D[i][0], a[1]);
            a[2] = fmaf(fmaf(__int_as_float(z[2]), dx[j][0], e0), D[i][1], a[2]);
            a[3] = fmaf(fmaf(__int_as_float(z[3]), dx[j][1], e1), D[i][1], a[3]);
        }
    };
    for (int k = 0; k < nk; ++k) {
        cpa_wait<ST - 2>();
        __syncthreads();
        if (k + ST - 1 < nk)
            load(k + ST - 1);
        else
            cpa_commit();
        const KStage& w = s.s[k % ST].w;
        const XStage& x = s.s[k % ST].x;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t wf[2][4], xf[4][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) ldm4(wf[i], &w.v[swz(wm + i * 16 + l8 + l16 * 8, b * 2 + l32)]);
#pragma unroll
            for (int j = 0; j < 4; ++j) ldm4(xf[j], &x.v[swz(wn + j * 16 + l8 + l32 * 8, b * 2 + l16)]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                add(j);
                const float4 d = *(const float4*)&x.s[wn + j * 8 + 2 * c4];  // two tokens, two scales each
                dx[j][0] = b ? d.y : d.x;
                dx[j][1] = b ? d.w : d.z;
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    mma_i8(c[i][j], wf[i], xf[j >> 1][(j & 1) * 2], xf[j >> 1][(j & 1) * 2 + 1], magic);
            }
            if (b == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) D[i >> 1][i & 1] = __half2float(w.D[wm + i * 8 + r8]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) add(j);
    // The operand buffers are free now: reuse them to hand each thread whole 32-row blocks, 32 tokens at a time.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    s.ep[warp][j * 8 + 2 * c4 + (l & 1)][i * 16 + r8 + (l >> 1) * 8] = acc[i][h * 4 + j][l];
        __syncwarp();
        const int m = bm * 128 + wm, n = bn * 128 + wn + h * 32 + lane;
        float y[32];
        rd32(y, s.ep[warp][lane]);
        if (m < M && n < N) epi(m, n, y);
    }
}
