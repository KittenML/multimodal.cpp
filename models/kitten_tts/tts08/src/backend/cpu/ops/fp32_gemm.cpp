#include <type_traits>
#include "../ops_neon.hpp"
#include "engine/free_hint.hpp"
#include "profile_internal.hpp"
#include "work_split.hpp"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

// ──────────────────────────────────────────────────────────────
// FP32 GEMM kernels — weight packing + SGEMM + gemm_fp32.
// Weight packing: [C_out, K] → [C_out_pad/TILE, K, TILE]
// ──────────────────────────────────────────────────────────────

// Tile = number of output channels per co_blk (= SIMD width for floats)
#if defined(__AVX512F__)
static constexpr int TILE = 16;
#elif defined(__AVX2__)
static constexpr int TILE = 8;
#else
static constexpr int TILE = 4;   // NEON / scalar
#endif

// Number of M-rows in main tile
static constexpr int MR = 8;

// ──────────────────────────────────────────────────────────────
// track E (lowend) L1: SSE2 tiles for x86-64 builds without AVX2/FMA (x86-64 baseline: Pentium/Celeron up to
// Comet Lake, Atom/Goldmont Celerons, pre-Haswell Core). Before this, such builds ran the scalar fallback loops below.
// TILE = 4 here (one __m128 per packed co_blk). A tile is 4 rows x 8 cols (two co_blks): 8 accumulators, 2 weight
// vectors, 1 broadcast and 1 product register = 12 of the 16 xmm registers. No FMA on these CPUs: each step is
// mulps then addps; per element the sum still runs kp ascending, k ascending, as in the scalar loop.
// KITTEN_FP32_SSE=0 falls back to the scalar loops (A/B switch).
// ──────────────────────────────────────────────────────────────
#if !defined(__ARM_NEON) && !defined(__AVX2__) && !defined(__AVX512F__) && defined(__SSE2__)
#include <emmintrin.h>
#define KT_FP32_SSE 1
static bool fp32_sse_enabled() {
    static const bool on = [] { const char* e = std::getenv("KITTEN_FP32_SSE"); return !(e && e[0] == '0'); }();
    return on;
}
// Rows [m, m+4) x cols [n0, n0+8): B0 / B1 = packed panels of co_blk / co_blk+1 at kp = 0 (stride kp_stride floats
// per kp); A row r of tap kp = A_base + (m + r + kp*dil) * lda.
static inline __attribute__((always_inline)) void sse_rows4_cols8(
    const float* A_base, int lda, const float* B0, const float* B1, size_t kp_stride, int ks, int dil, int K,
    const float* bias, float* C, int ldc, int m, int n0, bool relu)
{
    __m128 c0a = _mm_setzero_ps(), c0b = _mm_setzero_ps(), c1a = _mm_setzero_ps(), c1b = _mm_setzero_ps();
    __m128 c2a = _mm_setzero_ps(), c2b = _mm_setzero_ps(), c3a = _mm_setzero_ps(), c3b = _mm_setzero_ps();
    for (int kp = 0; kp < ks; ++kp) {
        const float* b0 = B0 + (size_t)kp * kp_stride;
        const float* b1 = B1 + (size_t)kp * kp_stride;
        const float* a0 = A_base + (size_t)(m + 0 + kp * dil) * lda;
        const float* a1 = A_base + (size_t)(m + 1 + kp * dil) * lda;
        const float* a2 = A_base + (size_t)(m + 2 + kp * dil) * lda;
        const float* a3 = A_base + (size_t)(m + 3 + kp * dil) * lda;
#pragma GCC unroll 2
        for (int k = 0; k < K; ++k) {
            const __m128 vb0 = _mm_loadu_ps(b0 + (size_t)k * 4), vb1 = _mm_loadu_ps(b1 + (size_t)k * 4);
            __m128 x;
            x = _mm_set1_ps(a0[k]); c0a = _mm_add_ps(c0a, _mm_mul_ps(vb0, x)); c0b = _mm_add_ps(c0b, _mm_mul_ps(vb1, x));
            x = _mm_set1_ps(a1[k]); c1a = _mm_add_ps(c1a, _mm_mul_ps(vb0, x)); c1b = _mm_add_ps(c1b, _mm_mul_ps(vb1, x));
            x = _mm_set1_ps(a2[k]); c2a = _mm_add_ps(c2a, _mm_mul_ps(vb0, x)); c2b = _mm_add_ps(c2b, _mm_mul_ps(vb1, x));
            x = _mm_set1_ps(a3[k]); c3a = _mm_add_ps(c3a, _mm_mul_ps(vb0, x)); c3b = _mm_add_ps(c3b, _mm_mul_ps(vb1, x));
        }
    }
    const __m128 ba = bias ? _mm_loadu_ps(bias + n0) : _mm_setzero_ps();
    const __m128 bb = bias ? _mm_loadu_ps(bias + n0 + 4) : _mm_setzero_ps();
    const __m128 z = _mm_setzero_ps();
    auto st = [&](__m128 va, __m128 vb, int r) __attribute__((always_inline)) {
        va = _mm_add_ps(va, ba); vb = _mm_add_ps(vb, bb);
        if (relu) { va = _mm_max_ps(va, z); vb = _mm_max_ps(vb, z); }
        _mm_storeu_ps(C + (size_t)(m + r) * ldc + n0, va);
        _mm_storeu_ps(C + (size_t)(m + r) * ldc + n0 + 4, vb);
    };
    st(c0a, c0b, 0); st(c1a, c1b, 1); st(c2a, c2b, 2); st(c3a, c3b, 3);
}
// Rows [m, m+8) x cols [n0, n0+4) (one full co_blk): 8 accumulators.
static inline __attribute__((always_inline)) void sse_rows8_cols4(
    const float* A_base, int lda, const float* B0, size_t kp_stride, int ks, int dil, int K,
    const float* bias, float* C, int ldc, int m, int n0, bool relu)
{
    __m128 c0 = _mm_setzero_ps(), c1 = _mm_setzero_ps(), c2 = _mm_setzero_ps(), c3 = _mm_setzero_ps();
    __m128 c4 = _mm_setzero_ps(), c5 = _mm_setzero_ps(), c6 = _mm_setzero_ps(), c7 = _mm_setzero_ps();
    for (int kp = 0; kp < ks; ++kp) {
        const float* b0 = B0 + (size_t)kp * kp_stride;
        const float* a = A_base + (size_t)(m + kp * dil) * lda;
        for (int k = 0; k < K; ++k) {
            const __m128 vb = _mm_loadu_ps(b0 + (size_t)k * 4);
            c0 = _mm_add_ps(c0, _mm_mul_ps(vb, _mm_set1_ps(a[0 * (size_t)lda + k])));
            c1 = _mm_add_ps(c1, _mm_mul_ps(vb, _mm_set1_ps(a[1 * (size_t)lda + k])));
            c2 = _mm_add_ps(c2, _mm_mul_ps(vb, _mm_set1_ps(a[2 * (size_t)lda + k])));
            c3 = _mm_add_ps(c3, _mm_mul_ps(vb, _mm_set1_ps(a[3 * (size_t)lda + k])));
            c4 = _mm_add_ps(c4, _mm_mul_ps(vb, _mm_set1_ps(a[4 * (size_t)lda + k])));
            c5 = _mm_add_ps(c5, _mm_mul_ps(vb, _mm_set1_ps(a[5 * (size_t)lda + k])));
            c6 = _mm_add_ps(c6, _mm_mul_ps(vb, _mm_set1_ps(a[6 * (size_t)lda + k])));
            c7 = _mm_add_ps(c7, _mm_mul_ps(vb, _mm_set1_ps(a[7 * (size_t)lda + k])));
        }
    }
    const __m128 bv = bias ? _mm_loadu_ps(bias + n0) : _mm_setzero_ps();
    const __m128 z = _mm_setzero_ps();
    auto st = [&](__m128 v, int r) __attribute__((always_inline)) {
        v = _mm_add_ps(v, bv);
        if (relu) v = _mm_max_ps(v, z);
        _mm_storeu_ps(C + (size_t)(m + r) * ldc + n0, v);
    };
    st(c0, 0); st(c1, 1); st(c2, 2); st(c3, 3); st(c4, 4); st(c5, 5); st(c6, 6); st(c7, 7);
}
// Every full 8-row tile mi in [mi_s, mi_e) x co_blk in [co_s, co_e): MC-blocked (4 row tiles = 32 rows of A stay in
// cache while the weight panels stream), pairs of full co_blks as 4x8 tiles, a lone full co_blk as 8x4, and a
// partial last co_blk (C_out % 4 != 0) by the scalar loop. Returns nothing; the caller's tail-row code is unchanged.
static void sse_kfused_tiles(const float* A_base, int lda, const float* B, int ks, int dil, int K, int N,
                             const float* bias, float* C, bool relu, int mi_s, int mi_e, int co_s, int co_e)
{
    const size_t kp_stride = (size_t)K * 4;              // floats per (co_blk, kp) panel
    const size_t blk_stride = (size_t)ks * kp_stride;    // floats per co_blk
    int pair_end = co_s;
    while (pair_end + 1 < co_e && (pair_end + 2) * 4 <= N) pair_end += 2;
    constexpr int MC_TILES = 4;
    for (int mc = mi_s; mc < mi_e; mc += MC_TILES) {
        const int mc_end = std::min(mc + MC_TILES, mi_e);
        for (int cb = co_s; cb < pair_end; cb += 2) {
            const float* B0 = B + (size_t)cb * blk_stride;
            const float* B1 = B0 + blk_stride;
            for (int mi = mc; mi < mc_end; ++mi) {
                sse_rows4_cols8(A_base, lda, B0, B1, kp_stride, ks, dil, K, bias, C, N, mi * MR + 0, cb * 4, relu);
                sse_rows4_cols8(A_base, lda, B0, B1, kp_stride, ks, dil, K, bias, C, N, mi * MR + 4, cb * 4, relu);
            }
        }
        for (int cb = pair_end; cb < co_e; ++cb) {
            const int n0 = cb * 4, n_valid = std::min(4, N - n0);
            const float* B0 = B + (size_t)cb * blk_stride;
            for (int mi = mc; mi < mc_end; ++mi) {
                const int m = mi * MR;
                if (n_valid == 4) { sse_rows8_cols4(A_base, lda, B0, kp_stride, ks, dil, K, bias, C, N, m, n0, relu); continue; }
                float acc[MR][4] = {};
                for (int kp = 0; kp < ks; ++kp)
                    for (int r = 0; r < MR; ++r) {
                        const float* ar = A_base + (size_t)(m + r + kp * dil) * lda;
                        const float* bp = B0 + (size_t)kp * kp_stride;
                        for (int k = 0; k < K; ++k)
                            for (int oc = 0; oc < n_valid; ++oc) acc[r][oc] += ar[k] * bp[k * 4 + oc];
                    }
                for (int r = 0; r < MR; ++r)
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = acc[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                        C[(size_t)(m + r) * N + n0 + oc] = relu ? std::max(0.f, v) : v;
                    }
            }
        }
    }
}
#endif

// kfp32 Q12: AVX2 K-fused conv runs each 8-row dual tile as two 4-row halves (no register spills); read once,
// KITTEN_FP32_AVX2_H4=0 turns it off. Values are the same either way.
[[maybe_unused]] static bool fp32_avx2_h4_enabled() {
    static const bool on = [] { const char* e = std::getenv("KITTEN_FP32_AVX2_H4"); return !(e && e[0] == '0'); }();
    return on;
}
// kfp32 Q14: AVX2 K-fused conv / sgemm 4 x 24 triple tile (12 accumulators); read once. Default on (Zen 4 in AVX2
// mode -3 to -6%, Raptor Lake medium -9%), but off on Zen 2: the EPYC 7K62 screen (Q18, notes/kfp32.md) ran 5-10%
// slower with it at 48 threads. KITTEN_FP32_AVX2_T3=0 / =1 forces it (only used with the 4-row halves). Values are the
// same either way.
[[maybe_unused]] static bool fp32_avx2_t3_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("KITTEN_FP32_AVX2_T3");
        if (e && e[0] == '0') return false;
        if (e && e[0] == '1') return true;
#if defined(__x86_64__) || defined(__i386__)
        __builtin_cpu_init();
        return __builtin_cpu_is("znver2") == 0;
#else
        return true;
#endif
    }();
    return on;
}
// kfp32 Q15: sgemm one-row tail path with 4 column blocks in flight (LSTM recurrent mat-vec); read once,
// KITTEN_FP32_TAIL4=0 turns it off. Values are the same either way.
[[maybe_unused]] static bool fp32_tail4_enabled() {
    static const bool on = [] { const char* e = std::getenv("KITTEN_FP32_TAIL4"); return !(e && e[0] == '0'); }();
    return on;
}
// kfp32 Q10: AVX-512 dual N-tile switch for the K-fused conv kernel, read once. Default: on for Intel CPUs (Xeon 6152
// Skylake-SP: -6% wall, bit-identical), off elsewhere (Zen 4 7945HX: no gain, so the screened single tile stays).
// KITTEN_FP32_NT2=1 / =0 forces it on / off. Values are the same either way.
[[maybe_unused]] static bool fp32_nt2_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("KITTEN_FP32_NT2");
        if (e && e[0] == '0') return false;
        if (e && e[0] == '1') return true;
#if defined(__x86_64__) || defined(__i386__)
        __builtin_cpu_init();
        return __builtin_cpu_is("intel") != 0;
#else
        return false;
#endif
    }();
    return on;
}


// ──────────────────────────────────────────────────────────────
// pack_weights_f32
//   w:     [C_out, K]  (K = C_in * kH * kW, NHWC-reordered)
//   →      [Co_t, K, TILE]  where Co_t = ceil(C_out / TILE)
// Zero-padded for C_out not a multiple of TILE.
// ──────────────────────────────────────────────────────────────
float* pack_weights_f32(const float* w, int C_out, int K)
{
    const int Co_t = (C_out + TILE - 1) / TILE;
    const size_t sz = (size_t)Co_t * K * TILE;
    float* packed = new float[sz]();   // zero-initialised
    for (int co_blk = 0; co_blk < Co_t; ++co_blk) {
        for (int k = 0; k < K; ++k) {
            for (int oc = 0; oc < TILE; ++oc) {
                const int co = co_blk * TILE + oc;
                if (co < C_out)
                    packed[(size_t)co_blk * K * TILE + k * TILE + oc] = w[co * K + k];
            }
        }
    }
    return packed;
}

void free_packed_f32(float* p)
{
    kitten_free_hint_block(p);  // mode-kitten Q22 (Apple low-memory only)
    delete[] p;
}

size_t packed_f32_elems(int C_out, int K)
{
    const int Co_t = (C_out + TILE - 1) / TILE;
    return (size_t)Co_t * K * TILE;
}

// ──────────────────────────────────────────────────────────────
// pack_merged_weights_f32
//   w: [C_out, kernel_size, C_in_g]  (NHWC layout after reorder)
//   → B_merged: [Co_t, kernel_size, C_in_g, TILE]
//   Access: B_merged[(co_blk * kernel_size + kp) * C_in_g * TILE + k * TILE + oc]
// ──────────────────────────────────────────────────────────────
float* pack_merged_weights_f32(const float* w, int C_out, int C_in_g, int kernel_size)
{
    const int Co_t = (C_out + TILE - 1) / TILE;
    const size_t sz = (size_t)Co_t * kernel_size * C_in_g * TILE;
    float* packed = new float[sz]();
    for (int co_blk = 0; co_blk < Co_t; ++co_blk) {
        for (int kp = 0; kp < kernel_size; ++kp) {
            float* dst = packed + ((size_t)co_blk * kernel_size + kp) * C_in_g * TILE;
            for (int k = 0; k < C_in_g; ++k) {
                for (int oc = 0; oc < TILE; ++oc) {
                    const int co = co_blk * TILE + oc;
                    if (co < C_out)
                        dst[k * TILE + oc] = w[(size_t)co * kernel_size * C_in_g + (size_t)kp * C_in_g + k];
                }
            }
        }
    }
    return packed;
}

// ──────────────────────────────────────────────────────────────
// sgemm_f32
//   A:        [M, K]          row-major float
//   B_packed: [Co_t, K, TILE] packed floats
//   bias:     [N]  or nullptr
//   C:        [M, N]          row-major float (output)
//   relu:     apply max(0, ·) after bias add
//
// Recursive OMP dispatch: call with in_parallel=false from outside
// a parallel region; the function forks a team and calls itself
// with in_parallel=true inside.  Inside the team each thread
// independently computes its share of output tiles.
//
// Hybrid M/N partition (mirrors INT8 gemm_int8_neon):
//   M >= N  →  M-partition: thread tid owns m-tiles [mi_s, mi_e)
//   M <  N  →  N-partition: thread tid owns co_blks [co_s, co_e)
// ──────────────────────────────────────────────────────────────
#if defined(__APPLE__) && defined(__ARM_NEON) && defined(KITTEN_HAVE_ACCELERATE)
// mode-kitten Q24: route large sgemm_f32 calls to Accelerate's cblas_sgemm (fp32 in, fp32 accumulate; on Apple silicon
// Accelerate runs SGEMM on the matrix unit). Off unless KITTEN_ACCEL_SGEMM=1. Thread count is set explicitly
// (BLASSetThreading) from the OpenMP thread count, so "-t 1" means one CPU thread driving the unit.
// track-f-ios: KITTEN_ACCEL_LEGACY_CBLAS=1 for deployment targets below iOS 16.4 / macOS 13.3, where the new LAPACK
// interface (ACCELERATE_NEW_LAPACK) is unavailable: the legacy cblas_sgemm is the same SGEMM entry point with int dims.
// BLASSetThreading does not exist there; Accelerate's own threading is then capped by VECLIB_MAXIMUM_THREADS (env).
#if !defined(KITTEN_ACCEL_LEGACY_CBLAS)
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include "../arm_isa.hpp"
static size_t kitten_accel_sgemm_min() {
    static const size_t v = [] {
        const char* e = std::getenv("KITTEN_ACCEL_SGEMM");
#if defined(KITTEN_ACCEL_SGEMM_DEFAULT_ON)
        // iOS builds (CMake KITTEN_ACCELERATE_DEFAULT=ON) use the route by default on Apple A13 and newer, whose
        // Accelerate runs SGEMM on the matrix unit (iPhone SE 2020, mini, 2 threads: RTF 0.135 vs 0.268 without).
        // A13 is the first with the dot-product instructions, so that flag tells them apart. On older chips
        // Accelerate is slower than the NEON kernels (iPhone 7: 0.524 vs 0.424), so they keep NEON.
        // KITTEN_ACCEL_SGEMM=1 / 0 forces it on / off.
        if (e && e[0] == '0') return (size_t)0;
        if ((!e || !e[0]) && kt_arm_isa_hw() < KT_ARM_DOTPROD) return (size_t)0;
#else
        if (!e || !e[0] || e[0] == '0') return (size_t)0;
#endif
        const char* m = std::getenv("KITTEN_ACCEL_SGEMM_MIN");          // min M*K*N for the Accelerate route
        return (size_t)((m && m[0]) ? std::max(1L, std::atol(m)) : 262144L);
    }();
    return v;
}
// Q24d probes: KITTEN_ACCEL_MT=0 keeps Accelerate single-threaded at any -t; KITTEN_ACCEL_MBLOCK=R splits M into R-row
// GEMMs (bounds Accelerate's internal A packing for long chunks). Defaults: MT follows -t, no blocking.
static int kitten_accel_mblock() {
    static const int v = [] { const char* e = std::getenv("KITTEN_ACCEL_MBLOCK"); return (e && e[0]) ? std::max(0, std::atoi(e)) : 0; }();
    return v;
}
static void sgemm_f32_accel_threads()
{
    static thread_local int threading_set = -1;
    static const bool allow_mt = [] { const char* e = std::getenv("KITTEN_ACCEL_MT"); return !(e && e[0] == '0'); }();
    const int want = (allow_mt && omp_get_max_threads() > 1) ? 1 : 0;
    if (threading_set != want) {
#if !defined(KITTEN_ACCEL_LEGACY_CBLAS) && \
    ((defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
     (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000))
        // BLASSetThreading exists from the macOS 15 / iOS 18 SDKs on; older SDKs keep Accelerate's own threading.
        if (__builtin_available(macOS 15.0, iOS 18.0, *))
            BLASSetThreading(want ? BLAS_THREADING_MULTI_THREADED : BLAS_THREADING_SINGLE_THREADED);
#endif
        threading_set = want;
    }
}
// Q24e: panel -> row-major unpack, blocked over 8 k-rows so each destination cache line (16 floats = 4 panels) is
// filled completely while it is hot. src = [Co_t, Krows, 4] panels with panel stride pstride floats; dst = [Krows, N].
static void accel_unpack_panels(const float* src, size_t pstride, int Krows, int N, float* dst)
{
    const int Co_t = (N + 3) / 4, full = N / 4;
    for (int k0 = 0; k0 < Krows; k0 += 8) {
        const int k1 = std::min(Krows, k0 + 8);
        for (int cb = 0; cb < full; ++cb) {
            const float* sp = src + (size_t)cb * pstride;
            for (int k = k0; k < k1; ++k) vst1q_f32(dst + (size_t)k * N + cb * 4, vld1q_f32(sp + (size_t)k * 4));
        }
        for (int cb = full; cb < Co_t; ++cb) {
            const float* sp = src + (size_t)cb * pstride; const int nv = N - cb * 4;
            for (int k = k0; k < k1; ++k) for (int j = 0; j < nv; ++j) dst[(size_t)k * N + cb * 4 + j] = sp[(size_t)k * 4 + j];
        }
    }
}
static void sgemm_f32_accel(const float* A, const float* B_packed, const float* bias, float* C, bool relu,
                            int M, int K, int N)
{
    sgemm_f32_accel_threads();
    // B_packed is [Co_t, K, 4] (NEON TILE = 4): unpack to row-major [K, N] once per call (K*N, << M*K*N work).
    thread_local std::vector<float> b;
    if (b.size() < (size_t)K * N) b.resize((size_t)K * N);
    accel_unpack_panels(B_packed, (size_t)K * 4, K, N, b.data());
    const int mb = kitten_accel_mblock() > 0 ? kitten_accel_mblock() : M;
    for (int m0 = 0; m0 < M; m0 += mb)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, std::min(mb, M - m0), N, K, 1.0f, A + (size_t)m0 * K, K,
                    b.data(), N, 0.0f, C + (size_t)m0 * N, N);
    if (bias || relu) {
        for (int m = 0; m < M; ++m) {
            float* c = C + (size_t)m * N;
            for (int n = 0; n < N; ++n) { float v = c[n] + (bias ? bias[n] : 0.f); c[n] = relu ? std::max(v, 0.f) : v; }
        }
    }
}
#endif

#if defined(__ARM_NEON) && !defined(__AVX2__)
// kokoro-phone: NEON tile kernels (defined with conv1d_kfused_sgemm_f32 below); sgemm_f32 uses them as the
// kernel_size = 1 case when kt_neon_tile is set (B layout [Co_t, K, 4] is the same; same per-element order).
static void kfused_n10x8_rows(const float* A, const float* B, const float* bias, float* C, bool relu, int m0, int m1,
                              int C_in, int C_out, int ks, int dil, const float* residual);
static void kfused_n6x16_rows(const float* A, const float* B, const float* bias, float* C, bool relu, int m0, int m1,
                              int C_in, int C_out, int ks, int dil, const float* residual);
extern int kt_neon_tile;
#endif
void sgemm_f32(
    const float* A,
    const float* B_packed,
    const float* bias,
    float*       C,
    bool         relu,
    int M, int K, int N,
    bool in_parallel,
    StreamHandle /* stream */)
{
    const bool _profile_sgemm = g_ops_profile_enabled && !in_parallel;
    const double _t0_sgemm = _profile_sgemm ? now_ms() : 0.0;
#if defined(__APPLE__) && defined(__ARM_NEON) && defined(KITTEN_HAVE_ACCELERATE)
    if (!in_parallel && !omp_in_parallel()) {
        const size_t amin = kitten_accel_sgemm_min();
        if (amin && M >= 16 && (size_t)M * K * N >= amin) {   // Q24b: M >= 16 keeps LSTM steps (M=1) on NEON
            sgemm_f32_accel(A, B_packed, bias, C, relu, M, K, N);
            if (_profile_sgemm) g_sgemm_total_ms += now_ms() - _t0_sgemm;
            return;
        }
    }
#endif

#if defined(__ARM_NEON) && !defined(__AVX2__)
    if (kt_neon_tile && !in_parallel) {
        const int R = kt_neon_tile == 1 ? 10 : 6, W = kt_neon_tile == 1 ? 8 : 16;
        if (N % W == 0 && M >= R) {
            const int full = M - M % R, tiles = full / R;
            auto rows = [&](int a, int b) {
                if (kt_neon_tile == 1) kfused_n10x8_rows(A, B_packed, bias, C, relu, a, b, K, N, 1, 1, nullptr);
                else kfused_n6x16_rows(A, B_packed, bias, C, relu, a, b, K, N, 1, 1, nullptr);
            };
#ifdef _OPENMP
            const int nthreads = omp_in_parallel() ? 1 : omp_get_max_threads();
            if (nthreads > 1 && tiles >= 2 * nthreads && (size_t)M * K * N >= 2000000UL) {
#pragma omp parallel num_threads(nthreads)
                {
                    const int t = omp_get_thread_num(), n = omp_get_num_threads();
                    // The dynamic split (kt_dynamic_chunks() > 0, set for mixed-speed core
                    // sets) for the NEON tile too: n x chunks ranges handed out as threads finish; same tiles, same values.
                    const int dyn = kt_dynamic_chunks();
                    if (dyn > 0 && n > 1) {
                        const int chunks = std::max(1, std::min(tiles, n * dyn));
#pragma omp for schedule(dynamic, 1) nowait
                        for (int c = 0; c < chunks; ++c)
                            rows((int)((long)tiles * c / chunks) * R, (int)((long)tiles * (c + 1) / chunks) * R);
                    } else {
                        const int a = (int)((long)tiles * t / n), b = (int)((long)tiles * (t + 1) / n);
                        rows(a * R, b * R);
                    }
                }
            } else
#endif
            rows(0, full);
            if (full < M)
                sgemm_f32(A + (size_t)full * K, B_packed, bias, C + (size_t)full * N, relu, M - full, K, N,
                          /*in_parallel=*/true, nullptr);
            if (_profile_sgemm) g_sgemm_total_ms += now_ms() - _t0_sgemm;
            return;
        }
    }
#endif
    if (!in_parallel) {
#ifdef _OPENMP
        // Only fork a new team if NOT already inside a parallel region.
        // When called inside an existing parallel region (e.g. from the Winograd
        // pos-parallel loop), we compute the full GEMM single-threaded on the
        // calling thread (tid=0, nT=1 override below).
        //
        // Also skip forking for tiny GEMMs (M=1 LSTM scan steps): fork overhead
        // (~5-10 µs) dominates over the compute benefit for < 2M FLOPs.
        if (!omp_in_parallel()) {
            const int nthreads = omp_get_max_threads();
            if (nthreads > 1 && (size_t)M * K * N >= 2000000UL) {
#pragma omp parallel num_threads(nthreads)
                sgemm_f32(A, B_packed, bias, C, relu, M, K, N, /*in_parallel=*/true, nullptr);
                if (_profile_sgemm) g_sgemm_total_ms += now_ms() - _t0_sgemm;
                return;
            }
        }
        // Inside a parallel region or single-threaded → run as tid=0, nT=1
#endif
    }

#ifdef _OPENMP
    const int tid = in_parallel ? omp_get_thread_num() : 0;
    const int nT  = in_parallel ? omp_get_num_threads() : 1;
#else
    const int tid = 0, nT = 1;
#endif

    const int Co_t    = (N + TILE - 1) / TILE;
    const int m_tiles = M / MR;

    const bool n_part = (nT > 1) && (M < N);
    kt_split_tiles(n_part, m_tiles, Co_t, tid, nT, in_parallel,
                   [&](const int mi_s, const int mi_e, const int co_s, const int co_e, const bool tail) {

#ifdef __ARM_NEON
    // ── NEON path: mi-outer, co_blk-inner (MR=8 rows) ────────────────────
    for (int mi = mi_s; mi < mi_e; ++mi) {
        const int m = mi * MR;
        const float* a0 = A + (size_t)(m+0) * K;
        const float* a1 = A + (size_t)(m+1) * K;
        const float* a2 = A + (size_t)(m+2) * K;
        const float* a3 = A + (size_t)(m+3) * K;
        const float* a4 = A + (size_t)(m+4) * K;
        const float* a5 = A + (size_t)(m+5) * K;
        const float* a6 = A + (size_t)(m+6) * K;
        const float* a7 = A + (size_t)(m+7) * K;

        int co_blk = co_s;

        // ── NEON: 8 rows × 8 cols (dual co_blk) ──────────────────────
        {
            const float32x4_t zero_v = vdupq_n_f32(0.f);
            for (; co_blk + 1 < co_e && (co_blk + 2) * TILE <= N; co_blk += 2) {
                const float* bp0 = B_packed + (size_t)co_blk * K * 4;
                const float* bp1 = B_packed + (size_t)(co_blk + 1) * K * 4;
                const int n0a = co_blk * 4, n0b = (co_blk + 1) * 4;

                float32x4_t acc0a=vdupq_n_f32(0), acc0b=vdupq_n_f32(0);
                float32x4_t acc1a=vdupq_n_f32(0), acc1b=vdupq_n_f32(0);
                float32x4_t acc2a=vdupq_n_f32(0), acc2b=vdupq_n_f32(0);
                float32x4_t acc3a=vdupq_n_f32(0), acc3b=vdupq_n_f32(0);
                float32x4_t acc4a=vdupq_n_f32(0), acc4b=vdupq_n_f32(0);
                float32x4_t acc5a=vdupq_n_f32(0), acc5b=vdupq_n_f32(0);
                float32x4_t acc6a=vdupq_n_f32(0), acc6b=vdupq_n_f32(0);
                float32x4_t acc7a=vdupq_n_f32(0), acc7b=vdupq_n_f32(0);

                int k = 0;
                for (; k + 3 < K; k += 4) {
                    float32x4_t ba0 = vld1q_f32(bp0 + k*4 +  0);
                    float32x4_t ba1 = vld1q_f32(bp0 + k*4 +  4);
                    float32x4_t ba2 = vld1q_f32(bp0 + k*4 +  8);
                    float32x4_t ba3 = vld1q_f32(bp0 + k*4 + 12);
                    float32x4_t bb0 = vld1q_f32(bp1 + k*4 +  0);
                    float32x4_t bb1 = vld1q_f32(bp1 + k*4 +  4);
                    float32x4_t bb2 = vld1q_f32(bp1 + k*4 +  8);
                    float32x4_t bb3 = vld1q_f32(bp1 + k*4 + 12);
                    float32x4_t av0 = vld1q_f32(a0 + k);
                    float32x4_t av1 = vld1q_f32(a1 + k);
                    float32x4_t av2 = vld1q_f32(a2 + k);
                    float32x4_t av3 = vld1q_f32(a3 + k);
                    float32x4_t av4 = vld1q_f32(a4 + k);
                    float32x4_t av5 = vld1q_f32(a5 + k);
                    float32x4_t av6 = vld1q_f32(a6 + k);
                    float32x4_t av7 = vld1q_f32(a7 + k);
                    // Row 0
                    acc0a = vfmaq_laneq_f32(acc0a, ba0, av0, 0);
                    acc0a = vfmaq_laneq_f32(acc0a, ba1, av0, 1);
                    acc0a = vfmaq_laneq_f32(acc0a, ba2, av0, 2);
                    acc0a = vfmaq_laneq_f32(acc0a, ba3, av0, 3);
                    acc0b = vfmaq_laneq_f32(acc0b, bb0, av0, 0);
                    acc0b = vfmaq_laneq_f32(acc0b, bb1, av0, 1);
                    acc0b = vfmaq_laneq_f32(acc0b, bb2, av0, 2);
                    acc0b = vfmaq_laneq_f32(acc0b, bb3, av0, 3);
                    // Row 1
                    acc1a = vfmaq_laneq_f32(acc1a, ba0, av1, 0);
                    acc1a = vfmaq_laneq_f32(acc1a, ba1, av1, 1);
                    acc1a = vfmaq_laneq_f32(acc1a, ba2, av1, 2);
                    acc1a = vfmaq_laneq_f32(acc1a, ba3, av1, 3);
                    acc1b = vfmaq_laneq_f32(acc1b, bb0, av1, 0);
                    acc1b = vfmaq_laneq_f32(acc1b, bb1, av1, 1);
                    acc1b = vfmaq_laneq_f32(acc1b, bb2, av1, 2);
                    acc1b = vfmaq_laneq_f32(acc1b, bb3, av1, 3);
                    // Row 2
                    acc2a = vfmaq_laneq_f32(acc2a, ba0, av2, 0);
                    acc2a = vfmaq_laneq_f32(acc2a, ba1, av2, 1);
                    acc2a = vfmaq_laneq_f32(acc2a, ba2, av2, 2);
                    acc2a = vfmaq_laneq_f32(acc2a, ba3, av2, 3);
                    acc2b = vfmaq_laneq_f32(acc2b, bb0, av2, 0);
                    acc2b = vfmaq_laneq_f32(acc2b, bb1, av2, 1);
                    acc2b = vfmaq_laneq_f32(acc2b, bb2, av2, 2);
                    acc2b = vfmaq_laneq_f32(acc2b, bb3, av2, 3);
                    // Row 3
                    acc3a = vfmaq_laneq_f32(acc3a, ba0, av3, 0);
                    acc3a = vfmaq_laneq_f32(acc3a, ba1, av3, 1);
                    acc3a = vfmaq_laneq_f32(acc3a, ba2, av3, 2);
                    acc3a = vfmaq_laneq_f32(acc3a, ba3, av3, 3);
                    acc3b = vfmaq_laneq_f32(acc3b, bb0, av3, 0);
                    acc3b = vfmaq_laneq_f32(acc3b, bb1, av3, 1);
                    acc3b = vfmaq_laneq_f32(acc3b, bb2, av3, 2);
                    acc3b = vfmaq_laneq_f32(acc3b, bb3, av3, 3);
                    // Row 4
                    acc4a = vfmaq_laneq_f32(acc4a, ba0, av4, 0);
                    acc4a = vfmaq_laneq_f32(acc4a, ba1, av4, 1);
                    acc4a = vfmaq_laneq_f32(acc4a, ba2, av4, 2);
                    acc4a = vfmaq_laneq_f32(acc4a, ba3, av4, 3);
                    acc4b = vfmaq_laneq_f32(acc4b, bb0, av4, 0);
                    acc4b = vfmaq_laneq_f32(acc4b, bb1, av4, 1);
                    acc4b = vfmaq_laneq_f32(acc4b, bb2, av4, 2);
                    acc4b = vfmaq_laneq_f32(acc4b, bb3, av4, 3);
                    // Row 5
                    acc5a = vfmaq_laneq_f32(acc5a, ba0, av5, 0);
                    acc5a = vfmaq_laneq_f32(acc5a, ba1, av5, 1);
                    acc5a = vfmaq_laneq_f32(acc5a, ba2, av5, 2);
                    acc5a = vfmaq_laneq_f32(acc5a, ba3, av5, 3);
                    acc5b = vfmaq_laneq_f32(acc5b, bb0, av5, 0);
                    acc5b = vfmaq_laneq_f32(acc5b, bb1, av5, 1);
                    acc5b = vfmaq_laneq_f32(acc5b, bb2, av5, 2);
                    acc5b = vfmaq_laneq_f32(acc5b, bb3, av5, 3);
                    // Row 6
                    acc6a = vfmaq_laneq_f32(acc6a, ba0, av6, 0);
                    acc6a = vfmaq_laneq_f32(acc6a, ba1, av6, 1);
                    acc6a = vfmaq_laneq_f32(acc6a, ba2, av6, 2);
                    acc6a = vfmaq_laneq_f32(acc6a, ba3, av6, 3);
                    acc6b = vfmaq_laneq_f32(acc6b, bb0, av6, 0);
                    acc6b = vfmaq_laneq_f32(acc6b, bb1, av6, 1);
                    acc6b = vfmaq_laneq_f32(acc6b, bb2, av6, 2);
                    acc6b = vfmaq_laneq_f32(acc6b, bb3, av6, 3);
                    // Row 7
                    acc7a = vfmaq_laneq_f32(acc7a, ba0, av7, 0);
                    acc7a = vfmaq_laneq_f32(acc7a, ba1, av7, 1);
                    acc7a = vfmaq_laneq_f32(acc7a, ba2, av7, 2);
                    acc7a = vfmaq_laneq_f32(acc7a, ba3, av7, 3);
                    acc7b = vfmaq_laneq_f32(acc7b, bb0, av7, 0);
                    acc7b = vfmaq_laneq_f32(acc7b, bb1, av7, 1);
                    acc7b = vfmaq_laneq_f32(acc7b, bb2, av7, 2);
                    acc7b = vfmaq_laneq_f32(acc7b, bb3, av7, 3);
                }
                for (; k < K; ++k) {
                    float32x4_t bav = vld1q_f32(bp0 + k * 4);
                    float32x4_t bbv = vld1q_f32(bp1 + k * 4);
                    acc0a = vfmaq_n_f32(acc0a, bav, a0[k]); acc0b = vfmaq_n_f32(acc0b, bbv, a0[k]);
                    acc1a = vfmaq_n_f32(acc1a, bav, a1[k]); acc1b = vfmaq_n_f32(acc1b, bbv, a1[k]);
                    acc2a = vfmaq_n_f32(acc2a, bav, a2[k]); acc2b = vfmaq_n_f32(acc2b, bbv, a2[k]);
                    acc3a = vfmaq_n_f32(acc3a, bav, a3[k]); acc3b = vfmaq_n_f32(acc3b, bbv, a3[k]);
                    acc4a = vfmaq_n_f32(acc4a, bav, a4[k]); acc4b = vfmaq_n_f32(acc4b, bbv, a4[k]);
                    acc5a = vfmaq_n_f32(acc5a, bav, a5[k]); acc5b = vfmaq_n_f32(acc5b, bbv, a5[k]);
                    acc6a = vfmaq_n_f32(acc6a, bav, a6[k]); acc6b = vfmaq_n_f32(acc6b, bbv, a6[k]);
                    acc7a = vfmaq_n_f32(acc7a, bav, a7[k]); acc7b = vfmaq_n_f32(acc7b, bbv, a7[k]);
                }

                float32x4_t bva = bias ? vld1q_f32(bias + n0a) : vdupq_n_f32(0.f);
                float32x4_t bvb = bias ? vld1q_f32(bias + n0b) : vdupq_n_f32(0.f);
                auto sv2 = [&](float32x4_t acca, float32x4_t accb, int row)
                    __attribute__((always_inline)) {
                    acca = vaddq_f32(acca, bva);
                    accb = vaddq_f32(accb, bvb);
                    if (relu) { acca = vmaxq_f32(acca, zero_v); accb = vmaxq_f32(accb, zero_v); }
                    vst1q_f32(C + (size_t)(m + row) * N + n0a, acca);
                    vst1q_f32(C + (size_t)(m + row) * N + n0b, accb);
                };
                sv2(acc0a, acc0b, 0); sv2(acc1a, acc1b, 1);
                sv2(acc2a, acc2b, 2); sv2(acc3a, acc3b, 3);
                sv2(acc4a, acc4b, 4); sv2(acc5a, acc5b, 5);
                sv2(acc6a, acc6b, 6); sv2(acc7a, acc7b, 7);
            }   // end dual co_blk loop
        }

        // ── NEON: 8 rows × 4 cols (single co_blk, handles odd remainder) ─
        for (; co_blk < co_e; ++co_blk) {
            const float* bptr   = B_packed + (size_t)co_blk * K * 4;
            const int    n0     = co_blk * 4;
            const int    n_valid = std::min(4, N - n0);

            float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
            float32x4_t acc2 = vdupq_n_f32(0.f), acc3 = vdupq_n_f32(0.f);
            float32x4_t acc4 = vdupq_n_f32(0.f), acc5 = vdupq_n_f32(0.f);
            float32x4_t acc6 = vdupq_n_f32(0.f), acc7 = vdupq_n_f32(0.f);

            int k = 0;
            for (; k + 3 < K; k += 4) {
                const float* bp = bptr + k * 4;
                float32x4_t bv0 = vld1q_f32(bp +  0);
                float32x4_t bv1 = vld1q_f32(bp +  4);
                float32x4_t bv2 = vld1q_f32(bp +  8);
                float32x4_t bv3 = vld1q_f32(bp + 12);
                float32x4_t av0 = vld1q_f32(a0 + k);
                float32x4_t av1 = vld1q_f32(a1 + k);
                float32x4_t av2 = vld1q_f32(a2 + k);
                float32x4_t av3 = vld1q_f32(a3 + k);
                float32x4_t av4 = vld1q_f32(a4 + k);
                float32x4_t av5 = vld1q_f32(a5 + k);
                float32x4_t av6 = vld1q_f32(a6 + k);
                float32x4_t av7 = vld1q_f32(a7 + k);
                acc0 = vfmaq_laneq_f32(acc0, bv0, av0, 0);
                acc0 = vfmaq_laneq_f32(acc0, bv1, av0, 1);
                acc0 = vfmaq_laneq_f32(acc0, bv2, av0, 2);
                acc0 = vfmaq_laneq_f32(acc0, bv3, av0, 3);
                acc1 = vfmaq_laneq_f32(acc1, bv0, av1, 0);
                acc1 = vfmaq_laneq_f32(acc1, bv1, av1, 1);
                acc1 = vfmaq_laneq_f32(acc1, bv2, av1, 2);
                acc1 = vfmaq_laneq_f32(acc1, bv3, av1, 3);
                acc2 = vfmaq_laneq_f32(acc2, bv0, av2, 0);
                acc2 = vfmaq_laneq_f32(acc2, bv1, av2, 1);
                acc2 = vfmaq_laneq_f32(acc2, bv2, av2, 2);
                acc2 = vfmaq_laneq_f32(acc2, bv3, av2, 3);
                acc3 = vfmaq_laneq_f32(acc3, bv0, av3, 0);
                acc3 = vfmaq_laneq_f32(acc3, bv1, av3, 1);
                acc3 = vfmaq_laneq_f32(acc3, bv2, av3, 2);
                acc3 = vfmaq_laneq_f32(acc3, bv3, av3, 3);
                acc4 = vfmaq_laneq_f32(acc4, bv0, av4, 0);
                acc4 = vfmaq_laneq_f32(acc4, bv1, av4, 1);
                acc4 = vfmaq_laneq_f32(acc4, bv2, av4, 2);
                acc4 = vfmaq_laneq_f32(acc4, bv3, av4, 3);
                acc5 = vfmaq_laneq_f32(acc5, bv0, av5, 0);
                acc5 = vfmaq_laneq_f32(acc5, bv1, av5, 1);
                acc5 = vfmaq_laneq_f32(acc5, bv2, av5, 2);
                acc5 = vfmaq_laneq_f32(acc5, bv3, av5, 3);
                acc6 = vfmaq_laneq_f32(acc6, bv0, av6, 0);
                acc6 = vfmaq_laneq_f32(acc6, bv1, av6, 1);
                acc6 = vfmaq_laneq_f32(acc6, bv2, av6, 2);
                acc6 = vfmaq_laneq_f32(acc6, bv3, av6, 3);
                acc7 = vfmaq_laneq_f32(acc7, bv0, av7, 0);
                acc7 = vfmaq_laneq_f32(acc7, bv1, av7, 1);
                acc7 = vfmaq_laneq_f32(acc7, bv2, av7, 2);
                acc7 = vfmaq_laneq_f32(acc7, bv3, av7, 3);
            }
            for (; k < K; ++k) {
                float32x4_t bv = vld1q_f32(bptr + k * 4);
                acc0 = vfmaq_n_f32(acc0, bv, a0[k]);
                acc1 = vfmaq_n_f32(acc1, bv, a1[k]);
                acc2 = vfmaq_n_f32(acc2, bv, a2[k]);
                acc3 = vfmaq_n_f32(acc3, bv, a3[k]);
                acc4 = vfmaq_n_f32(acc4, bv, a4[k]);
                acc5 = vfmaq_n_f32(acc5, bv, a5[k]);
                acc6 = vfmaq_n_f32(acc6, bv, a6[k]);
                acc7 = vfmaq_n_f32(acc7, bv, a7[k]);
            }

            if (n_valid == 4) {
                float32x4_t bias_v = bias ? vld1q_f32(bias + n0) : vdupq_n_f32(0.f);
                float32x4_t zero_v = vdupq_n_f32(0.f);
                auto sv = [&](float32x4_t acc, int row) __attribute__((always_inline)) {
                    acc = vaddq_f32(acc, bias_v);
                    if (relu) acc = vmaxq_f32(acc, zero_v);
                    vst1q_f32(C + (size_t)(m + row) * N + n0, acc);
                };
                sv(acc0, 0); sv(acc1, 1); sv(acc2, 2); sv(acc3, 3);
                sv(acc4, 4); sv(acc5, 5); sv(acc6, 6); sv(acc7, 7);
            } else {
                alignas(16) float tmp[MR][4];
                vst1q_f32(tmp[0], acc0); vst1q_f32(tmp[1], acc1);
                vst1q_f32(tmp[2], acc2); vst1q_f32(tmp[3], acc3);
                vst1q_f32(tmp[4], acc4); vst1q_f32(tmp[5], acc5);
                vst1q_f32(tmp[6], acc6); vst1q_f32(tmp[7], acc7);
                for (int r = 0; r < MR; ++r) {
                    float* cptr = C + (size_t)(m + r) * N + n0;
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = tmp[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                        cptr[oc] = relu ? std::max(0.f, v) : v;
                    }
                }
            }
        }   // end single co_blk loop

        // NEON path fully handled above.
    }   // end mi loop (NEON)

#else
    // ── Non-NEON: co_blk-outer, mi-inner (loop interchange for B cache reuse) ──

    // Determine dual_end: largest co_blk index (aligned to pairs) we can safely
    // process in the dual loop (both co_blks must be fully populated).
    int dual_end = co_s;
    while (dual_end + 1 < co_e && (dual_end + 2) * TILE <= N) dual_end += 2;

#if defined(__AVX512F__)
    // ── AVX-512: M-cache-blocked, co_blk-inner ─────────────────────────────
    // MC=32 m-tiles (256 rows) keeps A panel (~512KB) in L2 per core while
    // sweeping all co_blks; avoids re-fetching A from DRAM per co_blk.
    constexpr int MC = 32;
    for (int mi_blk = mi_s; mi_blk < mi_e; mi_blk += MC) {
    const int mi_blk_end = std::min(mi_blk + MC, mi_e);
    for (int co_blk = co_s; co_blk < dual_end; co_blk += 2) {
        const float* bpa = B_packed + (size_t)co_blk       * K * 16;
        const float* bpb = B_packed + (size_t)(co_blk + 1) * K * 16;
        const int n0a = co_blk * 16, n0b = (co_blk + 1) * 16;
        const __m512 bias_va = bias ? _mm512_loadu_ps(bias + n0a) : _mm512_setzero_ps();
        const __m512 bias_vb = bias ? _mm512_loadu_ps(bias + n0b) : _mm512_setzero_ps();
        const __m512 zero_v  = _mm512_setzero_ps();

        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
            const int m = mi * MR;
            const float* a0 = A + (size_t)(m+0) * K;
            const float* a1 = A + (size_t)(m+1) * K;
            const float* a2 = A + (size_t)(m+2) * K;
            const float* a3 = A + (size_t)(m+3) * K;
            const float* a4 = A + (size_t)(m+4) * K;
            const float* a5 = A + (size_t)(m+5) * K;
            const float* a6 = A + (size_t)(m+6) * K;
            const float* a7 = A + (size_t)(m+7) * K;

            __m512 acc0a=_mm512_setzero_ps(), acc0b=_mm512_setzero_ps();
            __m512 acc1a=_mm512_setzero_ps(), acc1b=_mm512_setzero_ps();
            __m512 acc2a=_mm512_setzero_ps(), acc2b=_mm512_setzero_ps();
            __m512 acc3a=_mm512_setzero_ps(), acc3b=_mm512_setzero_ps();
            __m512 acc4a=_mm512_setzero_ps(), acc4b=_mm512_setzero_ps();
            __m512 acc5a=_mm512_setzero_ps(), acc5b=_mm512_setzero_ps();
            __m512 acc6a=_mm512_setzero_ps(), acc6b=_mm512_setzero_ps();
            __m512 acc7a=_mm512_setzero_ps(), acc7b=_mm512_setzero_ps();

            int k = 0;
            for (; k + 3 < K; k += 4) {
                __m512 bva0=_mm512_loadu_ps(bpa+k*16+ 0), bva1=_mm512_loadu_ps(bpa+k*16+16);
                __m512 bva2=_mm512_loadu_ps(bpa+k*16+32), bva3=_mm512_loadu_ps(bpa+k*16+48);
                __m512 bvb0=_mm512_loadu_ps(bpb+k*16+ 0), bvb1=_mm512_loadu_ps(bpb+k*16+16);
                __m512 bvb2=_mm512_loadu_ps(bpb+k*16+32), bvb3=_mm512_loadu_ps(bpb+k*16+48);
#define FMA2_512(aa,ab,ar,b0,b1,b2,b3) do{ \
    __m512 _a0=_mm512_set1_ps((ar)[k+0]),_a1=_mm512_set1_ps((ar)[k+1]); \
    __m512 _a2=_mm512_set1_ps((ar)[k+2]),_a3=_mm512_set1_ps((ar)[k+3]); \
    aa=_mm512_fmadd_ps(_a0,b0,aa); ab=_mm512_fmadd_ps(_a0,bvb0,ab); \
    aa=_mm512_fmadd_ps(_a1,b1,aa); ab=_mm512_fmadd_ps(_a1,bvb1,ab); \
    aa=_mm512_fmadd_ps(_a2,b2,aa); ab=_mm512_fmadd_ps(_a2,bvb2,ab); \
    aa=_mm512_fmadd_ps(_a3,b3,aa); ab=_mm512_fmadd_ps(_a3,bvb3,ab); }while(0)
                FMA2_512(acc0a,acc0b,a0,bva0,bva1,bva2,bva3);
                FMA2_512(acc1a,acc1b,a1,bva0,bva1,bva2,bva3);
                FMA2_512(acc2a,acc2b,a2,bva0,bva1,bva2,bva3);
                FMA2_512(acc3a,acc3b,a3,bva0,bva1,bva2,bva3);
                FMA2_512(acc4a,acc4b,a4,bva0,bva1,bva2,bva3);
                FMA2_512(acc5a,acc5b,a5,bva0,bva1,bva2,bva3);
                FMA2_512(acc6a,acc6b,a6,bva0,bva1,bva2,bva3);
                FMA2_512(acc7a,acc7b,a7,bva0,bva1,bva2,bva3);
#undef FMA2_512
            }
            for (; k < K; ++k) {
                __m512 bva=_mm512_loadu_ps(bpa+k*16), bvb=_mm512_loadu_ps(bpb+k*16);
                __m512 _a0=_mm512_set1_ps(a0[k]), _a1=_mm512_set1_ps(a1[k]);
                __m512 _a2=_mm512_set1_ps(a2[k]), _a3=_mm512_set1_ps(a3[k]);
                __m512 _a4=_mm512_set1_ps(a4[k]), _a5=_mm512_set1_ps(a5[k]);
                __m512 _a6=_mm512_set1_ps(a6[k]), _a7=_mm512_set1_ps(a7[k]);
                acc0a=_mm512_fmadd_ps(_a0,bva,acc0a); acc0b=_mm512_fmadd_ps(_a0,bvb,acc0b);
                acc1a=_mm512_fmadd_ps(_a1,bva,acc1a); acc1b=_mm512_fmadd_ps(_a1,bvb,acc1b);
                acc2a=_mm512_fmadd_ps(_a2,bva,acc2a); acc2b=_mm512_fmadd_ps(_a2,bvb,acc2b);
                acc3a=_mm512_fmadd_ps(_a3,bva,acc3a); acc3b=_mm512_fmadd_ps(_a3,bvb,acc3b);
                acc4a=_mm512_fmadd_ps(_a4,bva,acc4a); acc4b=_mm512_fmadd_ps(_a4,bvb,acc4b);
                acc5a=_mm512_fmadd_ps(_a5,bva,acc5a); acc5b=_mm512_fmadd_ps(_a5,bvb,acc5b);
                acc6a=_mm512_fmadd_ps(_a6,bva,acc6a); acc6b=_mm512_fmadd_ps(_a6,bvb,acc6b);
                acc7a=_mm512_fmadd_ps(_a7,bva,acc7a); acc7b=_mm512_fmadd_ps(_a7,bvb,acc7b);
            }
            {
                auto sv2 = [&](__m512 acca, __m512 accb, int row) __attribute__((always_inline)) {
                    acca = _mm512_add_ps(acca, bias_va);
                    accb = _mm512_add_ps(accb, bias_vb);
                    if (relu) { acca = _mm512_max_ps(acca, zero_v); accb = _mm512_max_ps(accb, zero_v); }
                    _mm512_storeu_ps(C + (size_t)(m + row) * N + n0a, acca);
                    _mm512_storeu_ps(C + (size_t)(m + row) * N + n0b, accb);
                };
                sv2(acc0a,acc0b,0); sv2(acc1a,acc1b,1); sv2(acc2a,acc2b,2); sv2(acc3a,acc3b,3);
                sv2(acc4a,acc4b,4); sv2(acc5a,acc5b,5); sv2(acc6a,acc6b,6); sv2(acc7a,acc7b,7);
            }
        }   // end mi loop (dual AVX-512)
    }   // end dual co_blk loop (AVX-512)

    // ── AVX-512 single co_blk (8 rows × 16 cols), co_blk-outer mi-inner ──
    for (int co_blk = dual_end; co_blk < co_e; ++co_blk) {
        const float* bptr    = B_packed + (size_t)co_blk * K * 16;
        const int    n0      = co_blk * 16;
        const int    n_valid = std::min(16, N - n0);
        const __mmask16 mask = (n_valid == 16) ? 0xFFFF : ((__mmask16)1 << n_valid) - 1;
        const __m512 bias_v  = (bias && n_valid == 16) ? _mm512_loadu_ps(bias + n0) : _mm512_setzero_ps();
        const __m512 zero_v  = _mm512_setzero_ps();

        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
            const int m = mi * MR;
            const float* a0 = A + (size_t)(m+0) * K;
            const float* a1 = A + (size_t)(m+1) * K;
            const float* a2 = A + (size_t)(m+2) * K;
            const float* a3 = A + (size_t)(m+3) * K;
            const float* a4 = A + (size_t)(m+4) * K;
            const float* a5 = A + (size_t)(m+5) * K;
            const float* a6 = A + (size_t)(m+6) * K;
            const float* a7 = A + (size_t)(m+7) * K;

            // Dual-accumulator per row to break k-dependency chain
            __m512 acc0a=_mm512_setzero_ps(), acc0b=_mm512_setzero_ps();
            __m512 acc1a=_mm512_setzero_ps(), acc1b=_mm512_setzero_ps();
            __m512 acc2a=_mm512_setzero_ps(), acc2b=_mm512_setzero_ps();
            __m512 acc3a=_mm512_setzero_ps(), acc3b=_mm512_setzero_ps();
            __m512 acc4a=_mm512_setzero_ps(), acc4b=_mm512_setzero_ps();
            __m512 acc5a=_mm512_setzero_ps(), acc5b=_mm512_setzero_ps();
            __m512 acc6a=_mm512_setzero_ps(), acc6b=_mm512_setzero_ps();
            __m512 acc7a=_mm512_setzero_ps(), acc7b=_mm512_setzero_ps();

            int k = 0;
            for (; k + 3 < K; k += 4) {
                const float* bp = bptr + k * 16;
                __m512 bv0 = _mm512_loadu_ps(bp +  0);
                __m512 bv1 = _mm512_loadu_ps(bp + 16);
                __m512 bv2 = _mm512_loadu_ps(bp + 32);
                __m512 bv3 = _mm512_loadu_ps(bp + 48);
                acc0a=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+0]),bv0,acc0a); acc0b=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+1]),bv1,acc0b);
                acc0a=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+2]),bv2,acc0a); acc0b=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+3]),bv3,acc0b);
                acc1a=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+0]),bv0,acc1a); acc1b=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+1]),bv1,acc1b);
                acc1a=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+2]),bv2,acc1a); acc1b=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+3]),bv3,acc1b);
                acc2a=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+0]),bv0,acc2a); acc2b=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+1]),bv1,acc2b);
                acc2a=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+2]),bv2,acc2a); acc2b=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+3]),bv3,acc2b);
                acc3a=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+0]),bv0,acc3a); acc3b=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+1]),bv1,acc3b);
                acc3a=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+2]),bv2,acc3a); acc3b=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+3]),bv3,acc3b);
                acc4a=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+0]),bv0,acc4a); acc4b=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+1]),bv1,acc4b);
                acc4a=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+2]),bv2,acc4a); acc4b=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+3]),bv3,acc4b);
                acc5a=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+0]),bv0,acc5a); acc5b=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+1]),bv1,acc5b);
                acc5a=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+2]),bv2,acc5a); acc5b=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+3]),bv3,acc5b);
                acc6a=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+0]),bv0,acc6a); acc6b=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+1]),bv1,acc6b);
                acc6a=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+2]),bv2,acc6a); acc6b=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+3]),bv3,acc6b);
                acc7a=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+0]),bv0,acc7a); acc7b=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+1]),bv1,acc7b);
                acc7a=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+2]),bv2,acc7a); acc7b=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+3]),bv3,acc7b);
            }
            for (; k < K; ++k) {
                __m512 bv = _mm512_loadu_ps(bptr + k * 16);
                acc0a=_mm512_fmadd_ps(_mm512_set1_ps(a0[k]),bv,acc0a);
                acc1a=_mm512_fmadd_ps(_mm512_set1_ps(a1[k]),bv,acc1a);
                acc2a=_mm512_fmadd_ps(_mm512_set1_ps(a2[k]),bv,acc2a);
                acc3a=_mm512_fmadd_ps(_mm512_set1_ps(a3[k]),bv,acc3a);
                acc4a=_mm512_fmadd_ps(_mm512_set1_ps(a4[k]),bv,acc4a);
                acc5a=_mm512_fmadd_ps(_mm512_set1_ps(a5[k]),bv,acc5a);
                acc6a=_mm512_fmadd_ps(_mm512_set1_ps(a6[k]),bv,acc6a);
                acc7a=_mm512_fmadd_ps(_mm512_set1_ps(a7[k]),bv,acc7a);
            }
            {
                auto sv16 = [&](__m512 acca, __m512 accb, int row) __attribute__((always_inline)) {
                    __m512 acc = _mm512_add_ps(acca, accb);
                    if (n_valid == 16) {
                        acc = _mm512_add_ps(acc, bias_v);
                        if (relu) acc = _mm512_max_ps(acc, zero_v);
                        _mm512_storeu_ps(C + (size_t)(m + row) * N + n0, acc);
                    } else {
                        if (bias) acc = _mm512_add_ps(acc, _mm512_maskz_loadu_ps(mask, bias + n0));
                        if (relu) acc = _mm512_max_ps(acc, zero_v);
                        _mm512_mask_storeu_ps(C + (size_t)(m + row) * N + n0, mask, acc);
                    }
                };
                sv16(acc0a,acc0b,0); sv16(acc1a,acc1b,1); sv16(acc2a,acc2b,2); sv16(acc3a,acc3b,3);
                sv16(acc4a,acc4b,4); sv16(acc5a,acc5b,5); sv16(acc6a,acc6b,6); sv16(acc7a,acc7b,7);
            }
        }   // end mi loop (single AVX-512)
    }   // end single co_blk loop (AVX-512)
    } // end MC block (AVX-512)

#elif defined(__AVX2__)
    // ── AVX2: M-cache-blocked, co_blk-inner ────────────────────────────────
    constexpr int MC = 32;
    const bool h4 = fp32_avx2_h4_enabled();  // kfp32 Q12b: 4-row halves, no register spills (see conv1d_kfused)
    // kfp32 Q14b: full triples of 8-col blocks first (4 x 24 tile, 12 accumulators; see conv1d_kfused Q14), then pairs.
    int tri_end = co_s;
    if (h4 && fp32_avx2_t3_enabled())
        while (tri_end + 2 < co_e && (tri_end + 3) * 8 <= N) tri_end += 3;
    dual_end = tri_end;
    while (dual_end + 1 < co_e && (dual_end + 2) * TILE <= N) dual_end += 2;
    for (int mi_blk = mi_s; mi_blk < mi_e; mi_blk += MC) {
    const int mi_blk_end = std::min(mi_blk + MC, mi_e);
    for (int co_blk = co_s; co_blk < tri_end; co_blk += 3) {
        const float* bpa = B_packed + (size_t)co_blk       * K * 8;
        const float* bpb = B_packed + (size_t)(co_blk + 1) * K * 8;
        const float* bpc = B_packed + (size_t)(co_blk + 2) * K * 8;
        const int n0a = co_blk * 8, n0b = n0a + 8, n0c = n0a + 16;
        const __m256 zero_v  = _mm256_setzero_ps();
        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
        for (int h = 0; h < 2; ++h) {
            const int m = mi * MR + h * 4;
            const float* r0 = A + (size_t)(m+0) * K;
            const float* r1 = A + (size_t)(m+1) * K;
            const float* r2 = A + (size_t)(m+2) * K;
            const float* r3 = A + (size_t)(m+3) * K;
            __m256 c0a=_mm256_setzero_ps(), c0b=_mm256_setzero_ps(), c0c=_mm256_setzero_ps();
            __m256 c1a=_mm256_setzero_ps(), c1b=_mm256_setzero_ps(), c1c=_mm256_setzero_ps();
            __m256 c2a=_mm256_setzero_ps(), c2b=_mm256_setzero_ps(), c2c=_mm256_setzero_ps();
            __m256 c3a=_mm256_setzero_ps(), c3b=_mm256_setzero_ps(), c3c=_mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const __m256 ba = _mm256_loadu_ps(bpa + k * 8), bb = _mm256_loadu_ps(bpb + k * 8);
                const __m256 bc = _mm256_loadu_ps(bpc + k * 8);
                __m256 x;
                x = _mm256_set1_ps(r0[k]); c0a = _mm256_fmadd_ps(x, ba, c0a); c0b = _mm256_fmadd_ps(x, bb, c0b); c0c = _mm256_fmadd_ps(x, bc, c0c);
                x = _mm256_set1_ps(r1[k]); c1a = _mm256_fmadd_ps(x, ba, c1a); c1b = _mm256_fmadd_ps(x, bb, c1b); c1c = _mm256_fmadd_ps(x, bc, c1c);
                x = _mm256_set1_ps(r2[k]); c2a = _mm256_fmadd_ps(x, ba, c2a); c2b = _mm256_fmadd_ps(x, bb, c2b); c2c = _mm256_fmadd_ps(x, bc, c2c);
                x = _mm256_set1_ps(r3[k]); c3a = _mm256_fmadd_ps(x, ba, c3a); c3b = _mm256_fmadd_ps(x, bb, c3b); c3c = _mm256_fmadd_ps(x, bc, c3c);
            }
            auto sv3h = [&](__m256 acca, __m256 accb, __m256 accc, int row) __attribute__((always_inline)) {
                if (bias) {
                    acca = _mm256_add_ps(acca, _mm256_loadu_ps(bias + n0a));
                    accb = _mm256_add_ps(accb, _mm256_loadu_ps(bias + n0b));
                    accc = _mm256_add_ps(accc, _mm256_loadu_ps(bias + n0c));
                } else {
                    acca = _mm256_add_ps(acca, zero_v); accb = _mm256_add_ps(accb, zero_v); accc = _mm256_add_ps(accc, zero_v);
                }
                if (relu) { acca = _mm256_max_ps(acca, zero_v); accb = _mm256_max_ps(accb, zero_v); accc = _mm256_max_ps(accc, zero_v); }
                float* cr = C + (size_t)(m + row) * N;
                _mm256_storeu_ps(cr + n0a, acca); _mm256_storeu_ps(cr + n0b, accb); _mm256_storeu_ps(cr + n0c, accc);
            };
            sv3h(c0a,c0b,c0c,0); sv3h(c1a,c1b,c1c,1); sv3h(c2a,c2b,c2c,2); sv3h(c3a,c3b,c3c,3);
        } // h
        } // mi
    } // co_blk triple
    if (h4) for (int co_blk = tri_end; co_blk < dual_end; co_blk += 2) {
        const float* bpa = B_packed + (size_t)co_blk       * K * 8;
        const float* bpb = B_packed + (size_t)(co_blk + 1) * K * 8;
        const int n0a = co_blk * 8, n0b = (co_blk + 1) * 8;
        const __m256 bias_va = bias ? _mm256_loadu_ps(bias + n0a) : _mm256_setzero_ps();
        const __m256 bias_vb = bias ? _mm256_loadu_ps(bias + n0b) : _mm256_setzero_ps();
        const __m256 zero_v  = _mm256_setzero_ps();
        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
        for (int h = 0; h < 2; ++h) {
            const int m = mi * MR + h * 4;
            const float* r0 = A + (size_t)(m+0) * K;
            const float* r1 = A + (size_t)(m+1) * K;
            const float* r2 = A + (size_t)(m+2) * K;
            const float* r3 = A + (size_t)(m+3) * K;
            __m256 c0a=_mm256_setzero_ps(), c0b=_mm256_setzero_ps(), c1a=_mm256_setzero_ps(), c1b=_mm256_setzero_ps();
            __m256 c2a=_mm256_setzero_ps(), c2b=_mm256_setzero_ps(), c3a=_mm256_setzero_ps(), c3b=_mm256_setzero_ps();
#pragma GCC unroll 2
            for (int k = 0; k < K; ++k) {
                const __m256 ba = _mm256_loadu_ps(bpa + k * 8), bb = _mm256_loadu_ps(bpb + k * 8);
                __m256 x;
                x = _mm256_set1_ps(r0[k]); c0a = _mm256_fmadd_ps(x, ba, c0a); c0b = _mm256_fmadd_ps(x, bb, c0b);
                x = _mm256_set1_ps(r1[k]); c1a = _mm256_fmadd_ps(x, ba, c1a); c1b = _mm256_fmadd_ps(x, bb, c1b);
                x = _mm256_set1_ps(r2[k]); c2a = _mm256_fmadd_ps(x, ba, c2a); c2b = _mm256_fmadd_ps(x, bb, c2b);
                x = _mm256_set1_ps(r3[k]); c3a = _mm256_fmadd_ps(x, ba, c3a); c3b = _mm256_fmadd_ps(x, bb, c3b);
            }
            auto sv2h = [&](__m256 acca, __m256 accb, int row) __attribute__((always_inline)) {
                acca = _mm256_add_ps(acca, bias_va);
                accb = _mm256_add_ps(accb, bias_vb);
                if (relu) { acca = _mm256_max_ps(acca, zero_v); accb = _mm256_max_ps(accb, zero_v); }
                _mm256_storeu_ps(C + (size_t)(m + row) * N + n0a, acca);
                _mm256_storeu_ps(C + (size_t)(m + row) * N + n0b, accb);
            };
            sv2h(c0a,c0b,0); sv2h(c1a,c1b,1); sv2h(c2a,c2b,2); sv2h(c3a,c3b,3);
        } // h
        } // mi
    } // co_blk dual h4
    if (!h4) for (int co_blk = tri_end; co_blk < dual_end; co_blk += 2) {
        const float* bpa = B_packed + (size_t)co_blk       * K * 8;
        const float* bpb = B_packed + (size_t)(co_blk + 1) * K * 8;
        const int n0a = co_blk * 8, n0b = (co_blk + 1) * 8;
        const __m256 bias_va = bias ? _mm256_loadu_ps(bias + n0a) : _mm256_setzero_ps();
        const __m256 bias_vb = bias ? _mm256_loadu_ps(bias + n0b) : _mm256_setzero_ps();
        const __m256 zero_v  = _mm256_setzero_ps();

        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
            const int m = mi * MR;
            const float* a0 = A + (size_t)(m+0) * K;
            const float* a1 = A + (size_t)(m+1) * K;
            const float* a2 = A + (size_t)(m+2) * K;
            const float* a3 = A + (size_t)(m+3) * K;
            const float* a4 = A + (size_t)(m+4) * K;
            const float* a5 = A + (size_t)(m+5) * K;
            const float* a6 = A + (size_t)(m+6) * K;
            const float* a7 = A + (size_t)(m+7) * K;

            __m256 acc0a=_mm256_setzero_ps(), acc0b=_mm256_setzero_ps();
            __m256 acc1a=_mm256_setzero_ps(), acc1b=_mm256_setzero_ps();
            __m256 acc2a=_mm256_setzero_ps(), acc2b=_mm256_setzero_ps();
            __m256 acc3a=_mm256_setzero_ps(), acc3b=_mm256_setzero_ps();
            __m256 acc4a=_mm256_setzero_ps(), acc4b=_mm256_setzero_ps();
            __m256 acc5a=_mm256_setzero_ps(), acc5b=_mm256_setzero_ps();
            __m256 acc6a=_mm256_setzero_ps(), acc6b=_mm256_setzero_ps();
            __m256 acc7a=_mm256_setzero_ps(), acc7b=_mm256_setzero_ps();

            int k = 0;
            for (; k + 3 < K; k += 4) {
                __builtin_prefetch(bpa + (k+8)*8,     0, 0);
                __builtin_prefetch(bpa + (k+8)*8 + 16, 0, 0);
                __builtin_prefetch(bpb + (k+8)*8,     0, 0);
                __builtin_prefetch(bpb + (k+8)*8 + 16, 0, 0);
                __m256 bva0=_mm256_loadu_ps(bpa+k*8+ 0), bva1=_mm256_loadu_ps(bpa+k*8+ 8);
                __m256 bva2=_mm256_loadu_ps(bpa+k*8+16), bva3=_mm256_loadu_ps(bpa+k*8+24);
                __m256 bvb0=_mm256_loadu_ps(bpb+k*8+ 0), bvb1=_mm256_loadu_ps(bpb+k*8+ 8);
                __m256 bvb2=_mm256_loadu_ps(bpb+k*8+16), bvb3=_mm256_loadu_ps(bpb+k*8+24);
#define FMA2_256(aa,ab,ar,b0,b1,b2,b3) do{ \
    __m256 _a0=_mm256_set1_ps((ar)[k+0]),_a1=_mm256_set1_ps((ar)[k+1]); \
    __m256 _a2=_mm256_set1_ps((ar)[k+2]),_a3=_mm256_set1_ps((ar)[k+3]); \
    aa=_mm256_fmadd_ps(_a0,b0,aa); ab=_mm256_fmadd_ps(_a0,bvb0,ab); \
    aa=_mm256_fmadd_ps(_a1,b1,aa); ab=_mm256_fmadd_ps(_a1,bvb1,ab); \
    aa=_mm256_fmadd_ps(_a2,b2,aa); ab=_mm256_fmadd_ps(_a2,bvb2,ab); \
    aa=_mm256_fmadd_ps(_a3,b3,aa); ab=_mm256_fmadd_ps(_a3,bvb3,ab); }while(0)
                FMA2_256(acc0a,acc0b,a0,bva0,bva1,bva2,bva3);
                FMA2_256(acc1a,acc1b,a1,bva0,bva1,bva2,bva3);
                FMA2_256(acc2a,acc2b,a2,bva0,bva1,bva2,bva3);
                FMA2_256(acc3a,acc3b,a3,bva0,bva1,bva2,bva3);
                FMA2_256(acc4a,acc4b,a4,bva0,bva1,bva2,bva3);
                FMA2_256(acc5a,acc5b,a5,bva0,bva1,bva2,bva3);
                FMA2_256(acc6a,acc6b,a6,bva0,bva1,bva2,bva3);
                FMA2_256(acc7a,acc7b,a7,bva0,bva1,bva2,bva3);
#undef FMA2_256
            }
            for (; k < K; ++k) {
                __m256 bva=_mm256_loadu_ps(bpa+k*8), bvb=_mm256_loadu_ps(bpb+k*8);
                __m256 _a0=_mm256_set1_ps(a0[k]), _a1=_mm256_set1_ps(a1[k]);
                __m256 _a2=_mm256_set1_ps(a2[k]), _a3=_mm256_set1_ps(a3[k]);
                __m256 _a4=_mm256_set1_ps(a4[k]), _a5=_mm256_set1_ps(a5[k]);
                __m256 _a6=_mm256_set1_ps(a6[k]), _a7=_mm256_set1_ps(a7[k]);
                acc0a=_mm256_fmadd_ps(_a0,bva,acc0a); acc0b=_mm256_fmadd_ps(_a0,bvb,acc0b);
                acc1a=_mm256_fmadd_ps(_a1,bva,acc1a); acc1b=_mm256_fmadd_ps(_a1,bvb,acc1b);
                acc2a=_mm256_fmadd_ps(_a2,bva,acc2a); acc2b=_mm256_fmadd_ps(_a2,bvb,acc2b);
                acc3a=_mm256_fmadd_ps(_a3,bva,acc3a); acc3b=_mm256_fmadd_ps(_a3,bvb,acc3b);
                acc4a=_mm256_fmadd_ps(_a4,bva,acc4a); acc4b=_mm256_fmadd_ps(_a4,bvb,acc4b);
                acc5a=_mm256_fmadd_ps(_a5,bva,acc5a); acc5b=_mm256_fmadd_ps(_a5,bvb,acc5b);
                acc6a=_mm256_fmadd_ps(_a6,bva,acc6a); acc6b=_mm256_fmadd_ps(_a6,bvb,acc6b);
                acc7a=_mm256_fmadd_ps(_a7,bva,acc7a); acc7b=_mm256_fmadd_ps(_a7,bvb,acc7b);
            }
            {
                auto sv2 = [&](__m256 acca, __m256 accb, int row) __attribute__((always_inline)) {
                    acca = _mm256_add_ps(acca, bias_va);
                    accb = _mm256_add_ps(accb, bias_vb);
                    if (relu) { acca = _mm256_max_ps(acca, zero_v); accb = _mm256_max_ps(accb, zero_v); }
                    _mm256_storeu_ps(C + (size_t)(m + row) * N + n0a, acca);
                    _mm256_storeu_ps(C + (size_t)(m + row) * N + n0b, accb);
                };
                sv2(acc0a,acc0b,0); sv2(acc1a,acc1b,1); sv2(acc2a,acc2b,2); sv2(acc3a,acc3b,3);
                sv2(acc4a,acc4b,4); sv2(acc5a,acc5b,5); sv2(acc6a,acc6b,6); sv2(acc7a,acc7b,7);
            }
        }   // end mi loop (dual AVX2)
    }   // end dual co_blk loop (AVX2)

    // ── AVX2 single co_blk (8 rows × 8 cols), co_blk-outer mi-inner ──────
    for (int co_blk = dual_end; co_blk < co_e; ++co_blk) {
        const float* bptr    = B_packed + (size_t)co_blk * K * 8;
        const int    n0      = co_blk * 8;
        const int    n_valid = std::min(8, N - n0);
        const __m256 zero_v  = _mm256_setzero_ps();

        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
            const int m = mi * MR;
            const float* a0 = A + (size_t)(m+0) * K;
            const float* a1 = A + (size_t)(m+1) * K;
            const float* a2 = A + (size_t)(m+2) * K;
            const float* a3 = A + (size_t)(m+3) * K;
            const float* a4 = A + (size_t)(m+4) * K;
            const float* a5 = A + (size_t)(m+5) * K;
            const float* a6 = A + (size_t)(m+6) * K;
            const float* a7 = A + (size_t)(m+7) * K;

            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
            __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

            int k = 0;
            for (; k + 3 < K; k += 4) {
                __builtin_prefetch(bptr + (k+8)*8,      0, 0);
                __builtin_prefetch(bptr + (k+8)*8 + 16, 0, 0);
                const float* bp = bptr + k * 8;
                __m256 bv0 = _mm256_loadu_ps(bp +  0);
                __m256 bv1 = _mm256_loadu_ps(bp +  8);
                __m256 bv2 = _mm256_loadu_ps(bp + 16);
                __m256 bv3 = _mm256_loadu_ps(bp + 24);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k+0]), bv0, acc0);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k+1]), bv1, acc0);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k+2]), bv2, acc0);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k+3]), bv3, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k+0]), bv0, acc1);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k+1]), bv1, acc1);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k+2]), bv2, acc1);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k+3]), bv3, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k+0]), bv0, acc2);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k+1]), bv1, acc2);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k+2]), bv2, acc2);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k+3]), bv3, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k+0]), bv0, acc3);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k+1]), bv1, acc3);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k+2]), bv2, acc3);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k+3]), bv3, acc3);
                acc4 = _mm256_fmadd_ps(_mm256_set1_ps(a4[k+0]), bv0, acc4);
                acc4 = _mm256_fmadd_ps(_mm256_set1_ps(a4[k+1]), bv1, acc4);
                acc4 = _mm256_fmadd_ps(_mm256_set1_ps(a4[k+2]), bv2, acc4);
                acc4 = _mm256_fmadd_ps(_mm256_set1_ps(a4[k+3]), bv3, acc4);
                acc5 = _mm256_fmadd_ps(_mm256_set1_ps(a5[k+0]), bv0, acc5);
                acc5 = _mm256_fmadd_ps(_mm256_set1_ps(a5[k+1]), bv1, acc5);
                acc5 = _mm256_fmadd_ps(_mm256_set1_ps(a5[k+2]), bv2, acc5);
                acc5 = _mm256_fmadd_ps(_mm256_set1_ps(a5[k+3]), bv3, acc5);
                acc6 = _mm256_fmadd_ps(_mm256_set1_ps(a6[k+0]), bv0, acc6);
                acc6 = _mm256_fmadd_ps(_mm256_set1_ps(a6[k+1]), bv1, acc6);
                acc6 = _mm256_fmadd_ps(_mm256_set1_ps(a6[k+2]), bv2, acc6);
                acc6 = _mm256_fmadd_ps(_mm256_set1_ps(a6[k+3]), bv3, acc6);
                acc7 = _mm256_fmadd_ps(_mm256_set1_ps(a7[k+0]), bv0, acc7);
                acc7 = _mm256_fmadd_ps(_mm256_set1_ps(a7[k+1]), bv1, acc7);
                acc7 = _mm256_fmadd_ps(_mm256_set1_ps(a7[k+2]), bv2, acc7);
                acc7 = _mm256_fmadd_ps(_mm256_set1_ps(a7[k+3]), bv3, acc7);
            }
            for (; k < K; ++k) {
                __m256 bv = _mm256_loadu_ps(bptr + k * 8);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), bv, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), bv, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), bv, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), bv, acc3);
                acc4 = _mm256_fmadd_ps(_mm256_set1_ps(a4[k]), bv, acc4);
                acc5 = _mm256_fmadd_ps(_mm256_set1_ps(a5[k]), bv, acc5);
                acc6 = _mm256_fmadd_ps(_mm256_set1_ps(a6[k]), bv, acc6);
                acc7 = _mm256_fmadd_ps(_mm256_set1_ps(a7[k]), bv, acc7);
            }
            if (n_valid == 8) {
                const __m256 bias_v = bias ? _mm256_loadu_ps(bias + n0) : _mm256_setzero_ps();
                auto sv8 = [&](__m256 acc, int row) __attribute__((always_inline)) {
                    acc = _mm256_add_ps(acc, bias_v);
                    if (relu) acc = _mm256_max_ps(acc, zero_v);
                    _mm256_storeu_ps(C + (size_t)(m + row) * N + n0, acc);
                };
                sv8(acc0, 0); sv8(acc1, 1); sv8(acc2, 2); sv8(acc3, 3);
                sv8(acc4, 4); sv8(acc5, 5); sv8(acc6, 6); sv8(acc7, 7);
            } else {
                alignas(32) float tmp[MR][8];
                _mm256_store_ps(tmp[0], acc0); _mm256_store_ps(tmp[1], acc1);
                _mm256_store_ps(tmp[2], acc2); _mm256_store_ps(tmp[3], acc3);
                _mm256_store_ps(tmp[4], acc4); _mm256_store_ps(tmp[5], acc5);
                _mm256_store_ps(tmp[6], acc6); _mm256_store_ps(tmp[7], acc7);
                for (int r = 0; r < MR; ++r) {
                    float* cptr = C + (size_t)(m + r) * N + n0;
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = tmp[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                        cptr[oc] = relu ? std::max(0.f, v) : v;
                    }
                }
            }
        }   // end mi loop (single AVX2)
    }   // end single co_blk loop (AVX2)
    } // end MC block (AVX2)

#else
#if defined(KT_FP32_SSE)
    if (fp32_sse_enabled()) {
        sse_kfused_tiles(A, K, B_packed, 1, 0, K, N, bias, C, relu, mi_s, mi_e, co_s, co_e);
    } else
#endif
    {
    // ── Scalar fallback: M-cache-blocked, co_blk-inner ────────────────────
    constexpr int MC = 32;
    for (int mi_blk = mi_s; mi_blk < mi_e; mi_blk += MC) {
    const int mi_blk_end = std::min(mi_blk + MC, mi_e);
    for (int co_blk = co_s; co_blk < co_e; ++co_blk) {
        const float* bptr    = B_packed + (size_t)co_blk * K * TILE;
        const int    n0      = co_blk * TILE;
        const int    n_valid = std::min(TILE, N - n0);
        for (int mi = mi_blk; mi < mi_blk_end; ++mi) {
            const int m = mi * MR;
            const float* a0 = A + (size_t)(m+0) * K;
            const float* a1 = A + (size_t)(m+1) * K;
            const float* a2 = A + (size_t)(m+2) * K;
            const float* a3 = A + (size_t)(m+3) * K;
            const float* a4 = A + (size_t)(m+4) * K;
            const float* a5 = A + (size_t)(m+5) * K;
            const float* a6 = A + (size_t)(m+6) * K;
            const float* a7 = A + (size_t)(m+7) * K;
            float acc[MR][TILE] = {};
            for (int k = 0; k < K; ++k) {
                const float* bp = bptr + k * TILE;
                for (int oc = 0; oc < n_valid; ++oc) {
                    acc[0][oc] += a0[k] * bp[oc];
                    acc[1][oc] += a1[k] * bp[oc];
                    acc[2][oc] += a2[k] * bp[oc];
                    acc[3][oc] += a3[k] * bp[oc];
                    acc[4][oc] += a4[k] * bp[oc];
                    acc[5][oc] += a5[k] * bp[oc];
                    acc[6][oc] += a6[k] * bp[oc];
                    acc[7][oc] += a7[k] * bp[oc];
                }
            }
            for (int r = 0; r < MR; ++r) {
                float* cptr = C + (size_t)(m + r) * N + n0;
                for (int oc = 0; oc < n_valid; ++oc) {
                    float v = acc[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                    cptr[oc] = relu ? std::max(0.f, v) : v;
                }
            }
        }
    }
    } // end MC block (scalar)
    }
#endif  // AVX512/AVX2/scalar

#endif  // __ARM_NEON

    // ── Tail rows (M % MR residual, at most MR-1 rows) ────────────────────
    // M-partition: one share (thread 0's) handles the tail over all co_blks.
    // N-partition: every share handles the tail with its co_blk range.
    if (tail) {
        const int co_s2 = co_s;
        const int co_e2 = co_e;
        for (int m = m_tiles * MR; m < M; ++m) {
            const float* a_row = A + (size_t)m * K;
            int co_q = co_s2;
#if !defined(__ARM_NEON) && (defined(__AVX512F__) || defined(__AVX2__))
            // kfp32 Q15: the one-row path (M = 1 in the LSTM recurrent mat-vec, which runs once per time step on the
            // critical path) had one dependent FMA chain per column block: K FMAs x 4-5 cycles latency, so the FMA
            // pipes sat idle most of the time. Run 4 full column blocks at once (4 independent chains). Each block
            // still sums k ascending with the same fmadd, bias add, relu: bit-identical. KITTEN_FP32_TAIL4=0 turns it off.
            if (fp32_tail4_enabled()) for (; co_q + 4 <= co_e2 && (co_q + 4) * TILE <= N; co_q += 4) {
#if defined(__AVX512F__)
                using V = __m512;
#define T4_LD(p) _mm512_loadu_ps(p)
#define T4_FMA(a, b, c) _mm512_fmadd_ps(_mm512_set1_ps(a), b, c)
#define T4_ZERO _mm512_setzero_ps()
#define T4_ADD _mm512_add_ps
#define T4_MAX _mm512_max_ps
#define T4_ST _mm512_storeu_ps
#else
                using V = __m256;
#define T4_LD(p) _mm256_loadu_ps(p)
#define T4_FMA(a, b, c) _mm256_fmadd_ps(_mm256_set1_ps(a), b, c)
#define T4_ZERO _mm256_setzero_ps()
#define T4_ADD _mm256_add_ps
#define T4_MAX _mm256_max_ps
#define T4_ST _mm256_storeu_ps
#endif
                const float* b0 = B_packed + (size_t)(co_q + 0) * K * TILE;
                const float* b1 = B_packed + (size_t)(co_q + 1) * K * TILE;
                const float* b2 = B_packed + (size_t)(co_q + 2) * K * TILE;
                const float* b3 = B_packed + (size_t)(co_q + 3) * K * TILE;
                V a0 = T4_ZERO, a1 = T4_ZERO, a2 = T4_ZERO, a3 = T4_ZERO;
                for (int k = 0; k < K; ++k) {
                    const float x = a_row[k];
                    a0 = T4_FMA(x, T4_LD(b0 + (size_t)k * TILE), a0);
                    a1 = T4_FMA(x, T4_LD(b1 + (size_t)k * TILE), a1);
                    a2 = T4_FMA(x, T4_LD(b2 + (size_t)k * TILE), a2);
                    a3 = T4_FMA(x, T4_LD(b3 + (size_t)k * TILE), a3);
                }
                const int n0 = co_q * TILE;
                if (bias) {
                    a0 = T4_ADD(a0, T4_LD(bias + n0));            a1 = T4_ADD(a1, T4_LD(bias + n0 + TILE));
                    a2 = T4_ADD(a2, T4_LD(bias + n0 + 2 * TILE)); a3 = T4_ADD(a3, T4_LD(bias + n0 + 3 * TILE));
                }
                if (relu) { a0 = T4_MAX(a0, T4_ZERO); a1 = T4_MAX(a1, T4_ZERO); a2 = T4_MAX(a2, T4_ZERO); a3 = T4_MAX(a3, T4_ZERO); }
                float* cp = C + (size_t)m * N + n0;
                T4_ST(cp, a0); T4_ST(cp + TILE, a1); T4_ST(cp + 2 * TILE, a2); T4_ST(cp + 3 * TILE, a3);
#undef T4_LD
#undef T4_FMA
#undef T4_ZERO
#undef T4_ADD
#undef T4_MAX
#undef T4_ST
            }
#endif
#if defined(__ARM_NEON)
            // mode-kitten Q26 (NEON twin of kfp32 Q15): the M = 1 row (LSTM recurrent mat-vec, once per time step on the
            // critical path) ran one dependent FMA chain per 4-column block: K FMAs back to back, each waiting ~4 cycles
            // for the previous one. Run NB blocks at once (NB independent chains; KITTEN_FP32_TAIL_NB = 8 or 16, default
            // 8). Each block still sums k ascending with the same vfmaq_n_f32, then bias, relu: bit-identical.
            // KITTEN_FP32_TAIL4=0 turns it off.
            if (fp32_tail4_enabled()) {
                static const int NB = [] { const char* e = std::getenv("KITTEN_FP32_TAIL_NB"); int v = (e && e[0]) ? std::atoi(e) : 8; return v == 16 ? 16 : 8; }();
                auto run_blocks = [&](auto nb_tag) {
                    constexpr int NBc = decltype(nb_tag)::value;
                    for (; co_q + NBc <= co_e2 && (co_q + NBc) * TILE <= N; co_q += NBc) {
                        const float* bp = B_packed + (size_t)co_q * K * TILE;
                        const size_t bs = (size_t)K * TILE;
                        float32x4_t acc[NBc];
                        for (int j = 0; j < NBc; ++j) acc[j] = vdupq_n_f32(0.f);
                        for (int k = 0; k < K; ++k) {
                            const float x = a_row[k];
                            const float* bk = bp + (size_t)k * TILE;
                            for (int j = 0; j < NBc; ++j) acc[j] = vfmaq_n_f32(acc[j], vld1q_f32(bk + j * bs), x);
                        }
                        const int n0 = co_q * TILE;
                        float* cp = C + (size_t)m * N + n0;
                        for (int j = 0; j < NBc; ++j) {
                            float32x4_t v = acc[j];
                            if (bias) v = vaddq_f32(v, vld1q_f32(bias + n0 + j * TILE));
                            if (relu) v = vmaxq_f32(v, vdupq_n_f32(0.f));
                            vst1q_f32(cp + j * TILE, v);
                        }
                    }
                };
                if (NB == 16) run_blocks(std::integral_constant<int, 16>{});
                run_blocks(std::integral_constant<int, 8>{});
            }
#endif
            for (int co_blk = co_q; co_blk < co_e2; ++co_blk) {
                const float* bptr   = B_packed + (size_t)co_blk * K * TILE;
                const int    n0     = co_blk * TILE;
                const int    n_valid = std::min(TILE, N - n0);
#ifdef __ARM_NEON
                float32x4_t acc = vdupq_n_f32(0.f);
                int k = 0;
                for (; k + 3 < K; k += 4) {
                    const float* bp = bptr + k * 4;
                    acc = vfmaq_n_f32(acc, vld1q_f32(bp +  0), a_row[k+0]);
                    acc = vfmaq_n_f32(acc, vld1q_f32(bp +  4), a_row[k+1]);
                    acc = vfmaq_n_f32(acc, vld1q_f32(bp +  8), a_row[k+2]);
                    acc = vfmaq_n_f32(acc, vld1q_f32(bp + 12), a_row[k+3]);
                }
                for (; k < K; ++k)
                    acc = vfmaq_n_f32(acc, vld1q_f32(bptr + k * 4), a_row[k]);
                if (n_valid == TILE) {
                    if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + n0));
                    if (relu) acc = vmaxq_f32(acc, vdupq_n_f32(0.f));
                    vst1q_f32(C + (size_t)m * N + n0, acc);
                } else {
                    alignas(16) float tmp[4];
                    vst1q_f32(tmp, acc);
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = tmp[oc] + (bias ? bias[n0 + oc] : 0.f);
                        C[(size_t)m * N + n0 + oc] = relu ? std::max(0.f, v) : v;
                    }
                }
#elif defined(__AVX512F__)
                {
                    __m512 acc = _mm512_setzero_ps();
                    int k = 0;
                    for (; k + 3 < K; k += 4) {
                        const float* bp = bptr + k * 16;
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(a_row[k+0]), _mm512_loadu_ps(bp +  0), acc);
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(a_row[k+1]), _mm512_loadu_ps(bp + 16), acc);
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(a_row[k+2]), _mm512_loadu_ps(bp + 32), acc);
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(a_row[k+3]), _mm512_loadu_ps(bp + 48), acc);
                    }
                    for (; k < K; ++k)
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(a_row[k]), _mm512_loadu_ps(bptr + k*16), acc);
                    __mmask16 mask = (n_valid == TILE) ? 0xFFFF : ((__mmask16)1 << n_valid) - 1;
                    if (bias) acc = _mm512_add_ps(acc, _mm512_maskz_loadu_ps(mask, bias + n0));
                    if (relu) acc = _mm512_max_ps(acc, _mm512_setzero_ps());
                    _mm512_mask_storeu_ps(C + (size_t)m * N + n0, mask, acc);
                }
#elif defined(__AVX2__)
                {
                    __m256 acc = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 3 < K; k += 4) {
                        const float* bp = bptr + k * 8;
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k+0]), _mm256_loadu_ps(bp +  0), acc);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k+1]), _mm256_loadu_ps(bp +  8), acc);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k+2]), _mm256_loadu_ps(bp + 16), acc);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k+3]), _mm256_loadu_ps(bp + 24), acc);
                    }
                    for (; k < K; ++k)
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k]), _mm256_loadu_ps(bptr + k*8), acc);
                    if (n_valid == TILE) {
                        if (bias) acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias + n0));
                        if (relu) acc = _mm256_max_ps(acc, _mm256_setzero_ps());
                        _mm256_storeu_ps(C + (size_t)m * N + n0, acc);
                    } else {
                        alignas(32) float tmp[8];
                        _mm256_store_ps(tmp, acc);
                        for (int oc = 0; oc < n_valid; ++oc) {
                            float v = tmp[oc] + (bias ? bias[n0 + oc] : 0.f);
                            C[(size_t)m * N + n0 + oc] = relu ? std::max(0.f, v) : v;
                        }
                    }
                }
#else
                float acc[TILE] = {};
                for (int k = 0; k < K; ++k)
                    for (int oc = 0; oc < n_valid; ++oc)
                        acc[oc] += a_row[k] * bptr[k * TILE + oc];
                for (int oc = 0; oc < n_valid; ++oc) {
                    float v = acc[oc] + (bias ? bias[n0 + oc] : 0.f);
                    C[(size_t)m * N + n0 + oc] = relu ? std::max(0.f, v) : v;
                }
#endif
            }
        }
    }
    });
}


// ──────────────────────────────────────────────────────────────
// gemm_fp32
//   input:    [C_in]
//   weight:   [C_out, C_in]
//   bias:     [C_out]
//   output:   [C_out]
//   w_packed: optional pre-packed weights [Co_t, K, TILE] where K = C_in
// ──────────────────────────────────────────────────────────────
void gemm_fp32_vec(
    const float* input,
    const float* weight,
    const float* bias,
    float*       output,
    int C_in, int C_out,
    const float* w_packed,
    StreamHandle /* stream */)
{
    if (w_packed) {
        sgemm_f32(input, w_packed, bias, output,
                  /*relu=*/false, /*M=*/1, /*K=*/C_in, /*N=*/C_out,
                  /*in_parallel=*/false, nullptr);
    } else {
        float* p = pack_weights_f32(weight, C_out, C_in);
        sgemm_f32(input, p, bias, output,
                  /*relu=*/false, /*M=*/1, /*K=*/C_in, /*N=*/C_out,
                  /*in_parallel=*/false, nullptr);
        free_packed_f32(p);
    }
}


// ──────────────────────────────────────────────────────────────
// conv1d_kfused_sgemm_f32
//   Fused K-split conv1d SGEMM: accumulates all kernel_size positions
//   in a single pass, keeping partial sums in SIMD registers.
//   Result: C is written ONCE per output element (not kernel_size times).
//   A_base:   padded input [T_padded, C_in]
//   B_merged: [Co_t, kernel_size, C_in, TILE]  (pack_merged_weights_f32)
//   C:        output [M, C_out]
// ──────────────────────────────────────────────────────────────
#if defined(__APPLE__) && defined(__ARM_NEON) && defined(KITTEN_HAVE_ACCELERATE)
// mode-kitten Q24b: direct conv1d (all dilations) through cblas_sgemm. B_merged [Co_t, ks, C_in, 4] -> row-major
// [ks*C_in, C_out] (Q24c: one tap at a time), then ks GEMMs (tap kp reads input rows t + kp*dil; beta = 1 after the first). Epilogue = the NEON kernel's
// order: + bias, relu, then + residual.
static void conv1d_kfused_accel(const float* A_base, const float* B_merged, const float* bias, float* C, bool relu,
                                int M, int C_in, int C_out, int ks, int dil, const float* residual)
{
    // Q24c: unpack one tap at a time ([C_in, C_out] scratch instead of [ks*C_in, C_out]: ks-fold smaller buffer).
    const size_t Kt = (size_t)ks * C_in;
    thread_local std::vector<float> b;
    if (b.size() < (size_t)C_in * C_out) b.resize((size_t)C_in * C_out);
    sgemm_f32_accel_threads();
    // (cblas rejects lda < K, so the dilation-1 window cannot be passed as one K = ks*C_in GEMM: ks GEMMs for all.)
    for (int kp = 0; kp < ks; ++kp) {
        accel_unpack_panels(B_merged + (size_t)kp * C_in * 4, Kt * 4, C_in, C_out, b.data());
        const int mb = kitten_accel_mblock() > 0 ? kitten_accel_mblock() : M;
        for (int m0 = 0; m0 < M; m0 += mb)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, std::min(mb, M - m0), C_out, C_in, 1.0f,
                        A_base + ((size_t)m0 + (size_t)kp * dil) * C_in, C_in, b.data(), C_out, kp ? 1.0f : 0.0f,
                        C + (size_t)m0 * C_out, C_out);
    }
    if (bias || relu || residual) {
        for (int m = 0; m < M; ++m) {
            float* c = C + (size_t)m * C_out;
            const float* r = residual ? residual + (size_t)m * C_out : nullptr;
            for (int n = 0; n < C_out; ++n) {
                float v = c[n] + (bias ? bias[n] : 0.f);
                if (relu) v = std::max(v, 0.f);
                c[n] = r ? v + r[n] : v;
            }
        }
    }
}
#endif

#if defined(__ARM_NEON) && !defined(__AVX2__) && !defined(__AVX512F__)
// ── mithi-phone: re-tiled NEON kfused conv micro-kernel (bit-identical to the 8x8 kernel below) ─────────────────
// The 8 rows x 8 cols kernel keeps 16 accumulators + 8 A + 8 B vectors live (all 32 NEON registers, so the
// compiler spills) and each accumulator's 4-FMA lane chain leaves the 4 FMA pipes of big ARM cores under-filled.
// This kernel computes R rows x (4*NB) cols (default 6 x 12: 18 accumulators + 6 A + 3 B = 27 registers).
// Every output element receives exactly the same FMAs in exactly the same order (kp, then k in blocks of 4,
// lanes 0..3, then the k tail with vfmaq_n_f32; then + bias, relu), so the output bytes equal the 8x8 kernel's.
// Selected with KITTEN_NEON_CONV_TILE=RxC (C in {4,8,12,16}, R in 1..8); unset or "8x8" keeps the old kernel.
static int neon_conv_tile_rows() {
    static const int v = [] {
        const char* e = std::getenv("KITTEN_NEON_CONV_TILE");
        if (!e || !e[0]) return 0;
        int r = 0, c = 0;
        if (std::sscanf(e, "%dx%d", &r, &c) != 2 || r < 1 || r > 8 || (c != 4 && c != 8 && c != 12 && c != 16)) return 0;
        if (r == 8 && c == 8) return 0;
        return r * 100 + c / 4;
    }();
    return v;
}

template <int R, int NB>
static inline void neon_kfused_tile(const float* A_base, const float* B_merged, const float* bias, float* C, bool relu,
                                    int m, int co_blk, int C_in, int C_out, int kernel_size, int dilation)
{
    float32x4_t acc[R][NB];
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < NB; ++j) acc[r][j] = vdupq_n_f32(0.f);
    for (int kp = 0; kp < kernel_size; ++kp) {
        const float* bp[NB];
        for (int j = 0; j < NB; ++j) bp[j] = B_merged + ((size_t)(co_blk + j) * kernel_size + kp) * C_in * 4;
        const float* ar[R];
        for (int r = 0; r < R; ++r) ar[r] = A_base + (size_t)(m + r + kp * dilation) * C_in;
        int k = 0;
        for (; k + 3 < C_in; k += 4) {
            float32x4_t av[R];
            for (int r = 0; r < R; ++r) av[r] = vld1q_f32(ar[r] + k);
#define KT_LANE(L)                                                                                     \
            {                                                                                          \
                float32x4_t b[NB];                                                                     \
                for (int j = 0; j < NB; ++j) b[j] = vld1q_f32(bp[j] + k * 4 + 4 * (L));               \
                for (int r = 0; r < R; ++r)                                                            \
                    for (int j = 0; j < NB; ++j) acc[r][j] = vfmaq_laneq_f32(acc[r][j], b[j], av[r], L); \
            }
            KT_LANE(0) KT_LANE(1) KT_LANE(2) KT_LANE(3)
#undef KT_LANE
        }
        for (; k < C_in; ++k) {
            float32x4_t b[NB];
            for (int j = 0; j < NB; ++j) b[j] = vld1q_f32(bp[j] + k * 4);
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < NB; ++j) acc[r][j] = vfmaq_n_f32(acc[r][j], b[j], ar[r][k]);
        }
    }
    const float32x4_t zero_v = vdupq_n_f32(0.f);
    for (int j = 0; j < NB; ++j) {
        const int n0 = (co_blk + j) * 4;
        const int n_valid = std::min(4, C_out - n0);
        if (n_valid == 4) {
            const float32x4_t bv = bias ? vld1q_f32(bias + n0) : vdupq_n_f32(0.f);
            for (int r = 0; r < R; ++r) {
                float32x4_t a = vaddq_f32(acc[r][j], bv);
                if (relu) a = vmaxq_f32(a, zero_v);
                vst1q_f32(C + (size_t)(m + r) * C_out + n0, a);
            }
        } else {
            for (int r = 0; r < R; ++r) {
                alignas(16) float t[4];
                vst1q_f32(t, acc[r][j]);
                float* cp = C + (size_t)(m + r) * C_out + n0;
                for (int oc = 0; oc < n_valid; ++oc) {
                    const float v = t[oc] + (bias ? bias[n0 + oc] : 0.f);
                    cp[oc] = relu ? std::max(0.f, v) : v;
                }
            }
        }
    }
}

template <int NB>
static inline void neon_kfused_rows(int R, const float* A, const float* B, const float* bias, float* C, bool relu,
                                    int m, int co_blk, int C_in, int C_out, int ks, int dil)
{
    switch (R) {
    case 1: neon_kfused_tile<1, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    case 2: neon_kfused_tile<2, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    case 3: neon_kfused_tile<3, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    case 4: neon_kfused_tile<4, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    case 5: neon_kfused_tile<5, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    case 6: neon_kfused_tile<6, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    case 7: neon_kfused_tile<7, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    default: neon_kfused_tile<8, NB>(A, B, bias, C, relu, m, co_blk, C_in, C_out, ks, dil); break;
    }
}

// rows [r0, r1) x co blocks [co_s, co_e) with an R x (4*NBmax) tile; MC blocking of 32 rows as the 8x8 kernel.
static void neon_kfused_retiled(int tile, const float* A, const float* B, const float* bias, float* C, bool relu,
                                int r0, int r1, int co_s, int co_e, int C_in, int C_out, int ks, int dil)
{
    const int R = tile / 100, NBmax = tile % 100;
    for (int mc = r0; mc < r1; mc += 32) {
        const int mce = std::min(mc + 32, r1);
        for (int cb = co_s; cb < co_e; cb += NBmax) {
            const int nb = std::min(NBmax, co_e - cb);
            for (int m = mc; m < mce; m += R) {
                const int rr = std::min(R, mce - m);
                switch (nb) {
                case 1: neon_kfused_rows<1>(rr, A, B, bias, C, relu, m, cb, C_in, C_out, ks, dil); break;
                case 2: neon_kfused_rows<2>(rr, A, B, bias, C, relu, m, cb, C_in, C_out, ks, dil); break;
                case 3: neon_kfused_rows<3>(rr, A, B, bias, C, relu, m, cb, C_in, C_out, ks, dil); break;
                default: neon_kfused_rows<4>(rr, A, B, bias, C, relu, m, cb, C_in, C_out, ks, dil); break;
                }
            }
        }
    }
}
#endif

// ── multimodal kokoro: 6-row x 16-col AVX2 tile for C_out % 16 == 0 (opt-in, kt_conv_6x16 = true) ──────────────
// 12 accumulators + 2 weight vectors + 1 broadcast = 15 ymm. Each A broadcast feeds 2 FMAs and each weight load feeds
// 6, so per k: 2 weight loads (L2 stream) + 6 broadcasts (L1) for 12 FMAs, vs 3 + 4 for the 4 x 24 tile: 1.5x more
// reuse of every weight byte pulled from L2. 128 and 256 columns split into 16-col blocks with no 8-col remainder.
// Per output element: sum over kp then k ascending with the same fmadd, then + bias, relu, + residual: the same
// values as the 4 x 24 tile (checked bit-identical in models/kokoro/cpu/bench/convbench.cpp).
bool kt_conv_6x16 = false;
#if defined(__AVX2__) && !defined(__AVX512F__)
static void kfused_6x16_rows(const float* A, const float* B, const float* bias, float* C, bool relu, int m0, int m1,
                             int C_in, int C_out, int ks, int dil, const float* residual) {
    const int nb = C_out / 16;
    constexpr int MCR = 48;
    const __m256 zero = _mm256_setzero_ps();
    for (int mb = m0; mb < m1; mb += MCR) {
        const int me = std::min(m1, mb + MCR);
        for (int cb = 0; cb < nb; ++cb) {
            const int n0 = cb * 16;
            const __m256 bia = bias ? _mm256_loadu_ps(bias + n0) : zero;
            const __m256 bib = bias ? _mm256_loadu_ps(bias + n0 + 8) : zero;
            for (int m = mb; m < me; m += 6) {
                __m256 c0a = zero, c0b = zero, c1a = zero, c1b = zero, c2a = zero, c2b = zero;
                __m256 c3a = zero, c3b = zero, c4a = zero, c4b = zero, c5a = zero, c5b = zero;
                for (int kp = 0; kp < ks; ++kp) {
                    const float* bpa = B + ((size_t)(2 * cb) * ks + kp) * C_in * 8;
                    const float* bpb = B + ((size_t)(2 * cb + 1) * ks + kp) * C_in * 8;
                    const float* r0 = A + (size_t)(m + kp * dil) * C_in;
                    const float* r1 = r0 + C_in; const float* r2 = r1 + C_in; const float* r3 = r2 + C_in;
                    const float* r4 = r3 + C_in; const float* r5 = r4 + C_in;
                    for (int k = 0; k < C_in; ++k) {
                        const __m256 ba = _mm256_loadu_ps(bpa + k * 8), bb = _mm256_loadu_ps(bpb + k * 8);
                        __m256 x;
                        x = _mm256_broadcast_ss(r0 + k); c0a = _mm256_fmadd_ps(x, ba, c0a); c0b = _mm256_fmadd_ps(x, bb, c0b);
                        x = _mm256_broadcast_ss(r1 + k); c1a = _mm256_fmadd_ps(x, ba, c1a); c1b = _mm256_fmadd_ps(x, bb, c1b);
                        x = _mm256_broadcast_ss(r2 + k); c2a = _mm256_fmadd_ps(x, ba, c2a); c2b = _mm256_fmadd_ps(x, bb, c2b);
                        x = _mm256_broadcast_ss(r3 + k); c3a = _mm256_fmadd_ps(x, ba, c3a); c3b = _mm256_fmadd_ps(x, bb, c3b);
                        x = _mm256_broadcast_ss(r4 + k); c4a = _mm256_fmadd_ps(x, ba, c4a); c4b = _mm256_fmadd_ps(x, bb, c4b);
                        x = _mm256_broadcast_ss(r5 + k); c5a = _mm256_fmadd_ps(x, ba, c5a); c5b = _mm256_fmadd_ps(x, bb, c5b);
                    }
                }
                auto st = [&](__m256 a, __m256 b, int r) __attribute__((always_inline)) {
                    a = _mm256_add_ps(a, bia); b = _mm256_add_ps(b, bib);
                    if (relu) { a = _mm256_max_ps(a, zero); b = _mm256_max_ps(b, zero); }
                    float* cr = C + (size_t)(m + r) * C_out + n0;
                    if (residual) {
                        const float* rr = residual + (size_t)(m + r) * C_out + n0;
                        a = _mm256_add_ps(a, _mm256_loadu_ps(rr)); b = _mm256_add_ps(b, _mm256_loadu_ps(rr + 8));
                    }
                    _mm256_storeu_ps(cr, a); _mm256_storeu_ps(cr + 8, b);
                };
                st(c0a, c0b, 0); st(c1a, c1b, 1); st(c2a, c2b, 2); st(c3a, c3b, 3); st(c4a, c4b, 4); st(c5a, c5b, 5);
            }
        }
    }
}
#endif

// ── kokoro-phone: NEON tile candidates for the K-fused direct conv (opt-in, kt_neon_tile) ─────────────────────────
// 0 = the tts08 8 x 8 tile below (16 accumulators). 1 = 10 rows x 8 cols (20 accumulators + 8 weight vectors + 1 input
// vector = 29 q registers): 20 independent FMA chains instead of 16 (slack for 4 FMA pipes x 4-cycle latency) and each
// weight vector feeds 10 FMAs instead of 8. 2 = 6 rows x 16 cols (24 accumulators, weights loaded 2 vectors at a time).
// Every output element still sums kp then k ascending with one fused multiply-add per term, then + bias, relu,
// + residual: the same values as the 8 x 8 tile (checked bit-identical by models/kokoro/phone/convbench_neon.cpp).
int kt_neon_tile = 0;
#if defined(__ARM_NEON) && !defined(__AVX2__)
#define KPH_ROW10(i) { const float32x4_t av = vld1q_f32(r##i + k); \
    c##i##a = vfmaq_laneq_f32(c##i##a, ba0, av, 0); c##i##b = vfmaq_laneq_f32(c##i##b, bb0, av, 0); \
    c##i##a = vfmaq_laneq_f32(c##i##a, ba1, av, 1); c##i##b = vfmaq_laneq_f32(c##i##b, bb1, av, 1); \
    c##i##a = vfmaq_laneq_f32(c##i##a, ba2, av, 2); c##i##b = vfmaq_laneq_f32(c##i##b, bb2, av, 2); \
    c##i##a = vfmaq_laneq_f32(c##i##a, ba3, av, 3); c##i##b = vfmaq_laneq_f32(c##i##b, bb3, av, 3); }
#define KPH_TAIL10(i) { c##i##a = vfmaq_n_f32(c##i##a, bav, r##i[k]); c##i##b = vfmaq_n_f32(c##i##b, bbv, r##i[k]); }
static void kfused_n10x8_rows(const float* A, const float* B, const float* bias, float* C, bool relu, int m0, int m1,
                              int C_in, int C_out, int ks, int dil, const float* residual) {
    constexpr int R = 10, MCR = 40;
    const int npair = C_out / 8;
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int mb = m0; mb < m1; mb += MCR) {
        const int me = std::min(m1, mb + MCR);
        for (int cp = 0; cp < npair; ++cp) {
            const int n0 = cp * 8;
            const float32x4_t bia = bias ? vld1q_f32(bias + n0) : zero, bib = bias ? vld1q_f32(bias + n0 + 4) : zero;
            for (int m = mb; m < me; m += R) {
                float32x4_t c0a = zero, c0b = zero, c1a = zero, c1b = zero, c2a = zero, c2b = zero, c3a = zero, c3b = zero;
                float32x4_t c4a = zero, c4b = zero, c5a = zero, c5b = zero, c6a = zero, c6b = zero, c7a = zero, c7b = zero;
                float32x4_t c8a = zero, c8b = zero, c9a = zero, c9b = zero;
                for (int kp = 0; kp < ks; ++kp) {
                    const float* bpa = B + ((size_t)(2 * cp) * ks + kp) * C_in * 4;
                    const float* bpb = B + ((size_t)(2 * cp + 1) * ks + kp) * C_in * 4;
                    const float* r0 = A + (size_t)(m + kp * dil) * C_in;
                    const float *r1 = r0 + C_in, *r2 = r1 + C_in, *r3 = r2 + C_in, *r4 = r3 + C_in, *r5 = r4 + C_in;
                    const float *r6 = r5 + C_in, *r7 = r6 + C_in, *r8 = r7 + C_in, *r9 = r8 + C_in;
                    int k = 0;
                    for (; k + 3 < C_in; k += 4) {
                        const float32x4_t ba0 = vld1q_f32(bpa + k * 4), ba1 = vld1q_f32(bpa + k * 4 + 4);
                        const float32x4_t ba2 = vld1q_f32(bpa + k * 4 + 8), ba3 = vld1q_f32(bpa + k * 4 + 12);
                        const float32x4_t bb0 = vld1q_f32(bpb + k * 4), bb1 = vld1q_f32(bpb + k * 4 + 4);
                        const float32x4_t bb2 = vld1q_f32(bpb + k * 4 + 8), bb3 = vld1q_f32(bpb + k * 4 + 12);
                        KPH_ROW10(0) KPH_ROW10(1) KPH_ROW10(2) KPH_ROW10(3) KPH_ROW10(4)
                        KPH_ROW10(5) KPH_ROW10(6) KPH_ROW10(7) KPH_ROW10(8) KPH_ROW10(9)
                    }
                    for (; k < C_in; ++k) {
                        const float32x4_t bav = vld1q_f32(bpa + k * 4), bbv = vld1q_f32(bpb + k * 4);
                        KPH_TAIL10(0) KPH_TAIL10(1) KPH_TAIL10(2) KPH_TAIL10(3) KPH_TAIL10(4)
                        KPH_TAIL10(5) KPH_TAIL10(6) KPH_TAIL10(7) KPH_TAIL10(8) KPH_TAIL10(9)
                    }
                }
                auto st = [&](float32x4_t a, float32x4_t b, int r) __attribute__((always_inline)) {
                    a = vaddq_f32(a, bia); b = vaddq_f32(b, bib);
                    if (relu) { a = vmaxq_f32(a, zero); b = vmaxq_f32(b, zero); }
                    float* cr = C + (size_t)(m + r) * C_out + n0;
                    if (residual) {
                        const float* rr = residual + (size_t)(m + r) * C_out + n0;
                        a = vaddq_f32(a, vld1q_f32(rr)); b = vaddq_f32(b, vld1q_f32(rr + 4));
                    }
                    vst1q_f32(cr, a); vst1q_f32(cr + 4, b);
                };
                st(c0a, c0b, 0); st(c1a, c1b, 1); st(c2a, c2b, 2); st(c3a, c3b, 3); st(c4a, c4b, 4);
                st(c5a, c5b, 5); st(c6a, c6b, 6); st(c7a, c7b, 7); st(c8a, c8b, 8); st(c9a, c9b, 9);
            }
        }
    }
}
#undef KPH_ROW10
#undef KPH_TAIL10

// 6 x 16: per k lane j, two weight vectors at a time (cols 0-7 then 8-15), 12 FMAs each pair.
#define KPH_L16(j, P, Q) { const float32x4_t bp = vld1q_f32(b##P + k * 4 + 4 * j), bq = vld1q_f32(b##Q + k * 4 + 4 * j); \
    c0##P = vfmaq_laneq_f32(c0##P, bp, a0, j); c0##Q = vfmaq_laneq_f32(c0##Q, bq, a0, j); \
    c1##P = vfmaq_laneq_f32(c1##P, bp, a1, j); c1##Q = vfmaq_laneq_f32(c1##Q, bq, a1, j); \
    c2##P = vfmaq_laneq_f32(c2##P, bp, a2, j); c2##Q = vfmaq_laneq_f32(c2##Q, bq, a2, j); \
    c3##P = vfmaq_laneq_f32(c3##P, bp, a3, j); c3##Q = vfmaq_laneq_f32(c3##Q, bq, a3, j); \
    c4##P = vfmaq_laneq_f32(c4##P, bp, a4, j); c4##Q = vfmaq_laneq_f32(c4##Q, bq, a4, j); \
    c5##P = vfmaq_laneq_f32(c5##P, bp, a5, j); c5##Q = vfmaq_laneq_f32(c5##Q, bq, a5, j); }
#define KPH_T16(i) { const float x = r##i[k]; c##i##0 = vfmaq_n_f32(c##i##0, v0, x); c##i##1 = vfmaq_n_f32(c##i##1, v1, x); \
    c##i##2 = vfmaq_n_f32(c##i##2, v2, x); c##i##3 = vfmaq_n_f32(c##i##3, v3, x); }
static void kfused_n6x16_rows(const float* A, const float* B, const float* bias, float* C, bool relu, int m0, int m1,
                              int C_in, int C_out, int ks, int dil, const float* residual) {
    constexpr int R = 6, MCR = 48;
    const int nq = C_out / 16;
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int mb = m0; mb < m1; mb += MCR) {
        const int me = std::min(m1, mb + MCR);
        for (int q = 0; q < nq; ++q) {
            const int n0 = q * 16;
            float32x4_t bi[4];
            for (int p = 0; p < 4; ++p) bi[p] = bias ? vld1q_f32(bias + n0 + 4 * p) : zero;
            for (int m = mb; m < me; m += R) {
                float32x4_t c00 = zero, c01 = zero, c02 = zero, c03 = zero, c10 = zero, c11 = zero, c12 = zero, c13 = zero;
                float32x4_t c20 = zero, c21 = zero, c22 = zero, c23 = zero, c30 = zero, c31 = zero, c32 = zero, c33 = zero;
                float32x4_t c40 = zero, c41 = zero, c42 = zero, c43 = zero, c50 = zero, c51 = zero, c52 = zero, c53 = zero;
                for (int kp = 0; kp < ks; ++kp) {
                    const float* b0 = B + ((size_t)(4 * q) * ks + kp) * C_in * 4;
                    const float* b1 = B + ((size_t)(4 * q + 1) * ks + kp) * C_in * 4;
                    const float* b2 = B + ((size_t)(4 * q + 2) * ks + kp) * C_in * 4;
                    const float* b3 = B + ((size_t)(4 * q + 3) * ks + kp) * C_in * 4;
                    const float* r0 = A + (size_t)(m + kp * dil) * C_in;
                    const float *r1 = r0 + C_in, *r2 = r1 + C_in, *r3 = r2 + C_in, *r4 = r3 + C_in, *r5 = r4 + C_in;
                    int k = 0;
                    for (; k + 3 < C_in; k += 4) {
                        const float32x4_t a0 = vld1q_f32(r0 + k), a1 = vld1q_f32(r1 + k), a2 = vld1q_f32(r2 + k);
                        const float32x4_t a3 = vld1q_f32(r3 + k), a4 = vld1q_f32(r4 + k), a5 = vld1q_f32(r5 + k);
                        KPH_L16(0, 0, 1) KPH_L16(0, 2, 3) KPH_L16(1, 0, 1) KPH_L16(1, 2, 3)
                        KPH_L16(2, 0, 1) KPH_L16(2, 2, 3) KPH_L16(3, 0, 1) KPH_L16(3, 2, 3)
                    }
                    for (; k < C_in; ++k) {
                        const float32x4_t v0 = vld1q_f32(b0 + k * 4), v1 = vld1q_f32(b1 + k * 4);
                        const float32x4_t v2 = vld1q_f32(b2 + k * 4), v3 = vld1q_f32(b3 + k * 4);
                        KPH_T16(0) KPH_T16(1) KPH_T16(2) KPH_T16(3) KPH_T16(4) KPH_T16(5)
                    }
                }
                auto st = [&](float32x4_t v, int r, int p) __attribute__((always_inline)) {
                    v = vaddq_f32(v, bi[p]);
                    if (relu) v = vmaxq_f32(v, zero);
                    if (residual) v = vaddq_f32(v, vld1q_f32(residual + (size_t)(m + r) * C_out + n0 + 4 * p));
                    vst1q_f32(C + (size_t)(m + r) * C_out + n0 + 4 * p, v);
                };
                st(c00, 0, 0); st(c01, 0, 1); st(c02, 0, 2); st(c03, 0, 3); st(c10, 1, 0); st(c11, 1, 1); st(c12, 1, 2); st(c13, 1, 3);
                st(c20, 2, 0); st(c21, 2, 1); st(c22, 2, 2); st(c23, 2, 3); st(c30, 3, 0); st(c31, 3, 1); st(c32, 3, 2); st(c33, 3, 3);
                st(c40, 4, 0); st(c41, 4, 1); st(c42, 4, 2); st(c43, 4, 3); st(c50, 5, 0); st(c51, 5, 1); st(c52, 5, 2); st(c53, 5, 3);
            }
        }
    }
}
#undef KPH_L16
#undef KPH_T16
#endif

void conv1d_kfused_sgemm_f32(
    const float*         A_base,
    const float*         B_merged,
    const float*         bias,
    float*               C,
    bool                 relu,
    int M, int C_in, int C_out,
    int kernel_size, int dilation,
    bool in_parallel,
    const float* residual)
{
#if defined(__AVX2__) && !defined(__AVX512F__)
    if (kt_conv_6x16 && !in_parallel && C_out % 16 == 0 && M >= 6) {
        const int full = M - M % 6, tiles = full / 6;
#ifdef _OPENMP
        const int nthreads = omp_in_parallel() ? 1 : omp_get_max_threads();
        if (nthreads > 1 && tiles >= 2 * nthreads) {
#pragma omp parallel num_threads(nthreads)
            {
                const int t = omp_get_thread_num(), n = omp_get_num_threads();
                const int a = (int)((long)tiles * t / n), b = (int)((long)tiles * (t + 1) / n);
                kfused_6x16_rows(A_base, B_merged, bias, C, relu, a * 6, b * 6, C_in, C_out, kernel_size, dilation, residual);
            }
        } else
#endif
        kfused_6x16_rows(A_base, B_merged, bias, C, relu, 0, full, C_in, C_out, kernel_size, dilation, residual);
        if (full < M)  // <= 5 tail rows: the generic kernel on the offset sub-problem (rows are independent)
            conv1d_kfused_sgemm_f32(A_base + (size_t)full * C_in, B_merged, bias, C + (size_t)full * C_out, relu, M - full,
                                    C_in, C_out, kernel_size, dilation, /*in_parallel=*/true,
                                    residual ? residual + (size_t)full * C_out : nullptr);
        return;
    }
#endif
#if defined(__APPLE__) && defined(__ARM_NEON) && defined(KITTEN_HAVE_ACCELERATE)
    static const bool prefer_accel_dilated = [] {
        const char* enabled = std::getenv("KITTEN_ACCEL_DILATED_FIRST");
        return enabled && enabled[0] == '1';
    }();
    if (prefer_accel_dilated && dilation > 1 && !in_parallel && !omp_in_parallel()) {
        const size_t minimum = kitten_accel_sgemm_min();
        if (minimum && M >= 16 && (size_t)M * C_in * C_out * kernel_size >= minimum) {
            conv1d_kfused_accel(A_base, B_merged, bias, C, relu, M, C_in, C_out, kernel_size, dilation, residual);
            return;
        }
    }
#endif
#if defined(__ARM_NEON) && !defined(__AVX2__)
    if (kt_neon_tile && !in_parallel) {
        const int R = kt_neon_tile == 1 ? 10 : 6, W = kt_neon_tile == 1 ? 8 : 16;
        if (C_out % W == 0 && M >= R) {
            const int full = M - M % R, tiles = full / R;
            auto rows = [&](int a, int b) {
                if (kt_neon_tile == 1) kfused_n10x8_rows(A_base, B_merged, bias, C, relu, a, b, C_in, C_out, kernel_size, dilation, residual);
                else kfused_n6x16_rows(A_base, B_merged, bias, C, relu, a, b, C_in, C_out, kernel_size, dilation, residual);
            };
#ifdef _OPENMP
            const int nthreads = omp_in_parallel() ? 1 : omp_get_max_threads();
            if (nthreads > 1 && tiles >= 2 * nthreads) {
#pragma omp parallel num_threads(nthreads)
                {
                    const int t = omp_get_thread_num(), n = omp_get_num_threads();
                    // The dynamic split (kt_dynamic_chunks() > 0, set for mixed-speed core
                    // sets) for the NEON tile too: n x chunks ranges handed out as threads finish; same tiles, same values.
                    const int dyn = kt_dynamic_chunks();
                    if (dyn > 0 && n > 1) {
                        const int chunks = std::max(1, std::min(tiles, n * dyn));
#pragma omp for schedule(dynamic, 1) nowait
                        for (int c = 0; c < chunks; ++c)
                            rows((int)((long)tiles * c / chunks) * R, (int)((long)tiles * (c + 1) / chunks) * R);
                    } else {
                        const int a = (int)((long)tiles * t / n), b = (int)((long)tiles * (t + 1) / n);
                        rows(a * R, b * R);
                    }
                }
            } else
#endif
            rows(0, full);
            if (full < M)  // < R tail rows: the tts08 kernel on the offset sub-problem (rows are independent)
                conv1d_kfused_sgemm_f32(A_base + (size_t)full * C_in, B_merged, bias, C + (size_t)full * C_out, relu, M - full,
                                        C_in, C_out, kernel_size, dilation, /*in_parallel=*/true,
                                        residual ? residual + (size_t)full * C_out : nullptr);
            return;
        }
    }
#endif
#if defined(__APPLE__) && defined(__ARM_NEON) && defined(KITTEN_HAVE_ACCELERATE)
    if (!in_parallel && !omp_in_parallel()) {
        const size_t amin = kitten_accel_sgemm_min();
        if (amin && M >= 16 && (size_t)M * C_in * C_out * kernel_size >= amin) {
            conv1d_kfused_accel(A_base, B_merged, bias, C, relu, M, C_in, C_out, kernel_size, dilation, residual);
            return;
        }
    }
#endif
    if (!in_parallel) {
#ifdef _OPENMP
        if (!omp_in_parallel()) {
            const int nthreads = omp_get_max_threads();
            if (nthreads > 1 && (size_t)M * C_in * C_out * kernel_size >= 2000000UL) {
#pragma omp parallel num_threads(nthreads)
                conv1d_kfused_sgemm_f32(A_base, B_merged, bias, C, relu,
                                        M, C_in, C_out, kernel_size, dilation,
                                        /*in_parallel=*/true, residual);
                return;
            }
        }
#endif
    }

#ifdef _OPENMP
    const int tid = in_parallel ? omp_get_thread_num() : 0;
    const int nT  = in_parallel ? omp_get_num_threads() : 1;
#else
    const int tid = 0, nT = 1;
#endif

    const int Co_t    = (C_out + TILE - 1) / TILE;
    const int m_tiles = M / MR;

    const bool n_part = (nT > 1) && (M < C_out);
    auto body = [&](const int mi_s, const int mi_e, const int co_s, const int co_e, const bool tail) {

    {
#if defined(__AVX512F__)
    // ── AVX-512: MC-blocked, single N-tile (16 cols × 8 rows), kp inner ─────
    // MC blocking: for each A row block (MC_TILES*8 rows), sweep all co_blks.
    // A[MC×C_in] stays in L2 and is reused Co_t times; cuts L3 traffic for A.
    // Each _mm512_set1_ps(scalar) used once → vfmadd231ps {1to16} embedded broadcast.
    constexpr int MC_TILES = 4;  // 4 × 8 = 32 A-rows, ~64KB per kp in L2
    // kfp32 Q10: dual N-tile (8 rows x 32 cols, 16 accumulators). Each A broadcast feeds two FMAs, so the kernel issues
    // 10 loads per 16 FMAs instead of 36 per 32: on cores with 2 load ports and 2 x 512-bit FMA units (Skylake-SP) the
    // single tile is load-bound. Every output element still sums kp then k in the same order with the same fmadd and
    // the same bias/relu epilogue, so the values are bit-identical. KITTEN_FP32_NT2=0 restores the single tile.
    const bool nt2 = fp32_nt2_enabled();
    int dual_end = co_s;
    if (nt2) while (dual_end + 1 < co_e && (dual_end + 2) * 16 <= C_out) dual_end += 2;
    for (int mc_base = mi_s; mc_base < mi_e; mc_base += MC_TILES) {
    const int mc_end = std::min(mc_base + MC_TILES, mi_e);
    for (int co_blk = co_s; co_blk < dual_end; co_blk += 2) {
        const int n0 = co_blk * 16;
        const __m512 bias_a = bias ? _mm512_loadu_ps(bias + n0) : _mm512_setzero_ps();
        const __m512 bias_b = bias ? _mm512_loadu_ps(bias + n0 + 16) : _mm512_setzero_ps();
        const __m512 zero_v = _mm512_setzero_ps();
        for (int mi = mc_base; mi < mc_end; ++mi) {
            const int m = mi * MR;
            __m512 a0a=_mm512_setzero_ps(), a0b=_mm512_setzero_ps(), a1a=_mm512_setzero_ps(), a1b=_mm512_setzero_ps();
            __m512 a2a=_mm512_setzero_ps(), a2b=_mm512_setzero_ps(), a3a=_mm512_setzero_ps(), a3b=_mm512_setzero_ps();
            __m512 a4a=_mm512_setzero_ps(), a4b=_mm512_setzero_ps(), a5a=_mm512_setzero_ps(), a5b=_mm512_setzero_ps();
            __m512 a6a=_mm512_setzero_ps(), a6b=_mm512_setzero_ps(), a7a=_mm512_setzero_ps(), a7b=_mm512_setzero_ps();
            for (int kp = 0; kp < kernel_size; ++kp) {
                const float* bpa = B_merged + ((size_t)co_blk       * kernel_size + kp) * C_in * 16;
                const float* bpb = B_merged + ((size_t)(co_blk + 1) * kernel_size + kp) * C_in * 16;
                const int row_off = kp * dilation;
                const float* r0 = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* r1 = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* r2 = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* r3 = A_base + (size_t)(m+3 + row_off) * C_in;
                const float* r4 = A_base + (size_t)(m+4 + row_off) * C_in;
                const float* r5 = A_base + (size_t)(m+5 + row_off) * C_in;
                const float* r6 = A_base + (size_t)(m+6 + row_off) * C_in;
                const float* r7 = A_base + (size_t)(m+7 + row_off) * C_in;
#pragma GCC unroll 2
                for (int k = 0; k < C_in; ++k) {
                    const __m512 ba = _mm512_loadu_ps(bpa + k * 16), bb = _mm512_loadu_ps(bpb + k * 16);
                    __m512 x;
                    x = _mm512_set1_ps(r0[k]); a0a = _mm512_fmadd_ps(x, ba, a0a); a0b = _mm512_fmadd_ps(x, bb, a0b);
                    x = _mm512_set1_ps(r1[k]); a1a = _mm512_fmadd_ps(x, ba, a1a); a1b = _mm512_fmadd_ps(x, bb, a1b);
                    x = _mm512_set1_ps(r2[k]); a2a = _mm512_fmadd_ps(x, ba, a2a); a2b = _mm512_fmadd_ps(x, bb, a2b);
                    x = _mm512_set1_ps(r3[k]); a3a = _mm512_fmadd_ps(x, ba, a3a); a3b = _mm512_fmadd_ps(x, bb, a3b);
                    x = _mm512_set1_ps(r4[k]); a4a = _mm512_fmadd_ps(x, ba, a4a); a4b = _mm512_fmadd_ps(x, bb, a4b);
                    x = _mm512_set1_ps(r5[k]); a5a = _mm512_fmadd_ps(x, ba, a5a); a5b = _mm512_fmadd_ps(x, bb, a5b);
                    x = _mm512_set1_ps(r6[k]); a6a = _mm512_fmadd_ps(x, ba, a6a); a6b = _mm512_fmadd_ps(x, bb, a6b);
                    x = _mm512_set1_ps(r7[k]); a7a = _mm512_fmadd_ps(x, ba, a7a); a7b = _mm512_fmadd_ps(x, bb, a7b);
                }
            } // kp
            auto sv2 = [&](__m512 va, __m512 vb, int row) __attribute__((always_inline)) {
                va = _mm512_add_ps(va, bias_a); vb = _mm512_add_ps(vb, bias_b);
                if (relu) { va = _mm512_max_ps(va, zero_v); vb = _mm512_max_ps(vb, zero_v); }
                float* cp = C + (size_t)(m + row) * C_out + n0;
                _mm512_storeu_ps(cp, va); _mm512_storeu_ps(cp + 16, vb);
            };
            sv2(a0a,a0b,0); sv2(a1a,a1b,1); sv2(a2a,a2b,2); sv2(a3a,a3b,3);
            sv2(a4a,a4b,4); sv2(a5a,a5b,5); sv2(a6a,a6b,6); sv2(a7a,a7b,7);
        } // mi
    } // co_blk dual
    for (int co_blk = dual_end; co_blk < co_e; ++co_blk) {
        const int n0      = co_blk * 16;
        const int n_valid = std::min(16, C_out - n0);
        const __mmask16 mask = (n_valid == 16) ? 0xFFFF : ((__mmask16)1 << n_valid) - 1;
        const __m512 bias_v  = (bias && n_valid == 16) ? _mm512_loadu_ps(bias + n0) : _mm512_setzero_ps();
        const __m512 zero_v  = _mm512_setzero_ps();
        for (int mi = mc_base; mi < mc_end; ++mi) {
            const int m = mi * MR;
            __m512 acc0=_mm512_setzero_ps(), acc1=_mm512_setzero_ps();
            __m512 acc2=_mm512_setzero_ps(), acc3=_mm512_setzero_ps();
            __m512 acc4=_mm512_setzero_ps(), acc5=_mm512_setzero_ps();
            __m512 acc6=_mm512_setzero_ps(), acc7=_mm512_setzero_ps();
            for (int kp = 0; kp < kernel_size; ++kp) {
                const size_t kp_off  = ((size_t)co_blk * kernel_size + kp) * C_in * 16;
                const int    row_off = kp * dilation;
                const float* bptr = B_merged + kp_off;
                const float* a0 = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* a1 = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* a2 = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* a3 = A_base + (size_t)(m+3 + row_off) * C_in;
                const float* a4 = A_base + (size_t)(m+4 + row_off) * C_in;
                const float* a5 = A_base + (size_t)(m+5 + row_off) * C_in;
                const float* a6 = A_base + (size_t)(m+6 + row_off) * C_in;
                const float* a7 = A_base + (size_t)(m+7 + row_off) * C_in;
                int k = 0;
                for (; k + 3 < C_in; k += 4) {
                    __m512 bv0=_mm512_loadu_ps(bptr+k*16+ 0), bv1=_mm512_loadu_ps(bptr+k*16+16);
                    __m512 bv2=_mm512_loadu_ps(bptr+k*16+32), bv3=_mm512_loadu_ps(bptr+k*16+48);
                    acc0=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+0]),bv0,acc0);
                    acc0=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+1]),bv1,acc0);
                    acc0=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+2]),bv2,acc0);
                    acc0=_mm512_fmadd_ps(_mm512_set1_ps(a0[k+3]),bv3,acc0);
                    acc1=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+0]),bv0,acc1);
                    acc1=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+1]),bv1,acc1);
                    acc1=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+2]),bv2,acc1);
                    acc1=_mm512_fmadd_ps(_mm512_set1_ps(a1[k+3]),bv3,acc1);
                    acc2=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+0]),bv0,acc2);
                    acc2=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+1]),bv1,acc2);
                    acc2=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+2]),bv2,acc2);
                    acc2=_mm512_fmadd_ps(_mm512_set1_ps(a2[k+3]),bv3,acc2);
                    acc3=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+0]),bv0,acc3);
                    acc3=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+1]),bv1,acc3);
                    acc3=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+2]),bv2,acc3);
                    acc3=_mm512_fmadd_ps(_mm512_set1_ps(a3[k+3]),bv3,acc3);
                    acc4=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+0]),bv0,acc4);
                    acc4=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+1]),bv1,acc4);
                    acc4=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+2]),bv2,acc4);
                    acc4=_mm512_fmadd_ps(_mm512_set1_ps(a4[k+3]),bv3,acc4);
                    acc5=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+0]),bv0,acc5);
                    acc5=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+1]),bv1,acc5);
                    acc5=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+2]),bv2,acc5);
                    acc5=_mm512_fmadd_ps(_mm512_set1_ps(a5[k+3]),bv3,acc5);
                    acc6=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+0]),bv0,acc6);
                    acc6=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+1]),bv1,acc6);
                    acc6=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+2]),bv2,acc6);
                    acc6=_mm512_fmadd_ps(_mm512_set1_ps(a6[k+3]),bv3,acc6);
                    acc7=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+0]),bv0,acc7);
                    acc7=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+1]),bv1,acc7);
                    acc7=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+2]),bv2,acc7);
                    acc7=_mm512_fmadd_ps(_mm512_set1_ps(a7[k+3]),bv3,acc7);
                }
                for (; k < C_in; ++k) {
                    __m512 bv=_mm512_loadu_ps(bptr+k*16);
                    acc0=_mm512_fmadd_ps(_mm512_set1_ps(a0[k]),bv,acc0);
                    acc1=_mm512_fmadd_ps(_mm512_set1_ps(a1[k]),bv,acc1);
                    acc2=_mm512_fmadd_ps(_mm512_set1_ps(a2[k]),bv,acc2);
                    acc3=_mm512_fmadd_ps(_mm512_set1_ps(a3[k]),bv,acc3);
                    acc4=_mm512_fmadd_ps(_mm512_set1_ps(a4[k]),bv,acc4);
                    acc5=_mm512_fmadd_ps(_mm512_set1_ps(a5[k]),bv,acc5);
                    acc6=_mm512_fmadd_ps(_mm512_set1_ps(a6[k]),bv,acc6);
                    acc7=_mm512_fmadd_ps(_mm512_set1_ps(a7[k]),bv,acc7);
                }
            } // kp
            {
                auto sv = [&](__m512 acc, int row) __attribute__((always_inline)) {
                    if (n_valid == 16) {
                        acc = _mm512_add_ps(acc, bias_v);
                        if (relu) acc = _mm512_max_ps(acc, zero_v);
                        _mm512_storeu_ps(C + (size_t)(m + row) * C_out + n0, acc);
                    } else {
                        if (bias) acc = _mm512_add_ps(acc, _mm512_maskz_loadu_ps(mask, bias + n0));
                        if (relu) acc = _mm512_max_ps(acc, zero_v);
                        _mm512_mask_storeu_ps(C + (size_t)(m + row) * C_out + n0, mask, acc);
                    }
                };
                sv(acc0,0); sv(acc1,1); sv(acc2,2); sv(acc3,3);
                sv(acc4,4); sv(acc5,5); sv(acc6,6); sv(acc7,7);
            }
        } // mi
    } // co_blk
    } // mc_base
#elif defined(__AVX2__)
    // ── AVX2 dual co_blk (8 rows × 16 cols), MC-blocked ─────────────────────
    // VEX encoding has no embedded-broadcast FMA → dual N-tile remains optimal
    // MC blocking: for each A row block sweep all co_blks → A stays in L2.
    {
    constexpr int MC_TILES = 4;
    const bool h4 = fp32_avx2_h4_enabled();
    // kfp32 Q14: full triples of 8-col blocks first (4 x 24 tile), then pairs, then singles.
    int tri_end = co_s;
    if (h4 && fp32_avx2_t3_enabled())
        while (tri_end + 2 < co_e && (tri_end + 3) * 8 <= C_out) tri_end += 3;
    int dual_end = tri_end;
    while (dual_end + 1 < co_e && (dual_end + 2) * 8 <= C_out) dual_end += 2;
    // kfp32 Q12: the 8 x 16 dual tile needs 16 accumulators + weights + a broadcast, more than the 16 ymm registers,
    // so GCC keeps 13 accumulators on the stack (26 stack loads/stores per 64 FMAs in the hot loop). Run each 8-row
    // tile as two 4 x 16 halves instead (8 accumulators + 2 weights + 1 broadcast = 11 registers, no spills). Every
    // output element still sums kp then k ascending with the same fmadd, bias add and relu: bit-identical.
    // KITTEN_FP32_AVX2_H4=0 restores the 8-row tile.
    for (int mc_base = mi_s; mc_base < mi_e; mc_base += MC_TILES) {
    const int mc_end = std::min(mc_base + MC_TILES, mi_e);
    // kfp32 Q14: 4 rows x 24 cols = 12 accumulators + 3 weight vectors + 1 broadcast = 16 ymm registers. 12 independent
    // FMA chains cover Zen 2's 5-cycle x 2-pipe FMA latency (8 chains cover only 80%), and 7 loads feed 12 FMAs instead of
    // 6 per 8. Each output element still sums kp then k ascending with the same fmadd, bias add and relu: bit-identical.
    for (int co_blk = co_s; co_blk < tri_end; co_blk += 3) {
        const int n0a = co_blk * 8, n0b = n0a + 8, n0c = n0a + 16;
        const __m256 zero_v  = _mm256_setzero_ps();
        for (int mi = mc_base; mi < mc_end; ++mi) {
        for (int h = 0; h < 2; ++h) {
            const int m = mi * MR + h * 4;
            __m256 c0a=_mm256_setzero_ps(), c0b=_mm256_setzero_ps(), c0c=_mm256_setzero_ps();
            __m256 c1a=_mm256_setzero_ps(), c1b=_mm256_setzero_ps(), c1c=_mm256_setzero_ps();
            __m256 c2a=_mm256_setzero_ps(), c2b=_mm256_setzero_ps(), c2c=_mm256_setzero_ps();
            __m256 c3a=_mm256_setzero_ps(), c3b=_mm256_setzero_ps(), c3c=_mm256_setzero_ps();
            for (int kp = 0; kp < kernel_size; ++kp) {
                const float* bpa = B_merged + ((size_t)co_blk       * kernel_size + kp) * C_in * 8;
                const float* bpb = B_merged + ((size_t)(co_blk + 1) * kernel_size + kp) * C_in * 8;
                const float* bpc = B_merged + ((size_t)(co_blk + 2) * kernel_size + kp) * C_in * 8;
                const int row_off = kp * dilation;
                const float* r0 = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* r1 = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* r2 = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* r3 = A_base + (size_t)(m+3 + row_off) * C_in;
                for (int k = 0; k < C_in; ++k) {
                    const __m256 ba = _mm256_loadu_ps(bpa + k * 8), bb = _mm256_loadu_ps(bpb + k * 8);
                    const __m256 bc = _mm256_loadu_ps(bpc + k * 8);
                    __m256 x;
                    x = _mm256_set1_ps(r0[k]); c0a = _mm256_fmadd_ps(x, ba, c0a); c0b = _mm256_fmadd_ps(x, bb, c0b); c0c = _mm256_fmadd_ps(x, bc, c0c);
                    x = _mm256_set1_ps(r1[k]); c1a = _mm256_fmadd_ps(x, ba, c1a); c1b = _mm256_fmadd_ps(x, bb, c1b); c1c = _mm256_fmadd_ps(x, bc, c1c);
                    x = _mm256_set1_ps(r2[k]); c2a = _mm256_fmadd_ps(x, ba, c2a); c2b = _mm256_fmadd_ps(x, bb, c2b); c2c = _mm256_fmadd_ps(x, bc, c2c);
                    x = _mm256_set1_ps(r3[k]); c3a = _mm256_fmadd_ps(x, ba, c3a); c3b = _mm256_fmadd_ps(x, bb, c3b); c3c = _mm256_fmadd_ps(x, bc, c3c);
                }
            } // kp
            auto sv3h = [&](__m256 acca, __m256 accb, __m256 accc, int row) __attribute__((always_inline)) {
                if (bias) {
                    acca = _mm256_add_ps(acca, _mm256_loadu_ps(bias + n0a));
                    accb = _mm256_add_ps(accb, _mm256_loadu_ps(bias + n0b));
                    accc = _mm256_add_ps(accc, _mm256_loadu_ps(bias + n0c));
                } else {
                    acca = _mm256_add_ps(acca, zero_v); accb = _mm256_add_ps(accb, zero_v); accc = _mm256_add_ps(accc, zero_v);
                }
                if (relu) { acca = _mm256_max_ps(acca, zero_v); accb = _mm256_max_ps(accb, zero_v); accc = _mm256_max_ps(accc, zero_v); }
                float* cr = C + (size_t)(m + row) * C_out;
                _mm256_storeu_ps(cr + n0a, acca); _mm256_storeu_ps(cr + n0b, accb); _mm256_storeu_ps(cr + n0c, accc);
            };
            sv3h(c0a,c0b,c0c,0); sv3h(c1a,c1b,c1c,1); sv3h(c2a,c2b,c2c,2); sv3h(c3a,c3b,c3c,3);
        } // h
        } // mi
    } // co_blk triple
    if (h4) for (int co_blk = tri_end; co_blk < dual_end; co_blk += 2) {
        const int n0a = co_blk * 8, n0b = (co_blk + 1) * 8;
        const __m256 bias_va = bias ? _mm256_loadu_ps(bias + n0a) : _mm256_setzero_ps();
        const __m256 bias_vb = bias ? _mm256_loadu_ps(bias + n0b) : _mm256_setzero_ps();
        const __m256 zero_v  = _mm256_setzero_ps();
        for (int mi = mc_base; mi < mc_end; ++mi) {
        for (int h = 0; h < 2; ++h) {
            const int m = mi * MR + h * 4;
            __m256 c0a=_mm256_setzero_ps(), c0b=_mm256_setzero_ps(), c1a=_mm256_setzero_ps(), c1b=_mm256_setzero_ps();
            __m256 c2a=_mm256_setzero_ps(), c2b=_mm256_setzero_ps(), c3a=_mm256_setzero_ps(), c3b=_mm256_setzero_ps();
            for (int kp = 0; kp < kernel_size; ++kp) {
                const float* bpa = B_merged + ((size_t)co_blk       * kernel_size + kp) * C_in * 8;
                const float* bpb = B_merged + ((size_t)(co_blk + 1) * kernel_size + kp) * C_in * 8;
                const int row_off = kp * dilation;
                const float* r0 = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* r1 = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* r2 = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* r3 = A_base + (size_t)(m+3 + row_off) * C_in;
#pragma GCC unroll 2
                for (int k = 0; k < C_in; ++k) {
                    const __m256 ba = _mm256_loadu_ps(bpa + k * 8), bb = _mm256_loadu_ps(bpb + k * 8);
                    __m256 x;
                    x = _mm256_set1_ps(r0[k]); c0a = _mm256_fmadd_ps(x, ba, c0a); c0b = _mm256_fmadd_ps(x, bb, c0b);
                    x = _mm256_set1_ps(r1[k]); c1a = _mm256_fmadd_ps(x, ba, c1a); c1b = _mm256_fmadd_ps(x, bb, c1b);
                    x = _mm256_set1_ps(r2[k]); c2a = _mm256_fmadd_ps(x, ba, c2a); c2b = _mm256_fmadd_ps(x, bb, c2b);
                    x = _mm256_set1_ps(r3[k]); c3a = _mm256_fmadd_ps(x, ba, c3a); c3b = _mm256_fmadd_ps(x, bb, c3b);
                }
            } // kp
            auto sv2h = [&](__m256 acca, __m256 accb, int row) __attribute__((always_inline)) {
                acca = _mm256_add_ps(acca, bias_va);
                accb = _mm256_add_ps(accb, bias_vb);
                if (relu) { acca = _mm256_max_ps(acca, zero_v); accb = _mm256_max_ps(accb, zero_v); }
                _mm256_storeu_ps(C + (size_t)(m + row) * C_out + n0a, acca);
                _mm256_storeu_ps(C + (size_t)(m + row) * C_out + n0b, accb);
            };
            sv2h(c0a,c0b,0); sv2h(c1a,c1b,1); sv2h(c2a,c2b,2); sv2h(c3a,c3b,3);
        } // h
        } // mi
    } // co_blk dual h4
    if (!h4) for (int co_blk = tri_end; co_blk < dual_end; co_blk += 2) {
        const int n0a = co_blk * 8, n0b = (co_blk + 1) * 8;
        const __m256 bias_va = bias ? _mm256_loadu_ps(bias + n0a) : _mm256_setzero_ps();
        const __m256 bias_vb = bias ? _mm256_loadu_ps(bias + n0b) : _mm256_setzero_ps();
        const __m256 zero_v  = _mm256_setzero_ps();
        for (int mi = mc_base; mi < mc_end; ++mi) {
            const int m = mi * MR;
            __m256 acc0a=_mm256_setzero_ps(), acc0b=_mm256_setzero_ps();
            __m256 acc1a=_mm256_setzero_ps(), acc1b=_mm256_setzero_ps();
            __m256 acc2a=_mm256_setzero_ps(), acc2b=_mm256_setzero_ps();
            __m256 acc3a=_mm256_setzero_ps(), acc3b=_mm256_setzero_ps();
            __m256 acc4a=_mm256_setzero_ps(), acc4b=_mm256_setzero_ps();
            __m256 acc5a=_mm256_setzero_ps(), acc5b=_mm256_setzero_ps();
            __m256 acc6a=_mm256_setzero_ps(), acc6b=_mm256_setzero_ps();
            __m256 acc7a=_mm256_setzero_ps(), acc7b=_mm256_setzero_ps();
            for (int kp = 0; kp < kernel_size; ++kp) {
                const size_t kp_off_a = ((size_t)co_blk       * kernel_size + kp) * C_in * 8;
                const size_t kp_off_b = ((size_t)(co_blk + 1) * kernel_size + kp) * C_in * 8;
                const int    row_off  = kp * dilation;
                const float* bpa = B_merged + kp_off_a;
                const float* bpb = B_merged + kp_off_b;
                const float* a0  = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* a1  = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* a2  = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* a3  = A_base + (size_t)(m+3 + row_off) * C_in;
                const float* a4  = A_base + (size_t)(m+4 + row_off) * C_in;
                const float* a5  = A_base + (size_t)(m+5 + row_off) * C_in;
                const float* a6  = A_base + (size_t)(m+6 + row_off) * C_in;
                const float* a7  = A_base + (size_t)(m+7 + row_off) * C_in;
                int k = 0;
                for (; k + 3 < C_in; k += 4) {
                    __m256 bva0=_mm256_loadu_ps(bpa+k*8+ 0), bva1=_mm256_loadu_ps(bpa+k*8+ 8);
                    __m256 bva2=_mm256_loadu_ps(bpa+k*8+16), bva3=_mm256_loadu_ps(bpa+k*8+24);
                    __m256 bvb0=_mm256_loadu_ps(bpb+k*8+ 0), bvb1=_mm256_loadu_ps(bpb+k*8+ 8);
                    __m256 bvb2=_mm256_loadu_ps(bpb+k*8+16), bvb3=_mm256_loadu_ps(bpb+k*8+24);
#define KF8X2_256(acca,accb,ar) do{ \
    __m256 _a0=_mm256_set1_ps((ar)[k+0]),_a1=_mm256_set1_ps((ar)[k+1]); \
    __m256 _a2=_mm256_set1_ps((ar)[k+2]),_a3=_mm256_set1_ps((ar)[k+3]); \
    acca=_mm256_fmadd_ps(_a0,bva0,acca); accb=_mm256_fmadd_ps(_a0,bvb0,accb); \
    acca=_mm256_fmadd_ps(_a1,bva1,acca); accb=_mm256_fmadd_ps(_a1,bvb1,accb); \
    acca=_mm256_fmadd_ps(_a2,bva2,acca); accb=_mm256_fmadd_ps(_a2,bvb2,accb); \
    acca=_mm256_fmadd_ps(_a3,bva3,acca); accb=_mm256_fmadd_ps(_a3,bvb3,accb); }while(0)
                    KF8X2_256(acc0a,acc0b,a0); KF8X2_256(acc1a,acc1b,a1);
                    KF8X2_256(acc2a,acc2b,a2); KF8X2_256(acc3a,acc3b,a3);
                    KF8X2_256(acc4a,acc4b,a4); KF8X2_256(acc5a,acc5b,a5);
                    KF8X2_256(acc6a,acc6b,a6); KF8X2_256(acc7a,acc7b,a7);
#undef KF8X2_256
                }
                for (; k < C_in; ++k) {
                    __m256 bva=_mm256_loadu_ps(bpa+k*8), bvb=_mm256_loadu_ps(bpb+k*8);
                    __m256 _a0=_mm256_set1_ps(a0[k]), _a1=_mm256_set1_ps(a1[k]);
                    __m256 _a2=_mm256_set1_ps(a2[k]), _a3=_mm256_set1_ps(a3[k]);
                    __m256 _a4=_mm256_set1_ps(a4[k]), _a5=_mm256_set1_ps(a5[k]);
                    __m256 _a6=_mm256_set1_ps(a6[k]), _a7=_mm256_set1_ps(a7[k]);
                    acc0a=_mm256_fmadd_ps(_a0,bva,acc0a); acc0b=_mm256_fmadd_ps(_a0,bvb,acc0b);
                    acc1a=_mm256_fmadd_ps(_a1,bva,acc1a); acc1b=_mm256_fmadd_ps(_a1,bvb,acc1b);
                    acc2a=_mm256_fmadd_ps(_a2,bva,acc2a); acc2b=_mm256_fmadd_ps(_a2,bvb,acc2b);
                    acc3a=_mm256_fmadd_ps(_a3,bva,acc3a); acc3b=_mm256_fmadd_ps(_a3,bvb,acc3b);
                    acc4a=_mm256_fmadd_ps(_a4,bva,acc4a); acc4b=_mm256_fmadd_ps(_a4,bvb,acc4b);
                    acc5a=_mm256_fmadd_ps(_a5,bva,acc5a); acc5b=_mm256_fmadd_ps(_a5,bvb,acc5b);
                    acc6a=_mm256_fmadd_ps(_a6,bva,acc6a); acc6b=_mm256_fmadd_ps(_a6,bvb,acc6b);
                    acc7a=_mm256_fmadd_ps(_a7,bva,acc7a); acc7b=_mm256_fmadd_ps(_a7,bvb,acc7b);
                }
            } // kp
            {
                auto sv2 = [&](__m256 acca, __m256 accb, int row) __attribute__((always_inline)) {
                    acca = _mm256_add_ps(acca, bias_va);
                    accb = _mm256_add_ps(accb, bias_vb);
                    if (relu) { acca = _mm256_max_ps(acca, zero_v); accb = _mm256_max_ps(accb, zero_v); }
                    _mm256_storeu_ps(C + (size_t)(m + row) * C_out + n0a, acca);
                    _mm256_storeu_ps(C + (size_t)(m + row) * C_out + n0b, accb);
                };
                sv2(acc0a,acc0b,0); sv2(acc1a,acc1b,1); sv2(acc2a,acc2b,2);
                sv2(acc3a,acc3b,3); sv2(acc4a,acc4b,4); sv2(acc5a,acc5b,5);
                sv2(acc6a,acc6b,6); sv2(acc7a,acc7b,7);
            }
        } // mi
    } // co_blk dual
    // ── AVX2 single co_blk remainder ─────────────────────────────────────
    for (int co_blk = dual_end; co_blk < co_e; ++co_blk) {
        const int n0      = co_blk * 8;
        const int n_valid = std::min(8, C_out - n0);
        const __m256 zero_v = _mm256_setzero_ps();
        for (int mi = mc_base; mi < mc_end; ++mi) {
            const int m = mi * MR;
            __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
            __m256 acc2=_mm256_setzero_ps(), acc3=_mm256_setzero_ps();
            __m256 acc4=_mm256_setzero_ps(), acc5=_mm256_setzero_ps();
            __m256 acc6=_mm256_setzero_ps(), acc7=_mm256_setzero_ps();
            for (int kp = 0; kp < kernel_size; ++kp) {
                const size_t kp_off = ((size_t)co_blk * kernel_size + kp) * C_in * 8;
                const int    row_off = kp * dilation;
                const float* bptr = B_merged + kp_off;
                const float* a0  = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* a1  = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* a2  = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* a3  = A_base + (size_t)(m+3 + row_off) * C_in;
                const float* a4  = A_base + (size_t)(m+4 + row_off) * C_in;
                const float* a5  = A_base + (size_t)(m+5 + row_off) * C_in;
                const float* a6  = A_base + (size_t)(m+6 + row_off) * C_in;
                const float* a7  = A_base + (size_t)(m+7 + row_off) * C_in;
                int k = 0;
                for (; k + 3 < C_in; k += 4) {
                    const float* bp = bptr + k * 8;
                    __m256 bv0=_mm256_loadu_ps(bp+ 0), bv1=_mm256_loadu_ps(bp+ 8);
                    __m256 bv2=_mm256_loadu_ps(bp+16), bv3=_mm256_loadu_ps(bp+24);
                    acc0=_mm256_fmadd_ps(_mm256_set1_ps(a0[k+0]),bv0,acc0);
                    acc0=_mm256_fmadd_ps(_mm256_set1_ps(a0[k+1]),bv1,acc0);
                    acc0=_mm256_fmadd_ps(_mm256_set1_ps(a0[k+2]),bv2,acc0);
                    acc0=_mm256_fmadd_ps(_mm256_set1_ps(a0[k+3]),bv3,acc0);
                    acc1=_mm256_fmadd_ps(_mm256_set1_ps(a1[k+0]),bv0,acc1);
                    acc1=_mm256_fmadd_ps(_mm256_set1_ps(a1[k+1]),bv1,acc1);
                    acc1=_mm256_fmadd_ps(_mm256_set1_ps(a1[k+2]),bv2,acc1);
                    acc1=_mm256_fmadd_ps(_mm256_set1_ps(a1[k+3]),bv3,acc1);
                    acc2=_mm256_fmadd_ps(_mm256_set1_ps(a2[k+0]),bv0,acc2);
                    acc2=_mm256_fmadd_ps(_mm256_set1_ps(a2[k+1]),bv1,acc2);
                    acc2=_mm256_fmadd_ps(_mm256_set1_ps(a2[k+2]),bv2,acc2);
                    acc2=_mm256_fmadd_ps(_mm256_set1_ps(a2[k+3]),bv3,acc2);
                    acc3=_mm256_fmadd_ps(_mm256_set1_ps(a3[k+0]),bv0,acc3);
                    acc3=_mm256_fmadd_ps(_mm256_set1_ps(a3[k+1]),bv1,acc3);
                    acc3=_mm256_fmadd_ps(_mm256_set1_ps(a3[k+2]),bv2,acc3);
                    acc3=_mm256_fmadd_ps(_mm256_set1_ps(a3[k+3]),bv3,acc3);
                    acc4=_mm256_fmadd_ps(_mm256_set1_ps(a4[k+0]),bv0,acc4);
                    acc4=_mm256_fmadd_ps(_mm256_set1_ps(a4[k+1]),bv1,acc4);
                    acc4=_mm256_fmadd_ps(_mm256_set1_ps(a4[k+2]),bv2,acc4);
                    acc4=_mm256_fmadd_ps(_mm256_set1_ps(a4[k+3]),bv3,acc4);
                    acc5=_mm256_fmadd_ps(_mm256_set1_ps(a5[k+0]),bv0,acc5);
                    acc5=_mm256_fmadd_ps(_mm256_set1_ps(a5[k+1]),bv1,acc5);
                    acc5=_mm256_fmadd_ps(_mm256_set1_ps(a5[k+2]),bv2,acc5);
                    acc5=_mm256_fmadd_ps(_mm256_set1_ps(a5[k+3]),bv3,acc5);
                    acc6=_mm256_fmadd_ps(_mm256_set1_ps(a6[k+0]),bv0,acc6);
                    acc6=_mm256_fmadd_ps(_mm256_set1_ps(a6[k+1]),bv1,acc6);
                    acc6=_mm256_fmadd_ps(_mm256_set1_ps(a6[k+2]),bv2,acc6);
                    acc6=_mm256_fmadd_ps(_mm256_set1_ps(a6[k+3]),bv3,acc6);
                    acc7=_mm256_fmadd_ps(_mm256_set1_ps(a7[k+0]),bv0,acc7);
                    acc7=_mm256_fmadd_ps(_mm256_set1_ps(a7[k+1]),bv1,acc7);
                    acc7=_mm256_fmadd_ps(_mm256_set1_ps(a7[k+2]),bv2,acc7);
                    acc7=_mm256_fmadd_ps(_mm256_set1_ps(a7[k+3]),bv3,acc7);
                }
                for (; k < C_in; ++k) {
                    __m256 bv=_mm256_loadu_ps(bptr+k*8);
                    acc0=_mm256_fmadd_ps(_mm256_set1_ps(a0[k]),bv,acc0);
                    acc1=_mm256_fmadd_ps(_mm256_set1_ps(a1[k]),bv,acc1);
                    acc2=_mm256_fmadd_ps(_mm256_set1_ps(a2[k]),bv,acc2);
                    acc3=_mm256_fmadd_ps(_mm256_set1_ps(a3[k]),bv,acc3);
                    acc4=_mm256_fmadd_ps(_mm256_set1_ps(a4[k]),bv,acc4);
                    acc5=_mm256_fmadd_ps(_mm256_set1_ps(a5[k]),bv,acc5);
                    acc6=_mm256_fmadd_ps(_mm256_set1_ps(a6[k]),bv,acc6);
                    acc7=_mm256_fmadd_ps(_mm256_set1_ps(a7[k]),bv,acc7);
                }
            } // kp
            if (n_valid == 8) {
                auto sv8 = [&](__m256 acc, int row) __attribute__((always_inline)) {
                    if (bias) acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias + n0));
                    if (relu) acc = _mm256_max_ps(acc, zero_v);
                    _mm256_storeu_ps(C + (size_t)(m + row) * C_out + n0, acc);
                };
                sv8(acc0,0); sv8(acc1,1); sv8(acc2,2);
                sv8(acc3,3); sv8(acc4,4); sv8(acc5,5);
                sv8(acc6,6); sv8(acc7,7);
            } else {
                alignas(32) float tmp8[MR][8];
                _mm256_store_ps(tmp8[0], acc0); _mm256_store_ps(tmp8[1], acc1);
                _mm256_store_ps(tmp8[2], acc2); _mm256_store_ps(tmp8[3], acc3);
                _mm256_store_ps(tmp8[4], acc4); _mm256_store_ps(tmp8[5], acc5);
                _mm256_store_ps(tmp8[6], acc6); _mm256_store_ps(tmp8[7], acc7);
                for (int r = 0; r < MR; ++r) {
                    float* cp = C + (size_t)(m + r) * C_out + n0;
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = tmp8[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                        cp[oc] = relu ? std::max(0.f, v) : v;
                    }
                }
            }
        } // mi
    } // co_blk single
    } // mc_base
    } // AVX2 dual_end block
#elif defined(__ARM_NEON)
    if (const int tile = neon_conv_tile_rows()) {
        neon_kfused_retiled(tile, A_base, B_merged, bias, C, relu, mi_s * MR, mi_e * MR, co_s, co_e, C_in, C_out,
                            kernel_size, dilation);
    } else
    // ── NEON: MC-blocked, dual co_blk (8 rows × 8 cols), kp inner ────────────
    {
    constexpr int MC_TILES = 4;
    int dual_end = co_s;
    while (dual_end + 1 < co_e && (dual_end + 2) * 4 <= C_out) dual_end += 2;
    for (int mc_base = mi_s; mc_base < mi_e; mc_base += MC_TILES) {
    const int mc_end = std::min(mc_base + MC_TILES, mi_e);
    // ── Dual co_blk: 8 rows × 8 cols ─────────────────────────────────────
    for (int co_blk = co_s; co_blk < dual_end; co_blk += 2) {
        const int n0a = co_blk * 4, n0b = (co_blk + 1) * 4;
        const float32x4_t zero_v = vdupq_n_f32(0.f);
        for (int mi = mc_base; mi < mc_end; ++mi) {
            const int m = mi * MR;
            float32x4_t acc0a=vdupq_n_f32(0), acc0b=vdupq_n_f32(0);
            float32x4_t acc1a=vdupq_n_f32(0), acc1b=vdupq_n_f32(0);
            float32x4_t acc2a=vdupq_n_f32(0), acc2b=vdupq_n_f32(0);
            float32x4_t acc3a=vdupq_n_f32(0), acc3b=vdupq_n_f32(0);
            float32x4_t acc4a=vdupq_n_f32(0), acc4b=vdupq_n_f32(0);
            float32x4_t acc5a=vdupq_n_f32(0), acc5b=vdupq_n_f32(0);
            float32x4_t acc6a=vdupq_n_f32(0), acc6b=vdupq_n_f32(0);
            float32x4_t acc7a=vdupq_n_f32(0), acc7b=vdupq_n_f32(0);
            for (int kp = 0; kp < kernel_size; ++kp) {
                const float* bp0 = B_merged + ((size_t)co_blk       * kernel_size + kp) * C_in * 4;
                const float* bp1 = B_merged + ((size_t)(co_blk + 1) * kernel_size + kp) * C_in * 4;
                const int row_off = kp * dilation;
                const float* a0 = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* a1 = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* a2 = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* a3 = A_base + (size_t)(m+3 + row_off) * C_in;
                const float* a4 = A_base + (size_t)(m+4 + row_off) * C_in;
                const float* a5 = A_base + (size_t)(m+5 + row_off) * C_in;
                const float* a6 = A_base + (size_t)(m+6 + row_off) * C_in;
                const float* a7 = A_base + (size_t)(m+7 + row_off) * C_in;
                int k = 0;
                for (; k + 3 < C_in; k += 4) {
                    float32x4_t ba0 = vld1q_f32(bp0 + k*4 +  0);
                    float32x4_t ba1 = vld1q_f32(bp0 + k*4 +  4);
                    float32x4_t ba2 = vld1q_f32(bp0 + k*4 +  8);
                    float32x4_t ba3 = vld1q_f32(bp0 + k*4 + 12);
                    float32x4_t bb0 = vld1q_f32(bp1 + k*4 +  0);
                    float32x4_t bb1 = vld1q_f32(bp1 + k*4 +  4);
                    float32x4_t bb2 = vld1q_f32(bp1 + k*4 +  8);
                    float32x4_t bb3 = vld1q_f32(bp1 + k*4 + 12);
                    float32x4_t av0 = vld1q_f32(a0 + k);
                    float32x4_t av1 = vld1q_f32(a1 + k);
                    float32x4_t av2 = vld1q_f32(a2 + k);
                    float32x4_t av3 = vld1q_f32(a3 + k);
                    float32x4_t av4 = vld1q_f32(a4 + k);
                    float32x4_t av5 = vld1q_f32(a5 + k);
                    float32x4_t av6 = vld1q_f32(a6 + k);
                    float32x4_t av7 = vld1q_f32(a7 + k);
                    acc0a = vfmaq_laneq_f32(acc0a, ba0, av0, 0); acc0b = vfmaq_laneq_f32(acc0b, bb0, av0, 0);
                    acc0a = vfmaq_laneq_f32(acc0a, ba1, av0, 1); acc0b = vfmaq_laneq_f32(acc0b, bb1, av0, 1);
                    acc0a = vfmaq_laneq_f32(acc0a, ba2, av0, 2); acc0b = vfmaq_laneq_f32(acc0b, bb2, av0, 2);
                    acc0a = vfmaq_laneq_f32(acc0a, ba3, av0, 3); acc0b = vfmaq_laneq_f32(acc0b, bb3, av0, 3);
                    acc1a = vfmaq_laneq_f32(acc1a, ba0, av1, 0); acc1b = vfmaq_laneq_f32(acc1b, bb0, av1, 0);
                    acc1a = vfmaq_laneq_f32(acc1a, ba1, av1, 1); acc1b = vfmaq_laneq_f32(acc1b, bb1, av1, 1);
                    acc1a = vfmaq_laneq_f32(acc1a, ba2, av1, 2); acc1b = vfmaq_laneq_f32(acc1b, bb2, av1, 2);
                    acc1a = vfmaq_laneq_f32(acc1a, ba3, av1, 3); acc1b = vfmaq_laneq_f32(acc1b, bb3, av1, 3);
                    acc2a = vfmaq_laneq_f32(acc2a, ba0, av2, 0); acc2b = vfmaq_laneq_f32(acc2b, bb0, av2, 0);
                    acc2a = vfmaq_laneq_f32(acc2a, ba1, av2, 1); acc2b = vfmaq_laneq_f32(acc2b, bb1, av2, 1);
                    acc2a = vfmaq_laneq_f32(acc2a, ba2, av2, 2); acc2b = vfmaq_laneq_f32(acc2b, bb2, av2, 2);
                    acc2a = vfmaq_laneq_f32(acc2a, ba3, av2, 3); acc2b = vfmaq_laneq_f32(acc2b, bb3, av2, 3);
                    acc3a = vfmaq_laneq_f32(acc3a, ba0, av3, 0); acc3b = vfmaq_laneq_f32(acc3b, bb0, av3, 0);
                    acc3a = vfmaq_laneq_f32(acc3a, ba1, av3, 1); acc3b = vfmaq_laneq_f32(acc3b, bb1, av3, 1);
                    acc3a = vfmaq_laneq_f32(acc3a, ba2, av3, 2); acc3b = vfmaq_laneq_f32(acc3b, bb2, av3, 2);
                    acc3a = vfmaq_laneq_f32(acc3a, ba3, av3, 3); acc3b = vfmaq_laneq_f32(acc3b, bb3, av3, 3);
                    acc4a = vfmaq_laneq_f32(acc4a, ba0, av4, 0); acc4b = vfmaq_laneq_f32(acc4b, bb0, av4, 0);
                    acc4a = vfmaq_laneq_f32(acc4a, ba1, av4, 1); acc4b = vfmaq_laneq_f32(acc4b, bb1, av4, 1);
                    acc4a = vfmaq_laneq_f32(acc4a, ba2, av4, 2); acc4b = vfmaq_laneq_f32(acc4b, bb2, av4, 2);
                    acc4a = vfmaq_laneq_f32(acc4a, ba3, av4, 3); acc4b = vfmaq_laneq_f32(acc4b, bb3, av4, 3);
                    acc5a = vfmaq_laneq_f32(acc5a, ba0, av5, 0); acc5b = vfmaq_laneq_f32(acc5b, bb0, av5, 0);
                    acc5a = vfmaq_laneq_f32(acc5a, ba1, av5, 1); acc5b = vfmaq_laneq_f32(acc5b, bb1, av5, 1);
                    acc5a = vfmaq_laneq_f32(acc5a, ba2, av5, 2); acc5b = vfmaq_laneq_f32(acc5b, bb2, av5, 2);
                    acc5a = vfmaq_laneq_f32(acc5a, ba3, av5, 3); acc5b = vfmaq_laneq_f32(acc5b, bb3, av5, 3);
                    acc6a = vfmaq_laneq_f32(acc6a, ba0, av6, 0); acc6b = vfmaq_laneq_f32(acc6b, bb0, av6, 0);
                    acc6a = vfmaq_laneq_f32(acc6a, ba1, av6, 1); acc6b = vfmaq_laneq_f32(acc6b, bb1, av6, 1);
                    acc6a = vfmaq_laneq_f32(acc6a, ba2, av6, 2); acc6b = vfmaq_laneq_f32(acc6b, bb2, av6, 2);
                    acc6a = vfmaq_laneq_f32(acc6a, ba3, av6, 3); acc6b = vfmaq_laneq_f32(acc6b, bb3, av6, 3);
                    acc7a = vfmaq_laneq_f32(acc7a, ba0, av7, 0); acc7b = vfmaq_laneq_f32(acc7b, bb0, av7, 0);
                    acc7a = vfmaq_laneq_f32(acc7a, ba1, av7, 1); acc7b = vfmaq_laneq_f32(acc7b, bb1, av7, 1);
                    acc7a = vfmaq_laneq_f32(acc7a, ba2, av7, 2); acc7b = vfmaq_laneq_f32(acc7b, bb2, av7, 2);
                    acc7a = vfmaq_laneq_f32(acc7a, ba3, av7, 3); acc7b = vfmaq_laneq_f32(acc7b, bb3, av7, 3);
                }
                for (; k < C_in; ++k) {
                    float32x4_t bav = vld1q_f32(bp0 + k * 4);
                    float32x4_t bbv = vld1q_f32(bp1 + k * 4);
                    acc0a = vfmaq_n_f32(acc0a, bav, a0[k]); acc0b = vfmaq_n_f32(acc0b, bbv, a0[k]);
                    acc1a = vfmaq_n_f32(acc1a, bav, a1[k]); acc1b = vfmaq_n_f32(acc1b, bbv, a1[k]);
                    acc2a = vfmaq_n_f32(acc2a, bav, a2[k]); acc2b = vfmaq_n_f32(acc2b, bbv, a2[k]);
                    acc3a = vfmaq_n_f32(acc3a, bav, a3[k]); acc3b = vfmaq_n_f32(acc3b, bbv, a3[k]);
                    acc4a = vfmaq_n_f32(acc4a, bav, a4[k]); acc4b = vfmaq_n_f32(acc4b, bbv, a4[k]);
                    acc5a = vfmaq_n_f32(acc5a, bav, a5[k]); acc5b = vfmaq_n_f32(acc5b, bbv, a5[k]);
                    acc6a = vfmaq_n_f32(acc6a, bav, a6[k]); acc6b = vfmaq_n_f32(acc6b, bbv, a6[k]);
                    acc7a = vfmaq_n_f32(acc7a, bav, a7[k]); acc7b = vfmaq_n_f32(acc7b, bbv, a7[k]);
                }
            } // kp
            float32x4_t bva = bias ? vld1q_f32(bias + n0a) : vdupq_n_f32(0.f);
            float32x4_t bvb = bias ? vld1q_f32(bias + n0b) : vdupq_n_f32(0.f);
            auto sv2 = [&](float32x4_t acca, float32x4_t accb, int row)
                __attribute__((always_inline)) {
                acca = vaddq_f32(acca, bva); accb = vaddq_f32(accb, bvb);
                if (relu) { acca = vmaxq_f32(acca, zero_v); accb = vmaxq_f32(accb, zero_v); }
                vst1q_f32(C + (size_t)(m + row) * C_out + n0a, acca);
                vst1q_f32(C + (size_t)(m + row) * C_out + n0b, accb);
            };
            sv2(acc0a,acc0b,0); sv2(acc1a,acc1b,1); sv2(acc2a,acc2b,2); sv2(acc3a,acc3b,3);
            sv2(acc4a,acc4b,4); sv2(acc5a,acc5b,5); sv2(acc6a,acc6b,6); sv2(acc7a,acc7b,7);
        } // mi
    } // co_blk dual
    // ── Single co_blk remainder: 8 rows × 4 cols ──────────────────────────
    for (int co_blk = dual_end; co_blk < co_e; ++co_blk) {
        const int n0      = co_blk * 4;
        const int n_valid = std::min(4, C_out - n0);
        const float32x4_t zero_v = vdupq_n_f32(0.f);
        for (int mi = mc_base; mi < mc_end; ++mi) {
            const int m = mi * MR;
            float32x4_t acc0=vdupq_n_f32(0), acc1=vdupq_n_f32(0);
            float32x4_t acc2=vdupq_n_f32(0), acc3=vdupq_n_f32(0);
            float32x4_t acc4=vdupq_n_f32(0), acc5=vdupq_n_f32(0);
            float32x4_t acc6=vdupq_n_f32(0), acc7=vdupq_n_f32(0);
            for (int kp = 0; kp < kernel_size; ++kp) {
                const float* bptr = B_merged + ((size_t)co_blk * kernel_size + kp) * C_in * 4;
                const int row_off = kp * dilation;
                const float* a0 = A_base + (size_t)(m+0 + row_off) * C_in;
                const float* a1 = A_base + (size_t)(m+1 + row_off) * C_in;
                const float* a2 = A_base + (size_t)(m+2 + row_off) * C_in;
                const float* a3 = A_base + (size_t)(m+3 + row_off) * C_in;
                const float* a4 = A_base + (size_t)(m+4 + row_off) * C_in;
                const float* a5 = A_base + (size_t)(m+5 + row_off) * C_in;
                const float* a6 = A_base + (size_t)(m+6 + row_off) * C_in;
                const float* a7 = A_base + (size_t)(m+7 + row_off) * C_in;
                int k = 0;
                for (; k + 3 < C_in; k += 4) {
                    const float* bp = bptr + k * 4;
                    float32x4_t bv0 = vld1q_f32(bp +  0);
                    float32x4_t bv1 = vld1q_f32(bp +  4);
                    float32x4_t bv2 = vld1q_f32(bp +  8);
                    float32x4_t bv3 = vld1q_f32(bp + 12);
                    float32x4_t av0 = vld1q_f32(a0 + k);
                    float32x4_t av1 = vld1q_f32(a1 + k);
                    float32x4_t av2 = vld1q_f32(a2 + k);
                    float32x4_t av3 = vld1q_f32(a3 + k);
                    float32x4_t av4 = vld1q_f32(a4 + k);
                    float32x4_t av5 = vld1q_f32(a5 + k);
                    float32x4_t av6 = vld1q_f32(a6 + k);
                    float32x4_t av7 = vld1q_f32(a7 + k);
                    acc0 = vfmaq_laneq_f32(acc0, bv0, av0, 0); acc0 = vfmaq_laneq_f32(acc0, bv1, av0, 1);
                    acc0 = vfmaq_laneq_f32(acc0, bv2, av0, 2); acc0 = vfmaq_laneq_f32(acc0, bv3, av0, 3);
                    acc1 = vfmaq_laneq_f32(acc1, bv0, av1, 0); acc1 = vfmaq_laneq_f32(acc1, bv1, av1, 1);
                    acc1 = vfmaq_laneq_f32(acc1, bv2, av1, 2); acc1 = vfmaq_laneq_f32(acc1, bv3, av1, 3);
                    acc2 = vfmaq_laneq_f32(acc2, bv0, av2, 0); acc2 = vfmaq_laneq_f32(acc2, bv1, av2, 1);
                    acc2 = vfmaq_laneq_f32(acc2, bv2, av2, 2); acc2 = vfmaq_laneq_f32(acc2, bv3, av2, 3);
                    acc3 = vfmaq_laneq_f32(acc3, bv0, av3, 0); acc3 = vfmaq_laneq_f32(acc3, bv1, av3, 1);
                    acc3 = vfmaq_laneq_f32(acc3, bv2, av3, 2); acc3 = vfmaq_laneq_f32(acc3, bv3, av3, 3);
                    acc4 = vfmaq_laneq_f32(acc4, bv0, av4, 0); acc4 = vfmaq_laneq_f32(acc4, bv1, av4, 1);
                    acc4 = vfmaq_laneq_f32(acc4, bv2, av4, 2); acc4 = vfmaq_laneq_f32(acc4, bv3, av4, 3);
                    acc5 = vfmaq_laneq_f32(acc5, bv0, av5, 0); acc5 = vfmaq_laneq_f32(acc5, bv1, av5, 1);
                    acc5 = vfmaq_laneq_f32(acc5, bv2, av5, 2); acc5 = vfmaq_laneq_f32(acc5, bv3, av5, 3);
                    acc6 = vfmaq_laneq_f32(acc6, bv0, av6, 0); acc6 = vfmaq_laneq_f32(acc6, bv1, av6, 1);
                    acc6 = vfmaq_laneq_f32(acc6, bv2, av6, 2); acc6 = vfmaq_laneq_f32(acc6, bv3, av6, 3);
                    acc7 = vfmaq_laneq_f32(acc7, bv0, av7, 0); acc7 = vfmaq_laneq_f32(acc7, bv1, av7, 1);
                    acc7 = vfmaq_laneq_f32(acc7, bv2, av7, 2); acc7 = vfmaq_laneq_f32(acc7, bv3, av7, 3);
                }
                for (; k < C_in; ++k) {
                    float32x4_t bv = vld1q_f32(bptr + k * 4);
                    acc0 = vfmaq_n_f32(acc0, bv, a0[k]); acc1 = vfmaq_n_f32(acc1, bv, a1[k]);
                    acc2 = vfmaq_n_f32(acc2, bv, a2[k]); acc3 = vfmaq_n_f32(acc3, bv, a3[k]);
                    acc4 = vfmaq_n_f32(acc4, bv, a4[k]); acc5 = vfmaq_n_f32(acc5, bv, a5[k]);
                    acc6 = vfmaq_n_f32(acc6, bv, a6[k]); acc7 = vfmaq_n_f32(acc7, bv, a7[k]);
                }
            } // kp
            if (n_valid == 4) {
                float32x4_t bias_v = bias ? vld1q_f32(bias + n0) : vdupq_n_f32(0.f);
                auto sv = [&](float32x4_t acc, int row) __attribute__((always_inline)) {
                    acc = vaddq_f32(acc, bias_v);
                    if (relu) acc = vmaxq_f32(acc, zero_v);
                    vst1q_f32(C + (size_t)(m + row) * C_out + n0, acc);
                };
                sv(acc0,0); sv(acc1,1); sv(acc2,2); sv(acc3,3);
                sv(acc4,4); sv(acc5,5); sv(acc6,6); sv(acc7,7);
            } else {
                alignas(16) float tmp[MR][4];
                vst1q_f32(tmp[0],acc0); vst1q_f32(tmp[1],acc1);
                vst1q_f32(tmp[2],acc2); vst1q_f32(tmp[3],acc3);
                vst1q_f32(tmp[4],acc4); vst1q_f32(tmp[5],acc5);
                vst1q_f32(tmp[6],acc6); vst1q_f32(tmp[7],acc7);
                for (int r = 0; r < MR; ++r) {
                    float* cp = C + (size_t)(m + r) * C_out + n0;
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = tmp[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                        cp[oc] = relu ? std::max(0.f, v) : v;
                    }
                }
            }
        } // mi
    } // co_blk single
    } // mc_base
    } // NEON block
#else
#if defined(KT_FP32_SSE)
    if (fp32_sse_enabled()) {
        sse_kfused_tiles(A_base, C_in, B_merged, kernel_size, dilation, C_in, C_out, bias, C, relu, mi_s, mi_e, co_s, co_e);
    } else
#endif
    {
    // ── Scalar fallback ──────────────────────────────────────────────────
    for (int mi = mi_s; mi < mi_e; ++mi) {
        const int m = mi * MR;
        for (int co_blk = co_s; co_blk < co_e; ++co_blk) {
        const int n0      = co_blk * TILE;
        const int n_valid = std::min(TILE, C_out - n0);
        float acc[MR][TILE] = {};
        for (int kp = 0; kp < kernel_size; ++kp) {
            const float* bptr = B_merged + ((size_t)co_blk * kernel_size + kp) * C_in * TILE;
            for (int r = 0; r < MR; ++r) {
                const float* ar = A_base + (size_t)(m + r + (size_t)kp*dilation) * C_in;
                for (int k = 0; k < C_in; ++k)
                    for (int oc = 0; oc < n_valid; ++oc)
                        acc[r][oc] += ar[k] * bptr[k * TILE + oc];
            }
        }
        for (int r = 0; r < MR; ++r) {
            float* cp = C + (size_t)(m + r) * C_out + n0;
            for (int oc = 0; oc < n_valid; ++oc) {
                float v = acc[r][oc] + (bias ? bias[n0 + oc] : 0.f);
                cp[oc] = relu ? std::max(0.f, v) : v;
            }
        }
        } // co_blk
    } // mi
    }
#endif  // AVX512/AVX2/scalar
    } // end block

    // ── Tail rows (M % MR residual) ────────────────────────────────────────
    if (tail) {
        const int co_s2 = co_s;
        const int co_e2 = co_e;
        for (int m = m_tiles * MR; m < M; ++m) {
            for (int co_blk = co_s2; co_blk < co_e2; ++co_blk) {
                const int n0      = co_blk * TILE;
                const int n_valid = std::min(TILE, C_out - n0);
#if defined(__AVX512F__)
                __m512 acc = _mm512_setzero_ps();
                for (int kp = 0; kp < kernel_size; ++kp) {
                    const float* bptr = B_merged + ((size_t)co_blk * kernel_size + kp) * C_in * 16;
                    const float* ar   = A_base + (size_t)(m + kp*dilation) * C_in;
                    int k = 0;
                    for (; k + 3 < C_in; k += 4) {
                        const float* bp = bptr + k * 16;
                        acc=_mm512_fmadd_ps(_mm512_set1_ps(ar[k+0]),_mm512_loadu_ps(bp+ 0),acc);
                        acc=_mm512_fmadd_ps(_mm512_set1_ps(ar[k+1]),_mm512_loadu_ps(bp+16),acc);
                        acc=_mm512_fmadd_ps(_mm512_set1_ps(ar[k+2]),_mm512_loadu_ps(bp+32),acc);
                        acc=_mm512_fmadd_ps(_mm512_set1_ps(ar[k+3]),_mm512_loadu_ps(bp+48),acc);
                    }
                    for (; k < C_in; ++k)
                        acc=_mm512_fmadd_ps(_mm512_set1_ps(ar[k]),_mm512_loadu_ps(bptr+k*16),acc);
                }
                {
                    __mmask16 mask = (n_valid == 16) ? 0xFFFF : ((__mmask16)1 << n_valid) - 1;
                    if (bias) acc = _mm512_add_ps(acc, _mm512_maskz_loadu_ps(mask, bias + n0));
                    if (relu) acc = _mm512_max_ps(acc, _mm512_setzero_ps());
                    _mm512_mask_storeu_ps(C + (size_t)m * C_out + n0, mask, acc);
                }
#elif defined(__AVX2__)
                __m256 acc = _mm256_setzero_ps();
                for (int kp = 0; kp < kernel_size; ++kp) {
                    const float* bptr = B_merged + ((size_t)co_blk * kernel_size + kp) * C_in * 8;
                    const float* ar   = A_base + (size_t)(m + kp*dilation) * C_in;
                    int k = 0;
                    for (; k + 3 < C_in; k += 4) {
                        const float* bp = bptr + k * 8;
                        acc=_mm256_fmadd_ps(_mm256_set1_ps(ar[k+0]),_mm256_loadu_ps(bp+ 0),acc);
                        acc=_mm256_fmadd_ps(_mm256_set1_ps(ar[k+1]),_mm256_loadu_ps(bp+ 8),acc);
                        acc=_mm256_fmadd_ps(_mm256_set1_ps(ar[k+2]),_mm256_loadu_ps(bp+16),acc);
                        acc=_mm256_fmadd_ps(_mm256_set1_ps(ar[k+3]),_mm256_loadu_ps(bp+24),acc);
                    }
                    for (; k < C_in; ++k)
                        acc=_mm256_fmadd_ps(_mm256_set1_ps(ar[k]),_mm256_loadu_ps(bptr+k*8),acc);
                }
                if (n_valid == 8) {
                    if (bias) acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias + n0));
                    if (relu) acc = _mm256_max_ps(acc, _mm256_setzero_ps());
                    _mm256_storeu_ps(C + (size_t)m * C_out + n0, acc);
                } else {
                    alignas(32) float t8[8]; _mm256_store_ps(t8, acc);
                    float* cp = C + (size_t)m * C_out + n0;
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = t8[oc] + (bias ? bias[n0 + oc] : 0.f);
                        cp[oc] = relu ? std::max(0.f, v) : v;
                    }
                }
#elif defined(__ARM_NEON)
                {
                float32x4_t acc = vdupq_n_f32(0.f);
                for (int kp = 0; kp < kernel_size; ++kp) {
                    const float* bptr = B_merged + ((size_t)co_blk * kernel_size + kp) * C_in * 4;
                    const float* ar   = A_base + (size_t)(m + kp*dilation) * C_in;
                    int k = 0;
                    for (; k + 3 < C_in; k += 4) {
                        const float* bp = bptr + k * 4;
                        acc = vfmaq_n_f32(acc, vld1q_f32(bp +  0), ar[k+0]);
                        acc = vfmaq_n_f32(acc, vld1q_f32(bp +  4), ar[k+1]);
                        acc = vfmaq_n_f32(acc, vld1q_f32(bp +  8), ar[k+2]);
                        acc = vfmaq_n_f32(acc, vld1q_f32(bp + 12), ar[k+3]);
                    }
                    for (; k < C_in; ++k)
                        acc = vfmaq_n_f32(acc, vld1q_f32(bptr + k * 4), ar[k]);
                }
                if (n_valid == 4) {
                    if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + n0));
                    if (relu) acc = vmaxq_f32(acc, vdupq_n_f32(0.f));
                    vst1q_f32(C + (size_t)m * C_out + n0, acc);
                } else {
                    alignas(16) float t4[4]; vst1q_f32(t4, acc);
                    float* cp = C + (size_t)m * C_out + n0;
                    for (int oc = 0; oc < n_valid; ++oc) {
                        float v = t4[oc] + (bias ? bias[n0 + oc] : 0.f);
                        cp[oc] = relu ? std::max(0.f, v) : v;
                    }
                }
                }
#else
                float acc[TILE] = {};
                for (int kp = 0; kp < kernel_size; ++kp) {
                    const float* bptr = B_merged + ((size_t)co_blk * kernel_size + kp) * C_in * TILE;
                    const float* ar   = A_base + (size_t)(m + kp*dilation) * C_in;
                    for (int k = 0; k < C_in; ++k)
                        for (int oc = 0; oc < n_valid; ++oc)
                            acc[oc] += ar[k] * bptr[k * TILE + oc];
                }
                float* cp = C + (size_t)m * C_out + n0;
                for (int oc = 0; oc < n_valid; ++oc) {
                    float v = acc[oc] + (bias ? bias[n0 + oc] : 0.f);
                    cp[oc] = relu ? std::max(0.f, v) : v;
                }
#endif
            }
        }
    }
    };

    if (!residual) {
        kt_split_tiles(n_part, m_tiles, Co_t, tid, nT, in_parallel, body);
        return;
    }
    // kfp32 Q2b: fused residual add. Run the share 4 row tiles (32 rows) at a time and add the residual to those rows
    // while they are still in cache. Every tile is still computed whole by one call (same values); the add is the
    // same a + b as add_fp32 (commutative, so exact whichever operand the graph lists first).
    auto add_rows = [&](int r0, int r1, int c0, int c1) {
        for (int r = r0; r < r1; ++r) {
            float* cp = C + (size_t)r * C_out;
            const float* rp = residual + (size_t)r * C_out;
            for (int c = c0; c < c1; ++c) cp[c] = cp[c] + rp[c];
        }
    };
    kt_split_tiles(n_part, m_tiles, Co_t, tid, nT, in_parallel,
                   [&](const int mi_s, const int mi_e, const int co_s, const int co_e, const bool tail) {
        const int c0 = std::min(C_out, co_s * TILE), c1 = std::min(C_out, co_e * TILE);
        for (int mb = mi_s; mb < mi_e; mb += 4) {
            const int me = std::min(mb + 4, mi_e);
            body(mb, me, co_s, co_e, false);
            add_rows(mb * MR, me * MR, c0, c1);
        }
        if (tail) {
            body(mi_e, mi_e, co_s, co_e, true);
            add_rows(m_tiles * MR, M, c0, c1);
        }
    });
}
