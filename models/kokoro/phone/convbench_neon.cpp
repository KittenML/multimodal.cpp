// convbench_neon.cpp - S0 micro-benchmark on the phone (attribution only, never a claim): the tts08 K-fused direct
// conv (conv1d_kfused_sgemm_f32, NEON 8x8 tile) on the Kokoro generator / decoder shapes, the fp32 SGEMM on the
// PL-BERT shapes, and a NEON FMA peak loop (the efficiency denominator). One thread unless --threads.
//   convbench-neon [--rows 4096] [--reps 5] [--threads 1]
// Output: JSON lines {"shape":..., "gflops":..., "ms":...} and {"peak_gflops":...}.
#include "backend/cpu/ops_neon.hpp"

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// 24 independent FMA chains (4-cycle latency x up to 4 pipes needs >= 16), 8 FLOP per vfmaq.
static long g_peak_iters = 50000000;
static double fma_peak_gflops() {
    float32x4_t a[24];
    for (int i = 0; i < 24; ++i) a[i] = vdupq_n_f32(1.0f + i * 1e-3f);
    const float32x4_t m = vdupq_n_f32(1e-7f), c = vdupq_n_f32(1e-7f);
    const long iters = g_peak_iters;
    const double t0 = now();
    for (long it = 0; it < iters; ++it) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 24; ++i) a[i] = vfmaq_f32(a[i], m, c);   // accumulator = fmla destination (no extra move)
    }
    const double t = now() - t0;
    float sink = 0;
    for (int i = 0; i < 24; ++i) sink += vgetq_lane_f32(a[i], 0);
    if (sink == 12345.f) std::printf("x");
    return iters * 24.0 * 8.0 / t / 1e9;
}

int main(int argc, char** argv) {
    int rows = 4096, reps = 5, threads = 1;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--rows")) rows = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--peak-iters")) g_peak_iters = std::atol(argv[i + 1]);
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    std::printf("{\"peak_gflops_1core\":%.2f}\n", fma_peak_gflops());
    std::fflush(stdout);
    std::mt19937 g(0);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    struct S { const char* name; int cin, cout, k, dil; };
    const S shapes[] = {
        {"gen1_c128_k3_d1", 128, 128, 3, 1},   {"gen1_c128_k3_d5", 128, 128, 3, 5},
        {"gen1_c128_k7_d1", 128, 128, 7, 1},   {"gen1_c128_k7_d3", 128, 128, 7, 3},
        {"gen1_c128_k11_d1", 128, 128, 11, 1}, {"gen1_c128_k11_d5", 128, 128, 11, 5},
        {"gen0_c256_k3_d1", 256, 256, 3, 1},   {"gen0_c256_k7_d1", 256, 256, 7, 1},
        {"gen0_c256_k11_d1", 256, 256, 11, 1}, {"dec_c1024_k3", 1024, 1024, 3, 1},
        {"f0n_c512_k3", 512, 512, 3, 1},
    };
    for (const S& s : shapes) {
        const int halo = (s.k - 1) * s.dil, M = rows;
        std::vector<float> A((size_t)(M + halo) * s.cin), W((size_t)s.cout * s.cin * s.k), bias(s.cout),
            res((size_t)M * s.cout), C0((size_t)M * s.cout), C((size_t)M * s.cout);
        for (auto& v : A) v = U(g);
        for (auto& v : W) v = U(g) * 0.05f;
        for (auto& v : bias) v = U(g);
        for (auto& v : res) v = U(g);
        float* Bp = pack_merged_weights_f32(W.data(), s.cout, s.cin, s.k);   // [C_out][K][C_in]
        const double fl = 2.0 * M * s.cin * s.cout * s.k;
        for (int tile = 0; tile <= 2; ++tile) {
            kt_neon_tile = tile;
            // identity check with bias + relu + residual against the tts08 8x8 tile
            conv1d_kfused_sgemm_f32(A.data(), Bp, bias.data(), C.data(), true, M, s.cin, s.cout, s.k, s.dil, false, res.data());
            if (tile == 0) C0 = C;
            const bool same = std::memcmp(C0.data(), C.data(), C.size() * sizeof(float)) == 0;
            double best = 1e30;
            for (int r = 0; r < reps; ++r) {
                const double t0 = now();
                conv1d_kfused_sgemm_f32(A.data(), Bp, bias.data(), C.data(), false, M, s.cin, s.cout, s.k, s.dil, false, nullptr);
                best = std::min(best, now() - t0);
            }
            std::printf("{\"shape\":\"%s\",\"tile\":%d,\"rows\":%d,\"threads\":%d,\"ms\":%.3f,\"gflops\":%.2f,\"bit_identical\":%s}\n",
                        s.name, tile, M, threads, best * 1e3, fl / best / 1e9, same ? "true" : "false");
            std::fflush(stdout);
        }
        kt_neon_tile = 0;
        delete[] Bp;
    }
    // PL-BERT shapes and a Winograd point-GEMM shape (stage-1 F(2,11): T/2 tiles x 128 x 128): sgemm_f32 with packed B
    struct G { const char* name; int m, k, n; };
    const G gs[] = {{"bert_ff1_115x768x2048", 115, 768, 2048}, {"bert_ff2_115x2048x768", 115, 2048, 768},
                    {"bert_qkv_115x768x768", 115, 768, 768}, {"wino_8517x128x128", 8517, 128, 128},
                    {"wino_1421x256x256", 1421, 256, 256}};
    for (const G& q : gs) {
        std::vector<float> A((size_t)q.m * q.k), W((size_t)q.n * q.k), bias(q.n), C0((size_t)q.m * q.n), C((size_t)q.m * q.n);
        for (auto& v : A) v = U(g);
        for (auto& v : W) v = U(g) * 0.05f;
        for (auto& v : bias) v = U(g);
        float* Bp = pack_weights_f32(W.data(), q.n, q.k);
        for (int tile = 0; tile <= 2; ++tile) {
            kt_neon_tile = tile;
            sgemm_f32(A.data(), Bp, bias.data(), C.data(), true, q.m, q.k, q.n, false);
            if (tile == 0) C0 = C;
            const bool same = std::memcmp(C0.data(), C.data(), C.size() * sizeof(float)) == 0;
            double best = 1e30;
            for (int r = 0; r < reps; ++r) {
                const double t0 = now();
                sgemm_f32(A.data(), Bp, nullptr, C.data(), false, q.m, q.k, q.n, false);
                best = std::min(best, now() - t0);
            }
            std::printf("{\"shape\":\"%s\",\"tile\":%d,\"threads\":%d,\"ms\":%.3f,\"gflops\":%.2f,\"bit_identical\":%s}\n",
                        q.name, tile, threads, best * 1e3, 2.0 * q.m * q.k * q.n / best / 1e9, same ? "true" : "false");
            std::fflush(stdout);
        }
        kt_neon_tile = 0;
        delete[] Bp;
    }
    return 0;
}
