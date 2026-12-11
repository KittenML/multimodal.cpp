// convbench.cpp - S0 micro-benchmark for the Kokoro generator conv shapes on one Zen 2 core.
// Compares the tts08 K-fused direct conv (conv1d_kfused_sgemm_f32, 4x24 AVX2 tile) with a 6x16 tile candidate,
// checks the candidate is bit-identical, and measures an FMA-peak loop for the efficiency denominator.
// Build (host): g++ -O3 -march=native -fopenmp -I<engine>/src convbench.cpp <engine objects...>
#include "backend/cpu/ops_neon.hpp"
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <omp.h>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// FMA peak: 12 independent chains (Zen 2: 2 FMA pipes x 5-cycle latency needs >= 10)
static double fma_peak_gflops() {
    __m256 a[12];
    for (int i = 0; i < 12; ++i) a[i] = _mm256_set1_ps(1.0f + i * 1e-3f);
    const __m256 m = _mm256_set1_ps(0.999999f), c = _mm256_set1_ps(1e-7f);
    const long iters = 200000000;
    double t0 = now();
    for (long it = 0; it < iters; ++it) {
#pragma GCC unroll 12
        for (int i = 0; i < 12; ++i) a[i] = _mm256_fmadd_ps(a[i], m, c);
    }
    double t = now() - t0;
    float sink = 0; for (int i = 0; i < 12; ++i) sink += _mm256_cvtss_f32(a[i]);
    if (sink == 12345.f) printf("x");
    return iters * 12.0 * 16.0 / t / 1e9;
}

// Candidate: 6 rows x 16 cols (two 8-col packed blocks), 12 accumulators, same kp-then-k fmadd order.
static void kfused_6x16(const float* A, const float* B, const float* bias, float* C, int M, int C_in, int C_out,
                        int ks, int dil) {
    const int nb = C_out / 16;
    constexpr int MCR = 48;  // rows per MC block (8 tiles of 6)
    for (int mb = 0; mb + 6 <= M; mb += MCR) {
        const int me = std::min(M - (M % 6), mb + MCR);
        for (int cb = 0; cb < nb; ++cb) {
            const int n0 = cb * 16;
            const __m256 bia = bias ? _mm256_loadu_ps(bias + n0) : _mm256_setzero_ps();
            const __m256 bib = bias ? _mm256_loadu_ps(bias + n0 + 8) : _mm256_setzero_ps();
            for (int m = mb; m < me; m += 6) {
                __m256 c0a = _mm256_setzero_ps(), c0b = _mm256_setzero_ps(), c1a = _mm256_setzero_ps(), c1b = _mm256_setzero_ps();
                __m256 c2a = _mm256_setzero_ps(), c2b = _mm256_setzero_ps(), c3a = _mm256_setzero_ps(), c3b = _mm256_setzero_ps();
                __m256 c4a = _mm256_setzero_ps(), c4b = _mm256_setzero_ps(), c5a = _mm256_setzero_ps(), c5b = _mm256_setzero_ps();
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
                float* cr = C + (size_t)m * C_out + n0;
                auto st = [&](__m256 a, __m256 b, int r) {
                    _mm256_storeu_ps(cr + (size_t)r * C_out, _mm256_add_ps(a, bia));
                    _mm256_storeu_ps(cr + (size_t)r * C_out + 8, _mm256_add_ps(b, bib));
                };
                st(c0a, c0b, 0); st(c1a, c1b, 1); st(c2a, c2b, 2); st(c3a, c3b, 3); st(c4a, c4b, 4); st(c5a, c5b, 5);
            }
        }
    }
}

int main(int argc, char** argv) {
    omp_set_num_threads(1);
    const double peak = fma_peak_gflops();
    printf("{\"fma_peak_gflops_1core\": %.1f}\n", peak);
    struct S { int C, T, k, d; } shapes[] = {
        {128, 34200, 3, 1}, {128, 34200, 7, 1}, {128, 34200, 11, 1}, {128, 34200, 11, 5}, {128, 34200, 3, 3},
        {256, 5700, 3, 1}, {256, 5700, 7, 1}, {256, 5700, 11, 1}, {256, 5700, 7, 5}};
    std::mt19937 g(1);
    std::uniform_real_distribution<float> u(-1, 1);
    for (const S& s : shapes) {
        const int pad = (s.k - 1) * s.d / 2, rows = s.T + 2 * pad;
        std::vector<float> A((size_t)rows * s.C), W((size_t)s.C * s.C * s.k), bias(s.C);
        for (auto& x : A) x = u(g);
        for (auto& x : W) x = u(g) * 0.05f;
        for (auto& x : bias) x = u(g);
        float* Bp = pack_merged_weights_f32(W.data(), s.C, s.C, s.k);
        std::vector<float> C1((size_t)s.T * s.C), C2((size_t)s.T * s.C);
        const double flop = 2.0 * s.T * s.C * s.C * s.k;
        auto best = [&](auto fn) { double b = 1e9; for (int r = 0; r < 4; ++r) { double t0 = now(); fn(); b = std::min(b, now() - t0); } return b; };
        double t_ref = best([&] { conv1d_kfused_sgemm_f32(A.data(), Bp, bias.data(), C1.data(), false, s.T, s.C, s.C, s.k, s.d, false, nullptr); });
        double t_new = best([&] { kfused_6x16(A.data(), Bp, bias.data(), C2.data(), s.T, s.C, s.C, s.k, s.d); });
        std::vector<float> C3((size_t)s.T * s.C);
        kt_conv_6x16 = true;
        double t_int = best([&] { conv1d_kfused_sgemm_f32(A.data(), Bp, bias.data(), C3.data(), false, s.T, s.C, s.C, s.k, s.d, false, nullptr); });
        kt_conv_6x16 = false;
        const bool same_int = std::memcmp(C1.data(), C3.data(), C1.size() * sizeof(float)) == 0;
        const size_t full = (size_t)(s.T - s.T % 6) * s.C;
        const bool same = std::memcmp(C1.data(), C2.data(), full * sizeof(float)) == 0;
        printf("{\"C\":%d,\"T\":%d,\"k\":%d,\"d\":%d,\"ref_ms\":%.1f,\"ref_gflops\":%.1f,\"ref_eff\":%.3f,\"t6x16_ms\":%.1f,\"t6x16_gflops\":%.1f,\"bit_identical\":%s,\"integrated_ms\":%.1f,\"integrated_identical_all_rows\":%s}\n",
               s.C, s.T, s.k, s.d, t_ref * 1e3, flop / t_ref / 1e9, flop / t_ref / 1e9 / peak, t_new * 1e3, flop / t_new / 1e9, same ? "true" : "false", t_int * 1e3, same_int ? "true" : "false");
        delete[] Bp;
    }
    return 0;
}
