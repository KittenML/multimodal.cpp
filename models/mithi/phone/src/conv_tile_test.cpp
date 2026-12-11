// conv_tile_test.cpp - byte-identity check and micro-benchmark for the tts08 NEON kfused conv tilings on Mithi's
// decoder conv shapes. The tiling is chosen by KITTEN_NEON_CONV_TILE (read once per process), so identity is checked
// by running this program once per tiling and comparing the printed FNV-1a hashes (scripts compare them).
//
// usage: conv_tile_test --mode hash            (small M with row tails, every Mithi shape; prints one hash per shape)
//        conv_tile_test --mode bench [--threads N] [--cpus 6,7] [--reps 5]   (real M for a 7-s clip; GFLOP/s)
#include <omp.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "backend/cpu/ops_neon.hpp"
#include "bench_common.hpp"

struct Shape { const char* name; int M, C_in, C_out, k, d; };
// Mithi decoder conv shapes for a 7-s clip (T = 280 frames): decoder blocks at 2T, generator stage 1 at 20T (256 ch),
// stage 2 at 120T (128 ch); resblock kernels 3/7/11 with dilations 1/3/5, noise resblocks k7 (stage 1) / k11 (stage 2).
static const Shape kShapes[] = {
    {"dec_1090_1024_k3", 560, 1090, 1024, 3, 1}, {"dec_1024_1024_k3", 560, 1024, 1024, 3, 1},
    {"g1_256_k3_d1", 5600, 256, 256, 3, 1},       {"g1_256_k3_d5", 5600, 256, 256, 3, 5},
    {"g1_256_k7_d3", 5600, 256, 256, 7, 3},       {"g1_256_k11_d1", 5600, 256, 256, 11, 1},
    {"g1_256_k11_d5", 5600, 256, 256, 11, 5},     {"g2_128_k3_d3", 33600, 128, 128, 3, 3},
    {"g2_128_k7_d1", 33600, 128, 128, 7, 1},      {"g2_128_k7_d5", 33600, 128, 128, 7, 5},
    {"g2_128_k11_d1", 33600, 128, 128, 11, 1},    {"g2_128_k11_d3", 33600, 128, 128, 11, 3},
    {"post_128_22_k7", 33600, 128, 22, 7, 1},
};

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char** argv) {
    const std::string mode = mb::arg(argc, argv, "--mode", "hash");
    const std::string cpus = mb::pin_process(mb::arg(argc, argv, "--cpus"));
    const int threads = std::atoi(mb::arg(argc, argv, "--threads", "1").c_str());
    const int reps = std::atoi(mb::arg(argc, argv, "--reps", "5").c_str());
    omp_set_num_threads(threads);
    const char* tile = std::getenv("KITTEN_NEON_CONV_TILE");
    uint32_t seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f; };
    for (const Shape& s : kShapes) {
        const int M = mode == "hash" ? 61 : s.M;   // 61 = 7 full 8-row tiles + 5 tail rows
        const int Mp = M + (s.k - 1) * s.d;
        std::vector<float> A((size_t)Mp * s.C_in), W((size_t)s.C_out * s.k * s.C_in), bias(s.C_out), Cv((size_t)M * s.C_out);
        for (auto& v : A) v = rnd();
        for (auto& v : W) v = rnd() * 0.05f;
        for (auto& v : bias) v = rnd();
        float* B = pack_merged_weights_f32(W.data(), s.C_out, s.C_in, s.k);
        if (mode == "hash") {
            conv1d_kfused_sgemm_f32(A.data(), B, bias.data(), Cv.data(), false, M, s.C_in, s.C_out, s.k, s.d, false, nullptr);
            std::printf("{\"mode\":\"hash\",\"tile\":\"%s\",\"shape\":\"%s\",\"threads\":%d,\"fnv\":\"%016llx\"}\n",
                        tile ? tile : "8x8", s.name, threads, (unsigned long long)fnv(Cv.data(), Cv.size()));
        } else {
            conv1d_kfused_sgemm_f32(A.data(), B, bias.data(), Cv.data(), false, M, s.C_in, s.C_out, s.k, s.d, false, nullptr);
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                const double t0 = mb::now_s();
                conv1d_kfused_sgemm_f32(A.data(), B, bias.data(), Cv.data(), false, M, s.C_in, s.C_out, s.k, s.d, false, nullptr);
                best = std::min(best, mb::now_s() - t0);
            }
            const double gf = 2.0 * M * s.C_in * (double)s.C_out * s.k / 1e9;
            std::printf("{\"mode\":\"bench\",\"tile\":\"%s\",\"shape\":\"%s\",\"threads\":%d,\"cpus\":\"%s\",\"best_ms\":%.3f,"
                        "\"gflops\":%.1f,\"fnv\":\"%016llx\"}\n", tile ? tile : "8x8", s.name, threads, cpus.c_str(),
                        best * 1e3, gf / best, (unsigned long long)fnv(Cv.data(), Cv.size()));
        }
        std::fflush(stdout);
        free_packed_f32(B);
    }
    return 0;
}
