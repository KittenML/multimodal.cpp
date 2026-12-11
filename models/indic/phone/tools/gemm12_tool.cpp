// gemm12_tool: (1) check: the lane 8x12 GEMM vs the core scalar spec vc::cpu::gemm_ref, bit for bit, over shapes,
// epilogues and thread counts; (2) bench: GFLOP/s for one shape (S0 tier, attribution only).
//   gemm12_tool check
//   gemm12_tool bench m n k threads cpus [kc nc]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gemm12.h"

using namespace vc::cpu;
static float hval(uint64_t i, uint32_t seed) {
  const uint32_t v = uint32_t(i * 2654435761u + seed * 40503u);
  const uint32_t h = (v ^ (v >> 15)) * 2246822519u;
  return float((h ^ (h >> 13)) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}
static std::vector<float> make(size_t n, uint32_t s) { std::vector<float> v(n); for (size_t i = 0; i < n; ++i) v[i] = hval(i, s); return v; }

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  if (mode == "check") {
    long bad = 0, total = 0;
    const int shapes[][3] = {{1, 12, 7}, {7, 13, 9}, {8, 12, 512}, {37, 200, 300}, {148, 1024, 1024}, {150, 257, 1024},
                             {61, 3072, 1024}, {20, 128, 600}, {33, 1024, 4096}, {300, 256, 9}};
    for (auto& sh : shapes)
      for (int th : {1, 3, 8})
        for (int epk = 0; epk < 4; ++epk)
          for (int nk = 0; nk < 2; ++nk) {
            const int M = sh[0], N = sh[1], K = sh[2];
            auto A = make(size_t(M) * K, 1), B = make(size_t(K) * N, 2), bias = make(N, 3), res = make(size_t(M) * N, 4);
            Epilogue ep;
            if (epk & 1) ep.bias = bias.data();
            if (epk & 2) { ep.residual = res.data(); ep.ld_residual = N; }
            if (epk == 3) ep.act = Act::kRelu;
            std::vector<float> Bt(B.size());  // [N][K] copy for the nk packing
            for (int k = 0; k < K; ++k) for (int n = 0; n < N; ++n) Bt[size_t(n) * K + k] = B[size_t(k) * N + n];
            vc::platform::PoolOptions po; po.n_threads = th; po.pin_caller = false; po.placement = vc::platform::Placement::kNone;
            vc::platform::ThreadPool pool(po);
            auto pb = nk ? indic_phone::k12::pack_b(Bt.data(), K, N, K, true) : indic_phone::k12::pack_b(B.data(), K, N, N, false);
            std::vector<float> C(size_t(M) * N, -7.f), R(size_t(M) * N, -9.f);
            indic_phone::k12::Tuning tn; tn.kc = (K > 64 && (th == 3)) ? 64 : 0;  // exercise KC blocking
            indic_phone::k12::gemm(A.data(), K, pb, C.data(), N, M, ep, &pool, tn);
            gemm_ref(A.data(), K, B.data(), N, R.data(), N, M, N, K, ep);
            long b = 0;
            for (size_t i = 0; i < C.size(); ++i) b += std::memcmp(&C[i], &R[i], 4) != 0;
            total += 1; bad += b != 0;
            if (b) std::printf("MISMATCH m%d n%d k%d th%d ep%d nk%d: %ld elems\n", M, N, K, th, epk, nk, b);
          }
    std::printf("{\"check\":\"gemm12_vs_gemm_ref\",\"cases\":%ld,\"mismatching_cases\":%ld}\n", total, bad);
    return bad ? 1 : 0;
  }
  const int M = std::atoi(argv[2]), N = std::atoi(argv[3]), K = std::atoi(argv[4]), th = std::atoi(argv[5]);
  vc::platform::PoolOptions po; po.n_threads = th; po.cpus = vc::platform::parse_cpu_list(argc > 6 ? argv[6] : "");
  if ((int)po.cpus.size() > th) po.cpus.resize(th);
  if (po.cpus.empty()) po.placement = vc::platform::Placement::kNone;
  vc::platform::ThreadPool pool(po);
  indic_phone::k12::Tuning tn; tn.kc = argc > 7 ? std::atoi(argv[7]) : 0; tn.nc = argc > 8 ? std::atoi(argv[8]) : 0;
  auto A = make(size_t(M) * K, 1), B = make(size_t(K) * N, 2);
  auto pb = indic_phone::k12::pack_b(B.data(), K, N, N, false);
  std::vector<float> C(size_t(M) * N);
  Epilogue ep;
  using Cl = std::chrono::steady_clock;
  for (int i = 0; i < 5; ++i) indic_phone::k12::gemm(A.data(), K, pb, C.data(), N, M, ep, &pool, tn);
  std::vector<double> ms;
  auto t0 = Cl::now();
  while (std::chrono::duration<double>(Cl::now() - t0).count() < 2.0 || ms.size() < 10) {
    auto a = Cl::now();
    indic_phone::k12::gemm(A.data(), K, pb, C.data(), N, M, ep, &pool, tn);
    ms.push_back(std::chrono::duration<double, std::milli>(Cl::now() - a).count());
  }
  std::sort(ms.begin(), ms.end());
  const double med = ms[ms.size() / 2];
  std::printf("{\"arm\":\"k12\",\"op\":\"gemm\",\"m\":%d,\"n\":%d,\"k\":%d,\"threads\":%d,\"kc\":%d,\"nc\":%d,\"median_ms\":%.4f,\"gflops\":%.2f,\"iters\":%zu}\n",
              M, N, K, th, tn.kc, tn.nc, med, 2.0 * M * N * K / (med * 1e6), ms.size());
  return 0;
}
