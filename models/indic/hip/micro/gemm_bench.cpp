// S0 micro-bench: vci::sgemm_nt tile configs vs rocBLAS SGEMM on the IndicConformer encoder shapes (FP32).
// Also checks correctness against rocBLAS and batch invariance (rows of an M=149 run vs the same rows inside M=2400).
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include "../../../../kernels/hip/indic/sgemm_nt.h"

using namespace vci;
#define C(x) do { auto e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s line %d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

template <int BM, int BN, int BK, int TM, int TN>
void launch(const float* X, const float* W, float* Y, int M, int N, int K, hipStream_t s) {
  dim3 g(N / BN, (M + BM - 1) / BM);
  hipLaunchKernelGGL((sgemm_nt<BM, BN, BK, TM, TN, EPI_NONE>), g, dim3((BM / TM) * (BN / TN)), 0, s, X, W, (const float*)nullptr, Y, M, N, K, N, K);
}

struct Cfg { const char* name; std::function<void(const float*, const float*, float*, int, int, int, hipStream_t)> f; int bn; };

int main() {
  rocblas_handle h; rocblas_create_handle(&h);
  hipStream_t s; C(hipStreamCreate(&s)); rocblas_set_stream(h, s);
  std::vector<Cfg> cfgs = {
      {"64x64x16_4x4", launch<64, 64, 16, 4, 4>, 64},
      {"32x64x16_2x4", launch<32, 64, 16, 2, 4>, 64},
      {"64x128x16_8x4", launch<64, 128, 16, 8, 4>, 128},
      {"128x64x16_8x4", launch<128, 64, 16, 8, 4>, 64},
      {"64x64x32_4x4", launch<64, 64, 32, 4, 4>, 64},
      {"32x128x16_4x4", launch<32, 128, 16, 4, 4>, 128},
      {"64x64x16_8x4_128t", launch<64, 64, 16, 8, 4>, 64},
      {"32x64x32_4x4_128t", launch<32, 64, 32, 4, 4>, 64},
      {"128x128x16_8x8", launch<128, 128, 16, 8, 8>, 128},
      {"64x64x16_8x8_64t", launch<64, 64, 16, 8, 8>, 64},
      {"64x128x16_8x8_128t", launch<64, 128, 16, 8, 8>, 128},
      {"128x64x16_8x8_128t", launch<128, 64, 16, 8, 8>, 64},
      {"64x64x32_8x4_128t", launch<64, 64, 32, 8, 4>, 64},
      {"32x64x16_4x4_128t", launch<32, 64, 16, 4, 4>, 64},
  };
  const int shapes[][2] = {{4096, 1024}, {1024, 4096}, {3072, 1024}, {1024, 1024}, {2048, 1024}};
  const char* names[] = {"ffn_up", "ffn_down", "qkv", "out/pw2", "pw1"};
  const int per_layer[] = {2, 2, 1, 2, 1};
  const int Ms[] = {97, 149, 196, 301, 600, 1200, 2400};
  const int Mmax = 2400, Kmax = 4096, Nmax = 4096;
  float *X, *W, *Y, *R;
  C(hipMalloc(&X, (size_t)Mmax * Kmax * 4)); C(hipMalloc(&W, (size_t)Nmax * Kmax * 4));
  C(hipMalloc(&Y, (size_t)Mmax * Nmax * 4)); C(hipMalloc(&R, (size_t)Mmax * Nmax * 4));
  {
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t)Mmax * Kmax), hw((size_t)Nmax * Kmax);
    for (auto& v : hx) v = nd(rng);
    for (auto& v : hw) v = nd(rng) * 0.03f;
    C(hipMemcpy(X, hx.data(), hx.size() * 4, hipMemcpyHostToDevice)); C(hipMemcpy(W, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
  }
  hipEvent_t e0, e1; C(hipEventCreate(&e0)); C(hipEventCreate(&e1));
  auto timeit = [&](std::function<void()> fn) {
    for (int i = 0; i < 3; ++i) fn();
    C(hipEventRecord(e0, s));
    for (int i = 0; i < 20; ++i) fn();
    C(hipEventRecord(e1, s)); C(hipEventSynchronize(e1));
    float ms; C(hipEventElapsedTime(&ms, e0, e1)); return ms / 20;
  };
  const float one = 1.f, zero = 0.f;
  printf("M,shape,rocblas_us,best_cfg,best_us,speedup,max_rel_err\n");
  for (int M : Ms) {
    double tot_rb = 0, tot_best = 0;
    for (int si = 0; si < 5; ++si) {
      const int N = shapes[si][0], K = shapes[si][1];
      float trb = timeit([&] { rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, K, X, K, &zero, R, N); });
      float best = 1e9; const char* bname = "";
      std::vector<float> ref((size_t)M * N), out((size_t)M * N);
      C(hipMemcpy(ref.data(), R, ref.size() * 4, hipMemcpyDeviceToHost));
      float worst_err = 0;
      for (auto& c : cfgs) {
        if (N % c.bn) continue;
        float t = timeit([&] { c.f(X, W, Y, M, N, K, s); });
        C(hipMemcpy(out.data(), Y, out.size() * 4, hipMemcpyDeviceToHost));
        float err = 0, mx = 0;
        for (size_t i = 0; i < out.size(); ++i) { err = fmaxf(err, fabsf(out[i] - ref[i])); mx = fmaxf(mx, fabsf(ref[i])); }
        worst_err = fmaxf(worst_err, err / mx);
        if (t < best) { best = t; bname = c.name; }
      }
      printf("%d,%s,%.1f,%s,%.1f,%.2f,%.2e\n", M, names[si], trb * 1000, bname, best * 1000, trb / best, worst_err);
      tot_rb += trb * per_layer[si] * 24; tot_best += best * per_layer[si] * 24;
    }
    printf("M=%d encoder GEMM total: rocblas %.2f ms, best sgemm_nt %.2f ms (%.2fx)\n", M, tot_rb, tot_best, tot_rb / tot_best);
  }
  // split-K at small M for the N=1024 shapes (partials only; the sum is fused into res_ln in the engine)
  for (int M : {97, 149, 196, 301, 600}) {
    for (int si : {1, 3}) {
      const int N = shapes[si][0], K = shapes[si][1];
      float trb = timeit([&] { rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, K, X, K, &zero, R, N); });
      printf("splitK M=%d %s rocblas %.1f us:", M, names[si], trb * 1000);
      for (int sp : {1, 2, 4, 8}) {
        if (K % (16 * sp)) continue;
        float t = timeit([&] {
          dim3 g(N / 64, (M + 63) / 64, sp);
          hipLaunchKernelGGL((sgemm_nt<64, 64, 16, 4, 4, EPI_NONE>), g, dim3(256), 0, s, X, W, (const float*)nullptr, Y, M, N, K / sp, N, K);
        });
        float t2 = timeit([&] {
          dim3 g(N / 64, (M + 31) / 32, sp);
          hipLaunchKernelGGL((sgemm_nt<32, 64, 16, 2, 4, EPI_NONE>), g, dim3(256), 0, s, X, W, (const float*)nullptr, Y, M, N, K / sp, N, K);
        });
        printf("  S%d %.1f/%.1f", sp, t * 1000, t2 * 1000);
      }
      printf("\n");
    }
  }
  // batch invariance: rows 0..148 computed alone (M=149) vs inside M=2400, every config, bitwise
  {
    const int N = 4096, K = 1024;
    std::vector<float> a((size_t)149 * N), b((size_t)149 * N), c0((size_t)149 * N);
    bool all_same = true;
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
      auto& c = cfgs[ci];
      c.f(X, W, Y, 149, N, K, s); C(hipStreamSynchronize(s)); C(hipMemcpy(a.data(), Y, a.size() * 4, hipMemcpyDeviceToHost));
      c.f(X, W, Y, 2400, N, K, s); C(hipStreamSynchronize(s)); C(hipMemcpy(b.data(), Y, b.size() * 4, hipMemcpyDeviceToHost));
      if (ci == 0) c0 = a;
      const bool same_m = memcmp(a.data(), b.data(), a.size() * 4) == 0, same_cfg = memcmp(a.data(), c0.data(), a.size() * 4) == 0;
      all_same &= same_m && same_cfg;
      printf("invariance %s: M149==M2400 rows %s, ==cfg0 %s\n", c.name, same_m ? "BITWISE" : "DIFF", same_cfg ? "BITWISE" : "DIFF");
    }
    rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, N, 149, K, &one, W, K, X, K, &zero, R, N);
    C(hipStreamSynchronize(s)); C(hipMemcpy(a.data(), R, a.size() * 4, hipMemcpyDeviceToHost));
    rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, N, 2400, K, &one, W, K, X, K, &zero, R, N);
    C(hipStreamSynchronize(s)); C(hipMemcpy(b.data(), R, b.size() * 4, hipMemcpyDeviceToHost));
    printf("invariance rocblas: M149==M2400 rows %s\n", memcmp(a.data(), b.data(), a.size() * 4) == 0 ? "BITWISE" : "DIFF");
    printf("sgemm_nt all configs batch- and tile-invariant: %s\n", all_same ? "YES" : "NO");
  }
  return 0;
}
