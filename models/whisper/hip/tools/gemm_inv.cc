// gemm_inv: S0 check for encoder batching. For each Whisper encoder GEMM shape (Y[M][N] = X[M][K] W[N][K]^T, fp16 in/out,
// fp32 accumulate, hipblasGemmEx default algo = the engine's linear()), compare rows [0, 1500) of the M = 3000 product
// (two stacked requests) with the M = 1500 product bitwise, and time both (ms per 1500 rows).
//   hipcc -O2 --offload-arch=gfx1100 gemm_inv.cc -lhipblas -o gemm_inv && ./gemm_inv
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { auto e = (x); if (e != 0) { std::printf("error %d at %s\n", (int)e, #x); return 1; } } while (0)

int main() {
  const int T = 1500;
  const int shapes[][2] = {{3840, 1280}, {1280, 1280}, {5120, 1280}, {1280, 5120}, {10240, 1280}, {1280, 3840}};
  const char* names[] = {"qkv", "o", "fc1", "fc2", "cross_kv", "conv2"};
  hipblasHandle_t h;
  CK(hipblasCreate(&h));
  hipStream_t st;
  CK(hipStreamCreate(&st));
  CK(hipblasSetStream(h, st));
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int si = 0; si < 6; ++si) {
    const int N = shapes[si][0], K = shapes[si][1];
    std::vector<__half> X((size_t)2 * T * K), W((size_t)N * K);
    for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = __float2half(nd(rng));
    for (size_t i = 0; i < (size_t)T * K; ++i) X[(size_t)T * K + i] = __float2half(nd(rng));  // second request differs
    for (auto& w : W) w = __float2half(nd(rng) * 0.03f);
    __half *dX, *dW, *dY1, *dY2;
    CK(hipMalloc(&dX, X.size() * 2)); CK(hipMalloc(&dW, W.size() * 2));
    CK(hipMalloc(&dY1, (size_t)T * N * 2)); CK(hipMalloc(&dY2, (size_t)2 * T * N * 2));
    CK(hipMemcpy(dX, X.data(), X.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dW, W.data(), W.size() * 2, hipMemcpyHostToDevice));
    const float a = 1.f, b = 0.f;
    auto gemm = [&](int M, __half* Y) {
      return hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, &a, dW, HIP_R_16F, K, dX, HIP_R_16F, K, &b, Y, HIP_R_16F, N,
                           HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    };
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    float ms1 = 0, ms2 = 0;
    for (int rep = 0; rep < 2; ++rep) {
      CK(gemm(T, dY1)); CK(gemm(2 * T, dY2));
      CK(hipEventRecord(e0, st));
      for (int i = 0; i < 20; ++i) CK(gemm(T, dY1));
      CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
      CK(hipEventElapsedTime(&ms1, e0, e1));
      CK(hipEventRecord(e0, st));
      for (int i = 0; i < 20; ++i) CK(gemm(2 * T, dY2));
      CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
      CK(hipEventElapsedTime(&ms2, e0, e1));
    }
    std::vector<__half> y1((size_t)T * N), y2((size_t)2 * T * N), y3((size_t)T * N);
    CK(hipMemcpy(y1.data(), dY1, y1.size() * 2, hipMemcpyDeviceToHost));
    CK(hipMemcpy(y2.data(), dY2, y2.size() * 2, hipMemcpyDeviceToHost));
    // second request alone (rows [1500, 3000) of the stacked product)
    CK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &a, dW, HIP_R_16F, K, dX + (size_t)T * K, HIP_R_16F, K, &b, dY1, HIP_R_16F, N,
                     HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    CK(hipMemcpy(y3.data(), dY1, y3.size() * 2, hipMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < y1.size(); ++i) diff += std::memcmp(&y1[i], &y2[i], 2) != 0;
    for (size_t i = 0; i < y3.size(); ++i) diff += std::memcmp(&y3[i], &y2[(size_t)T * N + i], 2) != 0;
    const double fl = 2.0 * T * N * K;
    std::printf("%-8s N=%5d K=%5d  M=1500 %.3f ms (%.1f TF/s)  M=3000 %.3f ms/1500 rows (%.1f TF/s)  both halves: differing elements %zu of %zu -> %s\n",
                names[si], N, K, ms1 / 20, fl / (ms1 / 20 * 1e9), ms2 / 40, fl / (ms2 / 40 * 1e9), diff, 2 * y1.size(),
                diff ? "NOT invariant" : "bitwise invariant");
    hipFree(dX); hipFree(dW); hipFree(dY1); hipFree(dY2);
  }
  return 0;
}
