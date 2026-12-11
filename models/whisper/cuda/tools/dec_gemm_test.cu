// S0 test of decode_gemm.cu: (1) bit-identity of a row across tilings and row counts (batch invariance), (2) time per
// GEMM vs cuBLASLt's default heuristic, for the Whisper decoder shapes. Build: see build.sh (dec_gemm_test target).
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int vcw_dec_gemm(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, int ldd, int cfg, cudaStream_t st);

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %s\n", cudaGetErrorString(e), #x); return 1; } } while (0)

static float lt_ms(cublasLtHandle_t lt, const half* X, const half* W, const half* bias, half* D, int M, int N, int K, int ldd, void* ws, size_t wsb, int iters) {
  cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (bias) { cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)); }
  cublasLtMatrixLayout_t la, lb, lc;
  cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, K, N, K); cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K); cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, ldd);
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
  cublasLtMatmulHeuristicResult_t res[8]; int n = 0;
  cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 8, res, &n);
  float one = 1.f, zero = 0.f, best = 1e30f;
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  for (int c = 0; c < n; c++) {
    if (cublasLtMatmul(lt, op, &one, W, la, X, lb, &zero, D, lc, D, lc, &res[c].algo, ws, wsb, 0) != CUBLAS_STATUS_SUCCESS) continue;
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) cublasLtMatmul(lt, op, &one, W, la, X, lb, &zero, D, lc, D, lc, &res[c].algo, ws, wsb, 0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms / iters < best) best = ms / iters;
  }
  return best;
}

int main() {
  struct Shape { const char* name; int N, K; bool bias; int ldd; };
  const Shape shapes[] = {{"qkv", 3840, 1280, true, 3840}, {"out", 1280, 1280, true, 1280}, {"fc1", 5120, 1280, true, 5120},
                          {"fc2", 1280, 5120, true, 1280}, {"logits", 51866, 1280, false, 51872}};
  const int Ms[] = {5, 10, 20, 40, 80, 160, 320};
  const int MMAX = 320;
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  void* ws; size_t wsb = 32u << 20; CK(cudaMalloc(&ws, wsb));
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  for (const Shape& s : shapes) {
    std::vector<half> hx((size_t)MMAX * s.K), hw((size_t)s.N * s.K), hb(s.N);
    for (auto& v : hx) v = __float2half(nd(rng));
    for (auto& v : hw) v = __float2half(nd(rng) * 0.03f);
    for (auto& v : hb) v = __float2half(nd(rng) * 0.1f);
    half *X, *W, *B, *D, *D2;
    CK(cudaMalloc(&X, hx.size() * 2)); CK(cudaMalloc(&W, hw.size() * 2)); CK(cudaMalloc(&B, hb.size() * 2));
    CK(cudaMalloc(&D, (size_t)MMAX * s.ldd * 2)); CK(cudaMalloc(&D2, (size_t)MMAX * s.ldd * 2));
    CK(cudaMemcpy(X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(W, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(B, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    // invariance: the first 5 rows computed with every tiling and inside every M must be identical
    std::vector<uint16_t> ref((size_t)5 * s.ldd), got((size_t)5 * s.ldd);
    int rc = vcw_dec_gemm(X, W, s.bias ? B : nullptr, D, 5, s.N, s.K, s.ldd, 0, 0);
    if (rc) { printf("%s: rc %d\n", s.name, rc); return 1; }
    CK(cudaMemcpy(ref.data(), D, ref.size() * 2, cudaMemcpyDeviceToHost));
    int same = 0, total = 0;
    for (int M : Ms) for (int cfg = 0; cfg < 4; cfg++) {
      CK(cudaMemset(D2, 0, (size_t)MMAX * s.ldd * 2));
      if (vcw_dec_gemm(X, W, s.bias ? B : nullptr, D2, M, s.N, s.K, s.ldd, cfg, 0)) { printf("%s cfg %d M %d failed\n", s.name, cfg, M); return 1; }
      CK(cudaMemcpy(got.data(), D2, got.size() * 2, cudaMemcpyDeviceToHost));
      bool eq = true;
      for (int r = 0; r < 5 && eq; r++) eq = !memcmp(&ref[(size_t)r * s.ldd], &got[(size_t)r * s.ldd], (size_t)s.N * 2);
      same += eq; total++;
    }
    if (same != total) bad++;
    printf("%-6s invariance %d/%d\n", s.name, same, total);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int M : Ms) {
      float best_ours = 1e30f, auto_ms = 0.f; int best_cfg = -1;
      for (int cfg = -1; cfg < 4; cfg++) {
        vcw_dec_gemm(X, W, s.bias ? B : nullptr, D, M, s.N, s.K, s.ldd, cfg, 0);
        cudaEventRecord(e0);
        for (int i = 0; i < 50; i++) vcw_dec_gemm(X, W, s.bias ? B : nullptr, D, M, s.N, s.K, s.ldd, cfg, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= 50;
        if (cfg == -1) { auto_ms = ms; printf("  M=%3d auto %.4f ms", M, ms); }
        if (cfg >= 0 && ms < best_ours) { best_ours = ms; best_cfg = cfg; }
      }
      float lt_best = lt_ms(lt, X, W, s.bias ? B : nullptr, D, M, s.N, s.K, s.ldd, ws, wsb, 50);
      double bytes = (double)s.N * s.K * 2;
      printf(" | best cfg %d %.4f ms | cuBLASLt best heuristic %.4f ms | weights %.1f MB -> auto %.0f GB/s\n", best_cfg, best_ours,
             lt_best, bytes / 1e6, bytes / (auto_ms * 1e-3) / 1e9);
    }
    cudaFree(X); cudaFree(W); cudaFree(B); cudaFree(D); cudaFree(D2);
  }
  printf(bad ? "DEC_GEMM_TEST FAIL\n" : "DEC_GEMM_TEST PASS\n");
  return bad;
}
