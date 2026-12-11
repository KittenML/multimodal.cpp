// Encoder/decoder GEMM shapes: hipBLAS (rocBLAS) vs hipBLASLt (every heuristic algo), fp16 in/out, fp32 accumulate.
// usage: gemm_bench [iters]. Prints TFLOP/s and GB/s per shape and backend. Screen-tier micro-benchmark (S0).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { auto _e = (x); if ((int)_e != 0) { std::printf("error %d at %s:%d\n", (int)_e, __FILE__, __LINE__); std::exit(1); } } while (0)

struct Shape { const char* name; int M, N, K; };

int main(int argc, char** argv) {
    int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::vector<Shape> shapes = {
        {"enc_qkv", 1500, 3840, 1280}, {"enc_o", 1500, 1280, 1280}, {"enc_fc1", 1500, 5120, 1280}, {"enc_fc2", 1500, 1280, 5120},
        {"enc_qkv_b2", 3000, 3840, 1280}, {"enc_fc2_b2", 3000, 1280, 5120}, {"enc_conv2", 1500, 1280, 3840}, {"enc_ckv", 1500, 10240, 1280},
        {"dec_qkv_r20", 20, 3840, 1280}, {"dec_fc1_r20", 20, 5120, 1280}, {"dec_fc2_r20", 20, 1280, 5120}, {"dec_logits_r20", 20, 51866, 1280},
        {"dec_qkv_r80", 80, 3840, 1280}, {"dec_fc2_r80", 80, 1280, 5120}, {"dec_logits_r80", 80, 51866, 1280}};
    size_t maxA = 0, maxB = 0, maxC = 0;
    for (auto& s : shapes) { maxA = std::max(maxA, (size_t)s.N * s.K); maxB = std::max(maxB, (size_t)s.M * s.K); maxC = std::max(maxC, (size_t)s.M * s.N); }
    __half *A, *B, *C; float* bias;
    CK(hipMalloc(&A, maxA * 2)); CK(hipMalloc(&B, maxB * 2)); CK(hipMalloc(&C, maxC * 2)); CK(hipMalloc(&bias, 65536 * 4));
    {
        std::vector<__half> h(std::max(maxA, maxB));
        for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(((i * 2654435761u) % 2001) / 1000.0f - 1.0f);
        CK(hipMemcpy(A, h.data(), maxA * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(B, h.data(), maxB * 2, hipMemcpyHostToDevice));
        CK(hipMemset(bias, 0, 65536 * 4));
    }
    hipStream_t st; CK(hipStreamCreate(&st));
    hipblasHandle_t hb; CK(hipblasCreate(&hb)); CK(hipblasSetStream(hb, st));
    hipblasLtHandle_t lt; CK(hipblasLtCreate(&lt));
    void* ws; size_t wsb = 64 << 20; CK(hipMalloc(&ws, wsb));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const float one = 1.f, zero = 0.f;
    for (auto& s : shapes) {
        double flop = 2.0 * s.M * s.N * s.K, bytes = 2.0 * ((double)s.N * s.K + (double)s.M * s.K + (double)s.M * s.N);
        auto run_blas = [&]() {
            CK(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, s.N, s.M, s.K, &one, A, HIP_R_16F, s.K, B, HIP_R_16F, s.K, &zero, C, HIP_R_16F, s.N,
                             HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        };
        for (int i = 0; i < 5; ++i) run_blas();
        CK(hipEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) run_blas();
        CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ms /= iters;
        std::printf("%-16s M=%5d N=%5d K=%5d hipblas      %8.4f ms %7.1f TFLOP/s %7.1f GB/s\n", s.name, s.M, s.N, s.K, ms, flop / ms / 1e9, bytes / ms / 1e6);
        // hipBLASLt
        hipblasLtMatmulDesc_t op; CK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        CK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        hipblasLtMatrixLayout_t la, lb, lc;
        CK(hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, s.K, s.N, s.K));
        CK(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, s.K, s.M, s.K));
        CK(hipblasLtMatrixLayoutCreate(&lc, HIP_R_16F, s.N, s.M, s.N));
        hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
        CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)));
        hipblasLtMatmulHeuristicResult_t res[16]; int nres = 0;
        auto rc = hipblasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 16, res, &nres);
        if (rc != HIPBLAS_STATUS_SUCCESS || nres == 0) { std::printf("%-16s hipblaslt: no algorithm (status %d)\n", s.name, (int)rc); continue; }
        float best = 1e9; int bi = -1;
        for (int a = 0; a < nres; ++a) {
            auto run_lt = [&]() { return hipblasLtMatmul(lt, op, &one, A, la, B, lb, &zero, C, lc, C, lc, &res[a].algo, ws, wsb, st); };
            if (run_lt() != HIPBLAS_STATUS_SUCCESS) continue;
            for (int i = 0; i < 3; ++i) run_lt();
            CK(hipEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) run_lt();
            CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
            float m2; CK(hipEventElapsedTime(&m2, e0, e1)); m2 /= iters;
            if (m2 < best) { best = m2; bi = a; }
        }
        std::printf("%-16s M=%5d N=%5d K=%5d hipblaslt[%d/%d] %8.4f ms %7.1f TFLOP/s %7.1f GB/s\n", s.name, s.M, s.N, s.K, bi, nres, best,
                    flop / best / 1e9, bytes / best / 1e6);
        hipblasLtMatmulPreferenceDestroy(pref); hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb); hipblasLtMatrixLayoutDestroy(lc);
        hipblasLtMatmulDescDestroy(op);
    }
    return 0;
}
