// Minimal GPU runtime shim (plan section 3.1 L0 "gpu_runtime.h" idea): the Kokoro HIP engine source also
// compiles with nvcc for CUDA (used for parity checks on an NVIDIA box and as a starting point for the CUDA lane).
#pragma once
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#define KK_BACKEND "hip"
typedef rocblas_handle kk_blas_t;
static inline const char* kk_blas_err(int s) { return rocblas_status_to_string((rocblas_status)s); }
static inline int kk_blas_create(kk_blas_t* h, hipStream_t s) {
  int r = rocblas_create_handle(h);
  if (r) return r;
  r = rocblas_set_stream(*h, s);
  if (r) return r;
  return rocblas_set_pointer_mode(*h, rocblas_pointer_mode_host);
}
static inline void kk_blas_destroy(kk_blas_t h) { rocblas_destroy_handle(h); }
// C (m x n, col-major, ldc) = op(A) * B + beta*C with op(A) = A^T, A col-major (k x m, lda)
static inline int kk_sgemm_tn(kk_blas_t h, int m, int n, int k, const float* A, int lda, const float* B, int ldb, float beta, float* C,
                              int ldc) {
  const float one = 1.f;
  return rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &one, A, lda, B, ldb, &beta, C, ldc);
}
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define KK_BACKEND "cuda"
#define hipError_t cudaError_t
#define hipSuccess cudaSuccess
#define hipGetErrorString cudaGetErrorString
#define hipMalloc cudaMalloc
#define hipHostMalloc(p, n) cudaMallocHost(p, n)
#define hipMemcpy cudaMemcpy
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemsetAsync cudaMemsetAsync
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipMemcpyToSymbol cudaMemcpyToSymbol
#define HIP_SYMBOL(x) x
#define hipStream_t cudaStream_t
#define hipStreamCreate cudaStreamCreate
#define hipStreamSynchronize cudaStreamSynchronize
#define hipEvent_t cudaEvent_t
#define hipEventCreate cudaEventCreate
#define hipEventRecord cudaEventRecord
#define hipEventSynchronize cudaEventSynchronize
#define hipEventElapsedTime cudaEventElapsedTime
#define hipSetDevice cudaSetDevice
#define hipFree cudaFree
#define hipHostFree cudaFreeHost
#define hipEventDestroy cudaEventDestroy
#define hipStreamDestroy cudaStreamDestroy
typedef cublasHandle_t kk_blas_t;
static inline const char* kk_blas_err(int s) { return cublasGetStatusString((cublasStatus_t)s); }
static inline void kk_blas_destroy(kk_blas_t h) { cublasDestroy(h); }
static inline int kk_blas_create(kk_blas_t* h, cudaStream_t s) {
  int r = cublasCreate(h);
  if (r) return r;
  r = cublasSetStream(*h, s);
  if (r) return r;
  r = cublasSetMathMode(*h, CUBLAS_PEDANTIC_MATH);  // strict fp32 (no TF32): X tier
  if (r) return r;
  return cublasSetPointerMode(*h, CUBLAS_POINTER_MODE_HOST);
}
static inline int kk_sgemm_tn(kk_blas_t h, int m, int n, int k, const float* A, int lda, const float* B, int ldb, float beta, float* C,
                              int ldc) {
  const float one = 1.f;
  return cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, A, lda, B, ldb, &beta, C, ldc);
}
#endif
