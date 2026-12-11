// rocBLAS names used by s3gen.cu mapped to cuBLAS, for the CUDA dev/parity build only (the plugin ships for HIP).
#pragma once
#include <cublas_v2.h>
typedef cublasHandle_t rocblas_handle;
typedef cublasStatus_t rocblas_status;
typedef long long rocblas_stride;
#define rocblas_status_success CUBLAS_STATUS_SUCCESS
#define rocblas_operation_none CUBLAS_OP_N
#define rocblas_operation_transpose CUBLAS_OP_T
#define rocblas_atomics_not_allowed CUBLAS_ATOMICS_NOT_ALLOWED
inline const char* rocblas_status_to_string(cublasStatus_t s) { return cublasGetStatusString(s); }
inline cublasStatus_t rocblas_create_handle(cublasHandle_t* h) {
  cublasStatus_t s = cublasCreate(h);
  if (s == CUBLAS_STATUS_SUCCESS) cublasSetMathMode(*h, CUBLAS_PEDANTIC_MATH);  // no TF32
  return s;
}
#define rocblas_destroy_handle cublasDestroy
#define rocblas_set_stream cublasSetStream
#define rocblas_set_atomics_mode cublasSetAtomicsMode
#define rocblas_sgemm cublasSgemm
#define rocblas_sgemm_strided_batched cublasSgemmStridedBatched
