// The CUDA names that ltx25_dit uses, on HIP. ggml's own header maps most of them.
#pragma once
#include "ggml-cuda/vendors/hip.h"
#include <hip/hip_fp16.h>
#include <type_traits>
#define GGML_COMMON_DECL_C
#include <ggml.h>
#include "ggml-common.h"
#define cudaHostAlloc hipHostMalloc
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaStreamCreate hipStreamCreate
#define cudaEventBlockingSync hipEventBlockingSync
#define cublasGetStatusString hipblasStatusToString
struct XStage;  // the inputs and tiles of the CUDA kernels
struct KStage;
