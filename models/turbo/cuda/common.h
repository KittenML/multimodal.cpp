// Turbo CUDA engine: shared helpers (error checks, device buffers, library handles).
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace turbo {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#define TB_CUDA(x)                                                                                    \
  do {                                                                                                \
    cudaError_t e__ = (x);                                                                            \
    if (e__ != cudaSuccess)                                                                           \
      throw ::turbo::Error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " " #x ": " +     \
                           cudaGetErrorString(e__));                                                  \
  } while (0)
#define TB_CUBLAS(x)                                                                                  \
  do {                                                                                                \
    cublasStatus_t s__ = (x);                                                                         \
    if (s__ != CUBLAS_STATUS_SUCCESS)                                                                 \
      throw ::turbo::Error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " " #x " status " + \
                           std::to_string((int)s__));                                                 \
  } while (0)
#define TB_CUDNN(x)                                                                                   \
  do {                                                                                                \
    cudnnStatus_t s__ = (x);                                                                          \
    if (s__ != CUDNN_STATUS_SUCCESS)                                                                  \
      throw ::turbo::Error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " " #x ": " +     \
                           cudnnGetErrorString(s__));                                                 \
  } while (0)
#define TB_CHECK(c, msg)                                \
  do {                                                  \
    if (!(c)) throw ::turbo::Error(std::string(msg));   \
  } while (0)

// Growable device scratch buffer (never shrinks; reallocation only outside graph capture).
struct DBuf {
  float* p = nullptr;
  size_t n = 0;  // floats
  DBuf() = default;
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  ~DBuf() { if (p) cudaFree(p); }
  float* get(size_t need) {
    if (need > n) {
      if (p) TB_CUDA(cudaFree(p));
      p = nullptr;
      size_t m = need + need / 4 + 1024;
      TB_CUDA(cudaMalloc(&p, m * sizeof(float)));
      n = m;
    }
    return p;
  }
};

// One GPU execution context for a pipeline stage: stream + cuBLAS + cuDNN handles bound to it.
struct Gpu {
  cudaStream_t st = nullptr;
  cublasHandle_t blas = nullptr;
  cudnnHandle_t dnn = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  // priority: 0 = the device's lowest (default); higher values ask for a higher stream priority (clamped).
  void init(size_t workspace_bytes = 64u << 20, int priority = 0) {
    int least = 0, greatest = 0;
    TB_CUDA(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    int pr = least - priority;  // CUDA: numerically lower = higher priority
    if (pr < greatest) pr = greatest;
    TB_CUDA(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, pr));
    TB_CUBLAS(cublasCreate(&blas));
    TB_CUBLAS(cublasSetStream(blas, st));
    // X tier: plain fp32 FFMA GEMMs. No TF32 (the reference runs with NVIDIA_TF32_OVERRIDE=0).
    TB_CUBLAS(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
    TB_CUDNN(cudnnCreate(&dnn));
    TB_CUDNN(cudnnSetStream(dnn, st));
    ws_bytes = workspace_bytes;
    TB_CUDA(cudaMalloc(&ws, ws_bytes));
    TB_CUBLAS(cublasSetWorkspace(blas, ws, ws_bytes / 2));
  }
  void sync() { TB_CUDA(cudaStreamSynchronize(st)); }
  ~Gpu() {
    if (dnn) cudnnDestroy(dnn);
    if (blas) cublasDestroy(blas);
    if (ws) cudaFree(ws);
    if (st) cudaStreamDestroy(st);
  }
};

inline double now_s() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

}  // namespace turbo
