#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#define C10_CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("FA2: ") + cudaGetErrorString(e_)); } while (0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
namespace at { namespace cuda {
inline cudaDeviceProp* getCurrentDeviceProperties() {
  static cudaDeviceProp p; static int dev = -1; int d = 0; cudaGetDevice(&d);
  if (d != dev) { cudaGetDeviceProperties(&p, d); dev = d; }
  return &p;
}
}}  // namespace at::cuda
