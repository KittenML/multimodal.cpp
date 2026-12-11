// vck portability layer: kernels are written against the CUDA runtime; a HIP build (VCK_HIP defined,
// compiled with hipcc) maps the handful of names vck uses. Kept separate from kt2n's gpu_runtime.h so
// vck has no dependency on kt2n internals; the mapping follows the same rules (full-warp masks only,
// cache-hint loads become plain loads ordered by __threadfence on AMD).
#pragma once

#if !defined(VCK_HIP)
#include <cuda_runtime.h>
#define VCK_LDCG(p) __ldcg(p)
#define VCK_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#define VCK_SYNCWARP() __syncwarp()
typedef cudaStream_t vck_stream_t;
#else
#include <hip/hip_runtime.h>
#define cudaStream_t hipStream_t
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetLastError hipGetLastError
#define cudaGetDevice hipGetDevice
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaMemsetAsync hipMemsetAsync
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define VCK_LDCG(p) (*(volatile const float*)(p))
#define VCK_SHFL_XOR(v, m) __shfl_xor((v), (m))
#define VCK_SYNCWARP() __builtin_amdgcn_wave_barrier()
typedef hipStream_t vck_stream_t;
#endif

// gfx11 HIP defaults to wave32; the warp-level code below assumes 32 lanes.
#define VCK_WARP 32
