// Shared backend declarations for the turbo plugin.
// One loader per compiled backend. <dir>/backend.cmake adds the backend's sources to mm_model_turbo and defines
// MM_TURBO_HAS_<DIR>=1; the loader name and the lanes.json "backend" value are fixed here.
#pragma once

#include <memory>

#include "vc/model.h"

namespace vc::turbo {

using LoadFn = Status (*)(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);
struct BackendEntry {
  const char* backend;  // lanes.json "backend"
  int32_t device_kind;  // mm_device_kind it serves (used when the lanes.json entry names no backend)
  LoadFn load;
};

#if defined(MM_TURBO_HAS_CPU)
Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/turbo/cpu
#endif
#if defined(MM_TURBO_HAS_CUDA)
Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);  // models/turbo/cuda
#endif
#if defined(MM_TURBO_HAS_HIP)
Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/turbo/hip
#endif

inline constexpr BackendEntry kBackends[] = {
#if defined(MM_TURBO_HAS_CUDA)
    {"vck-cuda", MM_DEVICE_CUDA, &load_cuda},
#endif
#if defined(MM_TURBO_HAS_HIP)
    {"vck-hip", MM_DEVICE_HIP, &load_hip},
#endif
#if defined(MM_TURBO_HAS_CPU)
#if defined(__aarch64__)
    {"turbo-arm64", MM_DEVICE_CPU, &load_cpu},
#else
    {"cpu-avx2", MM_DEVICE_CPU, &load_cpu},
#endif
#endif
    {nullptr, 0, nullptr}};

}  // namespace vc::turbo
