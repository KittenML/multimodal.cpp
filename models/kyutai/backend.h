// Shared backend declarations for the kyutai plugin.
// One loader per compiled backend. <dir>/backend.cmake adds the backend's sources to mm_model_kyutai and defines
// MM_KYUTAI_HAS_<DIR>=1; the loader name and the lanes.json "backend" value are fixed here.
#pragma once

#include <memory>

#include "vc/model.h"

namespace vc::kyutai {

using LoadFn = Status (*)(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);
struct BackendEntry {
  const char* backend;  // lanes.json "backend"
  int32_t device_kind;  // mm_device_kind it serves (used when the lanes.json entry names no backend)
  LoadFn load;
};

#if defined(MM_KYUTAI_HAS_CPU)
Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/kyutai/cpu
#endif
#if defined(MM_KYUTAI_HAS_CUDA)
Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);  // models/kyutai/cuda
#endif
#if defined(MM_KYUTAI_HAS_HIP)
Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/kyutai/hip
#endif

inline constexpr BackendEntry kBackends[] = {
#if defined(MM_KYUTAI_HAS_CUDA)
    {"vck-cuda", MM_DEVICE_CUDA, &load_cuda},
#endif
#if defined(MM_KYUTAI_HAS_HIP)
    {"vck-hip", MM_DEVICE_HIP, &load_hip},
#endif
#if defined(MM_KYUTAI_HAS_CPU)
    {"cpu-avx2", MM_DEVICE_CPU, &load_cpu},
#endif
    {nullptr, 0, nullptr}};

}  // namespace vc::kyutai
