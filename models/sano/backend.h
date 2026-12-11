// Shared backend declarations for the sano plugin.
// One loader per compiled backend. <dir>/backend.cmake adds the backend's sources to mm_model_sano and defines
// MM_SANO_HAS_<DIR>=1; the loader name and the lanes.json "backend" value are fixed here.
#pragma once

#include <memory>

#include "vc/model.h"

namespace vc::sano {

using LoadFn = Status (*)(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);
struct BackendEntry {
  const char* backend;  // lanes.json "backend"
  int32_t device_kind;  // mm_device_kind it serves (used when the lanes.json entry names no backend)
  LoadFn load;
};

#if defined(MM_SANO_HAS_CPU)
Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/sano/cpu  (sano-cpu)
#endif
#if defined(MM_SANO_HAS_CUDA)
Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);  // models/sano/cuda (sano-cuda)
#endif
#if defined(MM_SANO_HAS_HIP)
Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/sano/hip  (sano-hip)
#endif
#if defined(MM_SANO_HAS_ARM)
Status load_arm(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/sano/arm  (sano-phone)
#endif

inline constexpr BackendEntry kBackends[] = {
#if defined(MM_SANO_HAS_CUDA)
    {"cuda-sano", MM_DEVICE_CUDA, &load_cuda},
#endif
#if defined(MM_SANO_HAS_HIP)
    {"hip-sano", MM_DEVICE_HIP, &load_hip},
#endif
#if defined(MM_SANO_HAS_ARM)
    {"arm-sano", MM_DEVICE_CPU, &load_arm},
#endif
#if defined(MM_SANO_HAS_CPU)
    {"cpu-sano", MM_DEVICE_CPU, &load_cpu},
#endif
    {nullptr, 0, nullptr}};

}  // namespace vc::sano
