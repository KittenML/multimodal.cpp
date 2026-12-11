// Shared backend declarations for the indic plugin.
// One loader per compiled backend. <dir>/backend.cmake adds the backend's sources to mm_model_indic and defines
// MM_INDIC_HAS_<DIR>=1; the loader name and the lanes.json "backend" value are fixed here.
#pragma once

#include <memory>

#include "vc/model.h"

namespace vc::indic {

using LoadFn = Status (*)(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);
struct BackendEntry {
  const char* backend;  // lanes.json "backend"
  int32_t device_kind;  // mm_device_kind it serves (used when the lanes.json entry names no backend)
  LoadFn load;
};

#if defined(MM_INDIC_HAS_CPU)
Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);    // models/indic/cpu   (indic-cpu)
#endif
#if defined(MM_INDIC_HAS_CUDA)
Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/indic/cuda  (indic-cuda)
#endif
#if defined(MM_INDIC_HAS_HIP)
Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);    // models/indic/hip   (indic-hip)
#endif
#if defined(MM_INDIC_HAS_PHONE)
Status load_phone(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);  // models/indic/phone (indic-phone)
#endif
#if defined(MM_INDIC_HAS_GGML)
Status load_ggml(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/indic/ggml (one GGUF, any GGML device)
#endif

inline constexpr BackendEntry kBackends[] = {
#if defined(MM_INDIC_HAS_GGML)
    {"ggml", MM_DEVICE_AUTO, &load_ggml},  // named in lanes.json; serves CPU, CUDA, HIP and Metal devices
#endif
#if defined(MM_INDIC_HAS_CUDA)
    {"vck-cuda", MM_DEVICE_CUDA, &load_cuda},
#endif
#if defined(MM_INDIC_HAS_HIP)
    {"vck-hip", MM_DEVICE_HIP, &load_hip},
#endif
#if defined(MM_INDIC_HAS_PHONE)
    {"vcn-arm64", MM_DEVICE_CPU, &load_phone},
#endif
#if defined(MM_INDIC_HAS_CPU)
    {"ort-cpu", MM_DEVICE_CPU, &load_cpu},
#endif
    {nullptr, 0, nullptr}};

}  // namespace vc::indic
