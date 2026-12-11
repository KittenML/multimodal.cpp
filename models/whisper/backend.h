// Shared backend declarations for the whisper plugin.
// One loader per compiled backend. <dir>/backend.cmake adds the backend's sources to mm_model_whisper and defines
// MM_WHISPER_HAS_<DIR>=1; the loader name and the lanes.json "backend" value are fixed here.
#pragma once

#include <memory>

#include "vc/model.h"

namespace vc::whisper {

using LoadFn = Status (*)(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);
struct BackendEntry {
  const char* backend;  // lanes.json "backend"
  int32_t device_kind;  // mm_device_kind it serves (used when the lanes.json entry names no backend)
  LoadFn load;
};

#if defined(MM_WHISPER_HAS_CPU)
Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/whisper/cpu
#endif
#if defined(MM_WHISPER_HAS_CUDA)
Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);  // models/whisper/cuda
#endif
#if defined(MM_WHISPER_HAS_HIP)
Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);   // models/whisper/hip
#endif

#if defined(MM_WHISPER_HAS_GGML)
Status load_ggml(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out);
#endif

inline constexpr BackendEntry kBackends[] = {
#if defined(MM_WHISPER_HAS_GGML)
    {"whisper-cpp-cpu", MM_DEVICE_CPU, &load_ggml},
#endif
#if defined(MM_WHISPER_HAS_GGML_METAL)
    {"whisper-cpp-metal", MM_DEVICE_METAL, &load_ggml},
#endif
#if defined(MM_WHISPER_HAS_GGML_CUDA)
    {"whisper-cpp-cuda", MM_DEVICE_CUDA, &load_ggml},
#endif
#if defined(MM_WHISPER_HAS_GGML_HIP)
    {"whisper-cpp-hip", MM_DEVICE_HIP, &load_ggml},
#endif
#if defined(MM_WHISPER_HAS_GGML_VULKAN)
    {"whisper-cpp-vulkan", MM_DEVICE_VULKAN, &load_ggml},
#endif
#if defined(MM_WHISPER_HAS_CUDA)
    {"vck-cuda", MM_DEVICE_CUDA, &load_cuda},
#endif
#if defined(MM_WHISPER_HAS_HIP)
    {"vck-hip", MM_DEVICE_HIP, &load_hip},
#endif
#if defined(MM_WHISPER_HAS_CPU)
    {"cpu-avx2", MM_DEVICE_CPU, &load_cpu},
#endif
    {nullptr, 0, nullptr}};

}  // namespace vc::whisper
