#pragma once

#include <ggml-backend.h>

#ifdef MM_COHERE_GGML_DISPATCH
#include <filesystem>
#include <mutex>
#endif

namespace mm_cohere_asr {

inline ggml_backend_t init_cpu_backend() {
#ifdef MM_COHERE_GGML_DISPATCH
  static std::once_flag initialized;
  std::call_once(initialized, [] {
    std::error_code error;
    const auto executable = std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) ggml_backend_load_all_from_path(executable.parent_path().c_str());
  });
#endif
  return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

}  // namespace mm_cohere_asr
