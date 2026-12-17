#pragma once

#include <ggml-backend.h>

#ifdef MM_COHERE_GGML_DISPATCH
#include <filesystem>
#include <mutex>
#ifdef _WIN32
#include "vc/windows_process.h"
#endif
#endif

namespace mm_cohere_asr {

inline void load_backends() {
#ifdef MM_COHERE_GGML_DISPATCH
  static std::once_flag initialized;
  std::call_once(initialized, [] {
#ifdef _WIN32
    const auto executable = vc::win::executable_path();
    if (executable.empty()) return;
    const auto directory = executable.parent_path().u8string();
    ggml_backend_load_all_from_path(reinterpret_cast<const char*>(directory.c_str()));
#elif defined(__linux__)
    std::error_code error;
    const auto executable = std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) ggml_backend_load_all_from_path(executable.parent_path().c_str());
#else
    ggml_backend_load_all();
#endif
}

inline ggml_backend_t init_cpu_backend() {
  load_backends();
  });
#endif
  return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

}  // namespace mm_cohere_asr
