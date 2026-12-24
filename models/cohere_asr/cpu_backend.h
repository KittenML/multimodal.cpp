#pragma once

#include <ggml-backend.h>

#ifdef MM_COHERE_GGML_DISPATCH
#ifdef _WIN32
#include <filesystem>
#include <mutex>

#include "vc/windows_process.h"
#else
#include "vc/ggml_backends.h"
#endif
#endif

namespace mm_cohere_asr {

inline void load_backends() {
#ifdef MM_COHERE_GGML_DISPATCH
#ifdef _WIN32
  static std::once_flag initialized;
  std::call_once(initialized, [] {
    const auto executable = vc::win::executable_path();
    if (executable.empty()) return;
    const auto directory = executable.parent_path().u8string();
    ggml_backend_load_all_from_path(reinterpret_cast<const char*>(directory.c_str()));
  });
#else
  vc::load_ggml_backends();
#endif
#endif
}

inline ggml_backend_t init_cpu_backend() {
  load_backends();
  return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

}  // namespace mm_cohere_asr
