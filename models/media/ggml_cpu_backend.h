#pragma once

#include <ggml-backend.h>

#include <stdexcept>

namespace vc::media {

// Once per process: ggml looks through all of its backend files again at every call, for some 25 ms.
inline void load_backends() {
  [[maybe_unused]] static const bool loaded = (ggml_backend_load_all(), true);
}

inline bool is_cpu_backend(ggml_backend_t backend) {
  return ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

inline ggml_backend_reg_t cpu_registry(ggml_backend_t backend) {
  return ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
}

inline void set_cpu_threads(ggml_backend_t backend, int threads) {
  const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
      ggml_backend_reg_get_proc_address(cpu_registry(backend), "ggml_backend_set_n_threads"));
  if (!set_threads) throw std::runtime_error("ggml CPU backend does not expose thread configuration");
  set_threads(backend, threads);
}

inline ggml_backend_set_abort_callback_t cpu_abort_callback(ggml_backend_t backend) {
  const auto set_abort = reinterpret_cast<ggml_backend_set_abort_callback_t>(
      ggml_backend_reg_get_proc_address(cpu_registry(backend), "ggml_backend_set_abort_callback"));
  if (!set_abort) throw std::runtime_error("ggml CPU backend does not expose an abort callback");
  return set_abort;
}

}  // namespace vc::media
