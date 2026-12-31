#pragma once

#include <ggml-backend.h>

#include <functional>
#include <initializer_list>
#include <utility>
#include <vector>

namespace vc::media {

// While this object lives, a graph on one of these backends stops soon after check_cancel throws, and its compute call returns
// GGML_STATUS_ABORTED. One denoising step of a large picture can take minutes, and the next request waits for it.
// A backend that has no abort callback (CUDA, HIP) finishes its graph.
class GraphCancellation {
 public:
  GraphCancellation(std::initializer_list<ggml_backend_t> backends, std::function<void()> check_cancel)
      : check_cancel_(std::move(check_cancel)) {
    if (!check_cancel_) return;
    for (auto* backend : backends) {
      if (const auto set_abort = abort_setter(backend)) {
        set_abort(backend, abort, this);
        backends_.push_back(backend);
      }
    }
  }

  GraphCancellation(const GraphCancellation&) = delete;
  GraphCancellation& operator=(const GraphCancellation&) = delete;

  ~GraphCancellation() {
    for (auto* backend : backends_) abort_setter(backend)(backend, nullptr, nullptr);
  }

 private:
  static ggml_backend_set_abort_callback_t abort_setter(ggml_backend_t backend) {
    auto* registry = backend ? ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)) : nullptr;
    return registry ? reinterpret_cast<ggml_backend_set_abort_callback_t>(
                          ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_abort_callback"))
                    : nullptr;
  }

  static bool abort(void* data) noexcept {
    try {
      static_cast<const GraphCancellation*>(data)->check_cancel_();
      return false;
    } catch (...) {
      return true;
    }
  }

  std::function<void()> check_cancel_;
  std::vector<ggml_backend_t> backends_;
};

}  // namespace vc::media
