// vc/ggml_finish.h: whether work queued on a ggml backend was done.
#pragma once

#include <ggml-backend.h>

namespace vc {

// Waits for everything queued on the backend. False when some of it failed, once per failure: its results were never written.
// A Metal command buffer can fail after it was accepted (out of memory, for one), and ggml_backend_synchronize returns nothing.
// ggml_backend_graph_compute and ggml_backend_sched_graph_compute return such a failure themselves
// (tools/ggml_metal_report_failure.patch), so only the end of graphs submitted with _async needs this. Always true on a device
// that does not report failures.
inline bool ggml_finish(ggml_backend_t backend) {
  ggml_backend_synchronize(backend);
  auto* device = ggml_backend_get_device(backend);
  auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
  auto* take = registry ? ggml_backend_reg_get_proc_address(registry, "ggml_backend_take_failure") : nullptr;
  return !take || reinterpret_cast<ggml_status (*)(ggml_backend_t)>(take)(backend) == GGML_STATUS_SUCCESS;
}

}  // namespace vc
