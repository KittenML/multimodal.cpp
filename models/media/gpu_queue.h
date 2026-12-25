#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstddef>
#include <memory>

namespace vc::media {

// GGML creates the CUDA or ROCm queue of a backend at its first use, and ends the process when a full card has no memory
// for it. This creates the queue now. False, and no queue, when the card is that full.
inline bool create_queue(ggml_backend* backend) {
  constexpr size_t kRoom = size_t(64) << 20;  // a card with 34 MiB left had no memory for a queue
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> room(
      ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), kRoom), &ggml_backend_buffer_free);
  if (!room) return false;
  room.reset();
  ggml_backend_synchronize(backend);
  return true;
}

// For a backend that computes: GGML makes its cuBLAS or rocBLAS handle at its first matrix product and ends the process
// the same way. One small product makes it now.
inline bool create_compute_queue(ggml_backend* backend) {
  if (!create_queue(backend)) return false;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
      ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}), &ggml_free);
  if (!context) return false;
  auto* left = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 64, 64);
  auto* right = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 64, 64);
  auto* graph = ggml_new_graph_custom(context.get(), 8, false);
  ggml_build_forward_expand(graph, ggml_mul_mat(context.get(), left, right));
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
      ggml_backend_alloc_ctx_tensors(context.get(), backend), &ggml_backend_buffer_free);
  return buffer && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
}

}  // namespace vc::media
