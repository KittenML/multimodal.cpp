#pragma once

#include "registered_memory.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <memory>
#include <span>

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

struct Upload {
  const void* from;  // ggml_nbytes(to) bytes
  ggml_tensor* to;
};

// Queues copies to the card. On ROCm, tensors that lie in the same order and at the same distances on both sides go as one
// copy: each copy costs about 0.5 ms there under WSL2, so the 11 tensors of a text layer took 12.9 ms and take 8.5 ms as one.
inline void upload_async(ggml_backend* queue, std::span<const Upload> uploads) {
  constexpr ptrdiff_t kGap = 256;  // the most that alignment leaves between two tensors
  const bool join = is_rocm(ggml_backend_get_device(queue));
  for (size_t first = 0, next; first < uploads.size(); first = next) {
    const auto* from = static_cast<const char*>(uploads[first].from);
    auto* to = static_cast<char*>(uploads[first].to->data);
    size_t bytes = ggml_nbytes(uploads[first].to);
    for (next = first + 1; join && next < uploads.size(); ++next) {
      const auto distance = static_cast<char*>(uploads[next].to->data) - to;
      if (distance < ptrdiff_t(bytes) || distance > ptrdiff_t(bytes) + kGap || uploads[next].to->buffer != uploads[first].to->buffer ||
          static_cast<const char*>(uploads[next].from) - from != distance)
        break;
      bytes = size_t(distance) + ggml_nbytes(uploads[next].to);
    }
    ggml_tensor whole{};
    whole.type = GGML_TYPE_I8;
    whole.buffer = uploads[first].to->buffer;
    whole.data = to;
    whole.ne[0] = int64_t(bytes), whole.ne[1] = whole.ne[2] = whole.ne[3] = 1;
    whole.nb[0] = 1, whole.nb[1] = whole.nb[2] = whole.nb[3] = bytes;
    ggml_backend_tensor_set_async(queue, &whole, from, 0, bytes);
  }
}

}  // namespace vc::media
