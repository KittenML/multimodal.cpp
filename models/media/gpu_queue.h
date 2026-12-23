#pragma once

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

}  // namespace vc::media
