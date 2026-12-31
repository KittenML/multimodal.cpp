#pragma once

#include "dit_ops.h"
#include "registered_memory.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <memory>

namespace vc::media {

// A graphics card of the Radeon RX 7000 or 9000 series with up to 24 GB. The memory-saving paths for AMD were measured on such
// cards only (RX 7900 XTX, RX 9070 XT): older and larger ones, and the graphics inside a processor, keep the paths they had.
inline bool is_recent_radeon(ggml_backend_dev_t device) {
  if (!is_rocm(device) || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) return false;
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(device, &free, &total);
  if (total > size_t(25) << 30) return false;  // a 24 GB card reports 24516 MiB
  // ggml runs the decoder's map operations (tools/image_ggml_hip_wmma.patch) on these generations only.
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  if (!context) return false;
  auto* map = ggml_new_tensor_3d(context.get(), GGML_TYPE_BF16, 128, 64, 64);
  return ggml_backend_dev_supports_op(
      device, dit_op(context.get(), "ggml_internal_map_stats", GGML_TYPE_F32, {2, 9, 32}, {map}, {dit_bits(1e-6f)}));
}

}  // namespace vc::media
