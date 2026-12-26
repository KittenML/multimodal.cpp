#pragma once

#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>

namespace vc::media {

// A MiniMax-H3 block in a few kernels of the CUDA backend that tools/ggml_cuda_f16_sums.patch builds. The declarations are
// the patch's (src/ggml-cuda/mmh.cuh). Matrices are BF16, Q8_0 or F16, or BF16 in the packed form of packed_weights.h: I8 rows.
struct GpuBlock {
  const ggml_tensor *attention_norm, *query, *key, *value, *query_norm, *key_norm, *output, *feed_forward_norm, *up, *down;
  ggml_tensor* hidden = nullptr;  // changed in place
  const ggml_tensor *modulation = nullptr, *index = nullptr, *cosine = nullptr, *sine = nullptr;
  ggml_tensor* scratch = nullptr;
  float eps = 1e-5f;
};

struct GpuBlockFunctions {
  // Bytes of scratch for that many tokens.
  size_t (*scratch)(const GpuBlock* block, size_t tokens);
  // Changes an uploaded BF16 or Q8_0 matrix in place into the form that run() multiplies with. Needs scratch for some rows.
  void (*weights)(ggml_backend_t backend, const ggml_tensor* matrix, const ggml_tensor* scratch);
  // Both queue their work and return.
  void (*run)(ggml_backend_t backend, const GpuBlock* block);
  // Whether run() is no slower with packed matrices on this GPU: true for the generations of the RTX 30 and 40 cards.
  bool packed_fast;
};

// Null where the GPU or its backend cannot: the block's graph runs everywhere.
inline const GpuBlockFunctions* gpu_block_functions(ggml_backend_t backend) {
  auto* device = ggml_backend_get_device(backend);
  auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
  if (!registry) return nullptr;
  using Get = const GpuBlockFunctions* (*)(ggml_backend_dev_t);
  const auto get = reinterpret_cast<Get>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_dev_packed_block_functions"));
  return get ? get(device) : nullptr;
}

}  // namespace vc::media
