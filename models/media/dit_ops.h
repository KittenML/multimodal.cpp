#pragma once

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace vc::media {

// The internal ops of tools/ggml_cuda_dit_ops.patch: fused kernels a graph asks for by name, so graphs that do not are
// unchanged. A backend without them reports them as unsupported.
inline ggml_tensor* dit_op(ggml_context* context, const char* id, ggml_type type, std::array<int64_t, 3> shape,
                           std::vector<ggml_tensor*> inputs, std::initializer_list<int32_t> parameters = {}) {
  auto* node = ggml_custom_4d(context, type, shape[0], shape[1], shape[2], 1, inputs.data(), int(inputs.size()), nullptr, 1,
                              const_cast<char*>(id));
  std::copy(parameters.begin(), parameters.end(), node->op_params + GGML_INTERNAL_OP_PARAMS);
  return node;
}

// A float among the integer parameters.
inline int32_t dit_bits(float value) {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// A matmul that writes `type` results instead of FP32 (the same patch: CUDA).
inline ggml_tensor* typed_mul_mat(ggml_context* c, ggml_tensor* weight, ggml_tensor* input, ggml_type type) {
  auto* node = ggml_mul_mat(c, weight, input);
  node->type = type;
  node->nb[0] = ggml_type_size(node->type);
  for (int d = 1; d < GGML_MAX_DIMS; ++d) node->nb[d] = node->nb[d - 1] * node->ne[d - 1];
  return node;
}

// F16 results for F16 weights, else BF16, the publisher's activation type.
inline ggml_tensor* mul_mat_16bit(ggml_context* c, ggml_tensor* weight, ggml_tensor* input) {
  return typed_mul_mat(c, weight, input, weight->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_BF16);
}

// BF16 results for BF16 weights, and for F16 weights on the F16-sum kernel.
inline ggml_tensor* bfloat16_mul_mat(ggml_context* c, ggml_tensor* weight, ggml_tensor* input) {
  return typed_mul_mat(c, weight, input, GGML_TYPE_BF16);
}

}  // namespace vc::media
