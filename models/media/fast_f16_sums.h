#pragma once

#include "gpu_scratch.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace vc::media {

// Whether the backend runs matmuls marked GGML_PREC_F16 in the kernel of tools/ggml_cuda_f16_sums.patch: tensor cores of
// GeForce GPUs add up products twice as fast in F16 as in FP32. The kernel adds up at most 256 products in F16 and the
// rest in FP32, and scales its input, so it is closer to FP32 than a BF16 matmul.
inline bool has_fast_f16_sums(ggml_backend* backend) {
  auto* device = ggml_backend_get_device(backend);
  auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
  auto* ask = registry ? reinterpret_cast<bool (*)(ggml_backend_dev_t)>(
                             ggml_backend_reg_get_proc_address(registry, "ggml_backend_dev_fast_f16_sums"))
                       : nullptr;
  return ask && ask(device);
}

// Lets a matmul over an F16 weight, a flash attention or a convolution add up products in F16. The kernel takes rows of whole 64s, and a
// single row (time, modulation) is no work for it.
inline void allow_float16_sums(ggml_tensor* node) {
  const auto *weight = node->src[0], *input = node->src[1];
  const bool matmul = node->op == GGML_OP_MUL_MAT && weight->op == GGML_OP_NONE && weight->type == GGML_TYPE_F16 &&
                      weight->ne[0] % 64 == 0 && input->ne[1] > 1;
  if ((matmul || node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_CONV_2D) && !ggml_prec_set_acc(node, GGML_PREC_F16))
    throw std::runtime_error("GGML refused F16 sums");
}

// For an attention over many tokens. GGML's CUDA kernels add the values up in FP16 whatever the op asks for, and lose
// them as the sum grows: 13% off at 32,760 tokens. The kernel of tools/ggml_cuda_f16_sums.patch adds up in FP32 and takes
// FP16 keys and values: GeForce cards are asked for it with GGML_PREC_F16, data center cards pick it on their own.
// shortcut: GPUs before Ampere have no such kernel; fix GGML's (mma_tile_sizes, T_C_VKQ) when one of those must be right.
inline void sum_attention_in_float32(ggml_backend* backend, ggml_tensor* attention) {
  if (has_fast_f16_sums(backend))
    allow_float16_sums(attention);
  else if (!ggml_prec_set_acc(attention, GGML_PREC_F32))
    throw std::runtime_error("GGML refused FP32 sums");
}

// Attention with FP32 keys, values and sums where GGML's flash attention rounds FP32 keys and values to FP16 (CUDA and
// ROCm): matmuls and softmax, a part of the queries at a time, so that no score matrix is over 2^29 values (2 GiB).
// query, key [head, tokens, heads] and value [tokens, head, heads] -> [head, queries, heads].
inline ggml_tensor* float32_attention(ggml_context* c, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value) {
  const int64_t queries = query->ne[1], chunk = std::max<int64_t>(1, (int64_t(1) << 29) / (key->ne[1] * key->ne[2]));
  auto* scaled = ggml_scale(c, query, 1.0f / std::sqrt(float(query->ne[0])));
  std::vector<ggml_tensor*> parts;
  for (int64_t at = 0; at < queries; at += chunk) {
    auto* rows = ggml_view_3d(c, scaled, scaled->ne[0], std::min(chunk, queries - at), scaled->ne[2], scaled->nb[1],
                              scaled->nb[2], at * scaled->nb[1]);
    auto* weights = ggml_soft_max_inplace(c, ggml_mul_mat(c, key, rows));  // [keys, part, heads]
    parts.push_back(ggml_mul_mat(c, value, weights));
  }
  // joined in pairs: joining one after another would copy the growing result once per part
  for (size_t step = 1; step < parts.size(); step *= 2)
    for (size_t i = 0; i + step < parts.size(); i += 2 * step) parts[i] = ggml_concat(c, parts[i], parts[i + step], 1);
  return parts.front();
}

// GGML runs the small operations around such products in the same kernels, if nothing else is placed on what a group reads
// before its last operation is done. Names that input as one more source: for the SwiGLU of two products their input, for
// attention heads behind a cached prefix the product they come from, or its input when they are not normalized.
inline void keep_group_input(ggml_tensor* node) {
  const auto product = [](const ggml_tensor* tensor) { return tensor && tensor->op == GGML_OP_MUL_MAT; };
  if (node->op == GGML_OP_GLU && product(node->src[0]) && product(node->src[1]) && node->src[0]->src[1] == node->src[1]->src[1])
    node->src[2] = node->src[0]->src[1];
  if (node->op != GGML_OP_CONCAT || node->src[1]->op != GGML_OP_CPY) return;
  bool normalized = false;
  auto* heads = node->src[1]->src[0];
  while (heads->op == GGML_OP_ROPE || heads->op == GGML_OP_MUL || heads->op == GGML_OP_RMS_NORM || heads->op == GGML_OP_RESHAPE) {
    normalized |= heads->op == GGML_OP_RMS_NORM;
    heads = heads->src[0];
  }
  if (product(heads)) node->src[2] = normalized ? heads : heads->src[1];
}

// Weights for those matmuls: F16 tensors that were filled with the BF16 values of the file, converted where they lie. F16
// has more mantissa bits than BF16; only values below 6e-5 lose some. back: the F16 values to BF16 again.
inline void bfloat16_to_float16_in_place(ggml_backend* backend, std::span<ggml_tensor* const> tensors, bool back = false) {
  if (tensors.empty()) return;
  const size_t nodes = 2 * tensors.size() + 8;
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
      ggml_init({2 * nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true}), &ggml_free);
  if (!context) throw std::runtime_error("F16 weight conversion failed");
  auto* graph = ggml_new_graph_custom(context.get(), nodes, false);
  for (auto* tensor : tensors) {
    if (tensor->type != GGML_TYPE_F16 || !ggml_is_contiguous(tensor)) throw std::invalid_argument("not an F16 weight");
    auto* source = ggml_new_tensor_1d(context.get(), back ? GGML_TYPE_F16 : GGML_TYPE_BF16, ggml_nelements(tensor));
    auto* target = ggml_new_tensor_1d(context.get(), back ? GGML_TYPE_BF16 : GGML_TYPE_F16, ggml_nelements(tensor));
    if (ggml_backend_tensor_alloc(tensor->buffer, source, tensor->data) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(tensor->buffer, target, tensor->data) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("F16 weight conversion failed");
    ggml_build_forward_expand(graph, ggml_cpy(context.get(), source, target));
  }
  const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> views(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
  if (!views || !ggml_gallocr_alloc_graph(views.get(), graph)) throw std::runtime_error("F16 weight conversion failed");
  // The graph's kernel needs memory on the card; GGML ends the process when a full card has none.
  if (!GpuScratch(backend).fits(graph)) throw std::runtime_error("the GPU has no memory left to convert weights");
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("F16 weight conversion failed");
}

}  // namespace vc::media
