#include "decoder_io.h"

#include <stdexcept>

namespace mm_cohere_asr {
namespace {

void check_weight(const ggml_tensor* weight) {
  if (!weight || (weight->type != GGML_TYPE_BF16 && weight->type != GGML_TYPE_F16) || !ggml_is_matrix(weight) ||
      !ggml_is_contiguous(weight)) {
    throw std::invalid_argument("Cohere decoder needs a contiguous BF16 or F16 embedding matrix");
  }
}

}  // namespace

ggml_tensor* embed_tokens(ggml_context* graph, ggml_tensor* weight, ggml_tensor* ids) {
  check_weight(weight);
  if (!ids || ids->type != GGML_TYPE_I32 || !ggml_is_vector(ids)) {
    throw std::invalid_argument("Cohere decoder needs a vector of I32 token IDs");
  }
  auto* rows = ggml_get_rows(graph, weight, ids);
  return weight->type == GGML_TYPE_BF16 ? ggml_cast(graph, rows, GGML_TYPE_BF16) : rows;
}

ggml_tensor* project_logits(ggml_context* graph, ggml_tensor* weight, ggml_tensor* hidden,
                            MatrixProduct multiply) {
  check_weight(weight);
  if (!hidden || hidden->type != GGML_TYPE_F32 || !ggml_is_matrix(hidden) ||
      hidden->ne[0] != weight->ne[0]) {
    throw std::invalid_argument("Cohere decoder hidden states must match the embedding width and dtype");
  }
  // Tied and bias-free. F32 in and out, so the scores are not rounded to the weight's BF16.
  return multiply(graph, weight, hidden);
}

}  // namespace mm_cohere_asr
