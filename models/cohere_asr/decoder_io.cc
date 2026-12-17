#include "decoder_io.h"

#include <stdexcept>

namespace mm_cohere_asr {
namespace {

void check_weight(const ggml_tensor* weight) {
  if (!weight || weight->type != GGML_TYPE_BF16 || !ggml_is_matrix(weight) ||
      !ggml_is_contiguous(weight)) {
    throw std::invalid_argument("Cohere decoder needs a contiguous BF16 embedding matrix");
  }
}

}  // namespace

ggml_tensor* embed_tokens(ggml_context* graph, ggml_tensor* weight, ggml_tensor* ids) {
  check_weight(weight);
  if (!ids || ids->type != GGML_TYPE_I32 || !ggml_is_vector(ids)) {
    throw std::invalid_argument("Cohere decoder needs a vector of I32 token IDs");
  }
  return ggml_cast(graph, ggml_get_rows(graph, weight, ids), GGML_TYPE_BF16);
}

ggml_tensor* project_logits(ggml_context* graph, ggml_tensor* weight, ggml_tensor* hidden,
                            MatrixProduct multiply) {
  check_weight(weight);
  // hidden is [width, tokens], or [width, tokens, chunks] for chunks decoded together.
  if (!hidden || hidden->type != GGML_TYPE_BF16 || hidden->ne[3] != 1 || hidden->ne[0] != weight->ne[0]) {
    throw std::invalid_argument("Cohere decoder hidden states must match the embedding width and dtype");
  }
  // Transformers uses a tied, bias-free BF16 linear projection.
  return ggml_cast(graph, multiply(graph, weight, hidden), GGML_TYPE_BF16);
}

}  // namespace mm_cohere_asr
