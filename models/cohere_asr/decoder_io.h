#pragma once

#include <ggml.h>

namespace mm_cohere_asr {

// The decoder and its vocabulary projection share one BF16 or F16 [hidden, vocab]
// tensor. The projection takes and returns F32. The caller validates token IDs before uploading them.
ggml_tensor* embed_tokens(ggml_context* graph, ggml_tensor* weight, ggml_tensor* ids);
// multiply builds the matrix product; the CPU runner on Arm passes its BF16 kernel.
using MatrixProduct = ggml_tensor* (*)(ggml_context*, ggml_tensor*, ggml_tensor*);
ggml_tensor* project_logits(ggml_context* graph, ggml_tensor* weight, ggml_tensor* hidden,
                            MatrixProduct multiply = ggml_mul_mat);

}  // namespace mm_cohere_asr
