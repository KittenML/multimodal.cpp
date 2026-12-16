#pragma once

#include <ggml.h>

namespace mm_cohere_asr {

// The decoder and its vocabulary projection share one BF16 [hidden, vocab]
// tensor. The caller validates token IDs before uploading them to the backend.
ggml_tensor* embed_tokens(ggml_context* graph, ggml_tensor* weight, ggml_tensor* ids);
ggml_tensor* project_logits(ggml_context* graph, ggml_tensor* weight, ggml_tensor* hidden);

}  // namespace mm_cohere_asr
