// GELU on the CPU: ggml's takes erf of one value at a time.
#pragma once

#include <ggml.h>

namespace mm_qwen3_aligner {

void gelu(float* x, size_t count);                        // x * (1 + erf(x / sqrt(2))) / 2, to FP32 rounding
ggml_tensor* gelu_inplace(ggml_context* c, ggml_tensor* x);  // of a contiguous FP32 tensor

}  // namespace mm_qwen3_aligner
