#pragma once

#include <ggml.h>

namespace mm_cohere_asr {

// ggml at our pin has no vector BF16 dot product for Arm CPUs, so a BF16 weight matrix there
// runs a scalar loop. Builds for 64-bit Arm carry a NEON kernel for these products instead.
bool has_bf16_matmul_kernel();

// Same result layout as ggml_mul_mat: weight is a contiguous BF16 [k, m] matrix and x an F32 or
// BF16 [k, n] matrix, giving F32 [m, n], or [k, n, b] matrices, giving F32 [m, n, b]. Like ggml, x is rounded to BF16 before it is multiplied,
// so every product is exact and only the F32 summation order differs. Runs on the CPU backend.
ggml_tensor* bf16_matmul(ggml_context* graph, ggml_tensor* weight, ggml_tensor* x);

}  // namespace mm_cohere_asr
