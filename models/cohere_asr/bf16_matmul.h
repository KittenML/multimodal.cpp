#pragma once

#include <ggml.h>

namespace mm_cohere_asr {

// The CPU kernels are available on Arm with NEON and on Linux x86-64 with AMX.
bool has_cpu_matmul_kernel();

// True when this CPU has the Armv8.6 BF16 instructions (FEAT_BF16) and the build can use them. The products
// then run on BFMMLA, which multiplies BF16 pairs into F32 sums; otherwise on the widening NEON kernel.
bool has_bf16_mmla_kernel();

// Same result layout as ggml_mul_mat: [k, m] times [k, n] gives F32 [m, n].
// Supported products use ggml's activation precision and F32 accumulation.
ggml_tensor* cpu_matmul(ggml_context* graph, ggml_tensor* weight, ggml_tensor* x);

}  // namespace mm_cohere_asr
