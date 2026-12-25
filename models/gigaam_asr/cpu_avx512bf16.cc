#define MM_BF16_PRODUCTS 1  // BF16 weights and Q8 ones in BF16 dot products
#include "cpu_kernels.h"
#include "cpu_avx512.inl"
#include "cpu_kernels.inl"

extern const Kernels kAvx512Bf16;
const Kernels kAvx512Bf16 = kKernels;

}  // namespace mm_gigaam
