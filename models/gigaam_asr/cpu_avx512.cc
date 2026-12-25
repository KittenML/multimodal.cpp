#include "cpu_kernels.h"
#include "cpu_avx512.inl"
#include "cpu_kernels.inl"

extern const Kernels kAvx512;
const Kernels kAvx512 = kKernels;

}  // namespace mm_gigaam
