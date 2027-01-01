// What the two halves of the Arm kernels of cpu_gemm.h share.
#pragma once

#include <ggml.h>

#include <cstddef>
#include <cstdint>

namespace vc::media::arm {

// Output m of a weight has its values [0, depth) at data + m * row_bytes.
struct Weights {
  const char* data;
  size_t row_bytes;
  ggml_type type;
  int64_t outputs;
};

// cpu_gemm_neonbf16.cc, for processors with FEAT_BF16 only. Rows and weight panels are in the order arm::multiply_fours
// reads them; the depth of a row is padded with zeros to a multiple of 8.
void lay_rows_bf16(const float* x, size_t x_stride, int rows, int depth, uint16_t* to, size_t to_stride);
// The 16 outputs from `first` on, depths [k0, k0 + depth); outputs past the last one are zero.
void pack_panel_bf16(const Weights& weights, int64_t first, int64_t k0, int depth, uint16_t* panel);
// y (+)= x w^T; x_stride is the padded depth of the laid rows, `depth` a multiple of 4.
void kernel_bf16(const uint16_t* panel, const uint16_t* x, size_t x_stride, int rows, int depth, float* y, size_t y_stride, bool more);

}  // namespace vc::media::arm
