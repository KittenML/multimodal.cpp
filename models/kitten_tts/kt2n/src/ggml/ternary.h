// The ternary matrices of model.kt2n in the block formats of the shared ggml, without changing a weight.
#pragma once

#include <ggml.h>

#include "kt2n/engine_file.h"

namespace kt2n::gg {

// Q2_0 (the engine's format), Q4_0, Q8_0, BF16 and F32 hold these weights exactly.
bool holds_ternary(ggml_type type);
// Rows [first, last) of the [N, K] matrix into `out`, the whole tensor of that type. Throws FormatError on a code or a
// scale the format cannot hold.
void convert_ternary(const TensorInfo& matrix, ggml_type type, int64_t first, int64_t last, void* out);

}  // namespace kt2n::gg
