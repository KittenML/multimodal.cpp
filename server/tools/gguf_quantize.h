#pragma once

#include <ggml.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace vc::media {

struct GgufQuantizeSummary {
  int64_t quantized = 0;  // tensors written as the target type
  int64_t kept = 0;       // tensors copied bit for bit
  uint64_t bytes_in = 0, bytes_out = 0;
};

// Copies a GGUF file, block-quantizing each eligible tensor to `type` and copying every other tensor and every
// metadata key bit for bit. Eligible: a 2-D matrix (more than one row) stored as F32, F16 or BF16 whose row length
// is a multiple of the type's block, and whose name contains none of `keep`. The rule depends only on the tensor's
// name, shape and stored type, so two files built from the same source tensors get the same types.
GgufQuantizeSummary quantize_gguf(const std::filesystem::path& input, const std::filesystem::path& output, ggml_type type,
                                  const std::vector<std::string>& keep, int threads);

}  // namespace vc::media
