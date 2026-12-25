// The language model on ggml: Qwen3 (28 layers, 2,048 wide) with ternary matrices, for every device without CUDA or HIP.
#pragma once

#include <memory>
#include <string>

#include "../engine/backend.h"
#include "device.h"

namespace kt2n::gg {

struct LmConfig {
  std::string path;                       // model.gguf or model.kt2n
  ggml_type ternary = GGML_TYPE_Q2_0;     // the format the ternary matrices are held in (ternary.h)
  int max_rows = 1;                       // rows decoded together
  int max_context = 4096;                 // positions a row can hold; memory is taken as rows grow
};

// Throws std::runtime_error (or kt2n::FormatError / IoError).
std::unique_ptr<engine::LmBackend> make_lm(std::shared_ptr<const Device> device, const LmConfig& config);

}  // namespace kt2n::gg
