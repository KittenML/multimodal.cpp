#pragma once

#include <array>
#include <functional>
#include <string>

struct ggml_context;
struct ggml_tensor;

namespace vc::media {

struct MiniMaxH3VisionFeatures {
  ggml_tensor* embedded;
  std::array<ggml_tensor*, 3> deepstack;
};

// One image with Qwen3-VL's ordered 2×2 spatial groups; each patch has two
// identical RGB frames at 16×16. A single image is one attention sequence.
MiniMaxH3VisionFeatures minimax_h3_vision(ggml_context* context, ggml_tensor* patches,
                                        ggml_tensor* positional, ggml_tensor* cosine, ggml_tensor* sine,
                                        const std::function<ggml_tensor*(const std::string&)>& tensor,
                                        bool bf16 = true, bool fp32_gelu = false);

}  // namespace vc::media
