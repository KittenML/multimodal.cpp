#pragma once

#include "pokka_step.h"

#include <memory>

struct ggml_context;
struct ggml_tensor;

namespace mm_pokka {

// The model's own decode frame on GPU `device` (CUDA or Metal), over its weights; `time` is the computed flow time
// embedding. Null when the GPU has no kernels for it (ggml runs the frame then).
std::unique_ptr<gpu::Step> make_gpu_step(ggml_context* weights, const ggml_tensor* time, int device);

// The GPU Vocos stream, or null for a Vocos stored in a type the kernels do not read.
std::unique_ptr<gpu::Vocoder> make_gpu_vocoder(ggml_context* weights, int device);

}  // namespace mm_pokka
