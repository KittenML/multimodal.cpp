#pragma once

#include "flux_image_3_checkpoint.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vc::media {

struct FluxImage3Reference {
  int width;
  int height;
  std::span<const uint8_t> rgb;
};

struct FluxImage3Output {
  std::vector<float> tokens;
  std::vector<uint8_t> rgb;
};

// Optional settings; all off keeps the default graphs unchanged.
struct FluxImage3Tuning {
  bool float32_compute = false;       // packed or BF16 denoiser weights, FP32 matmuls
  bool text_float32_compute = false;  // BF16 text weights, FP32 matmuls
  bool pin_text_weights = false;      // page-locked host copy of streamed text weights
  bool text_q8 = false;               // Q8_0 text matmul weights (deployment precision, for small-memory devices)
  size_t prompt_cache_bytes = 0;      // exact reuse of recent prompt encodings (LRU, total bytes); 0 disables
  bool prompt_upsampler = false;      // load the instruct head (4 more layers, norm, tied output) for prompt upsampling
  int activation_planes = 0;          // packed Q8_0 denoiser: 2 or 3 input planes per 8-bit matmul (0 = off)
  bool float16_activations = false;   // packed denoiser: matmul inputs may round to F16 (FP32 accumulation), never to Q8
  bool map_cpu_text = false;          // stream the existing BF16 GGUF directly through the CPU text backend
  bool direct_vae_encode = false;     // reference images: convolutions without the im2col copy (nine times the input)
  bool bfloat16_matmuls = false;      // BF16 denoiser weights: BF16 matmuls (FP32 accumulation on NVIDIA and CPUs)
  bool float16_sums = false;          // denoiser blocks: matmuls and attention with short F16 sums (fast_f16_sums.h)
  bool bfloat16_conditioning = false;  // time and modulation vectors rounded to BF16 as in the published BF16 pipeline
  // Denoiser attention as one flash-attention op (F16 K/V, FP32 scores and sums). On an x86 CPU with AVX2: the fused kernels
  // of cpu_gemm.h, in BF16 arithmetic with bfloat16_matmuls and in FP32 without.
  bool fused_attention = false;
  // Blocks may wait in host memory when a request is short (lent_blocks.h); false for "none" on a Radeon.
  bool lend_blocks = true;
  int streamed_layers = 0;            // ROCm: so many joint blocks take turns in the place of one on the card (0 = off);
                                      // with lend_blocks, two more are lent from the start instead
  bool cpu_repack = false;            // packed Q4_K/Q4_0 denoiser on a CPU: GGML CPU_REPACK GEMM layout (same types, other sum order)
};

class FluxImage3Pipeline {
 public:
  FluxImage3Pipeline(const std::filesystem::path& diffusion, const std::filesystem::path& text,
                     const std::filesystem::path& vae, ggml_backend* image_backend, ggml_backend* text_backend,
                     FluxImage3WeightStorage weight_storage, bool float_text, bool stream_text = false,
                     bool direct_vae_decode = false, ggml_backend* denoiser_blas = nullptr,
                     FluxImage3Tuning tuning = {});
  ~FluxImage3Pipeline();

  // Greedy chat completion with the instruct model behind the text encoder (needs prompt_upsampler).
  std::string upsample(std::string_view system, std::string_view user, int max_new_tokens, float presence_penalty,
                       const std::function<void()>& check_cancel) const;
  FluxImage3Output generate(std::string_view prompt, int width, int height, int steps, uint64_t seed,
                            std::span<const FluxImage3Reference> references,
                            const std::function<void()>& check_cancel, std::span<const float> fixed_noise,
                            float flow_shift, const std::function<void(int)>& step_done = {},
                            const std::function<void(std::span<const float>)>& preview = {}) const;

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media
