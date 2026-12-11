#pragma once

#include "flux_image_3.h"

#include <filesystem>
#include <memory>

struct ggml_backend;

namespace vc::media {

enum class FluxImage3WeightStorage { packed, float32, bfloat16 };

class FluxImage3Checkpoint {
 public:
  // cpu_repack (CPU backend, packed storage): Q4_K/Q4_0 matmul weights go to GGML's CPU_REPACK buffer, which interleaves
  // 8 rows at load so the matmuls run as GEMM tiles (ARM dotprod/i8mm, x86 AVX2) instead of one-row dot products.
  FluxImage3Checkpoint(const std::filesystem::path& file, ggml_backend* backend, FluxImage3WeightStorage storage,
                       bool cpu_repack = false);
  ~FluxImage3Checkpoint();
  FluxImage3Checkpoint(const FluxImage3Checkpoint&) = delete;
  FluxImage3Checkpoint& operator=(const FluxImage3Checkpoint&) = delete;

  const FluxImage3DenoiserWeights& denoiser() const { return denoiser_; }
  const std::array<FluxImage3Stream, 3>& streams() const { return streams_; }

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
  FluxImage3DenoiserWeights denoiser_{};
  std::array<FluxImage3Stream, 3> streams_{};
};

}  // namespace vc::media
