#pragma once

#include "flux_image_3.h"
#include "lent_blocks.h"
#include "shared_layers.h"

#include <filesystem>
#include <memory>

struct ggml_backend;

namespace vc::media {

enum class FluxImage3WeightStorage { packed, float32, bfloat16 };

class FluxImage3Checkpoint {
 public:
  // cpu_repack (CPU backend, packed storage): Q4_K/Q4_0 matmul weights go to GGML's CPU_REPACK buffer, which interleaves
  // 8 rows at load so the matmuls run as GEMM tiles (ARM dotprod/i8mm, x86 AVX2) instead of one-row dot products.
  // fused: ask for FluxImage3BlockWeights::fused_in (same types and total size); fused() tells whether the file allows it.
  // float16_blocks: keep the BF16 matrices of the blocks as F16 (same size), for flux_image_3_float16_sums. Those of the
  // text stream stay BF16: with so few tokens the F16 kernel is slower than the BLAS.
  // cpu_gemm: put BF16 matrices in the order of the CPU GEMM (flux_image_3_cpu_denoiser is then their only reader).
  // lendable: the blocks' weights in a buffer apart from the others, which LentBlocks can divide up and borrow from.
  // streamed_layers (ROCm): so many of the joint blocks take turns in the place of one (shared_layers.h). copies: a second
  // backend of the same card that copies them in, or null.
  FluxImage3Checkpoint(const std::filesystem::path& file, ggml_backend* backend, FluxImage3WeightStorage storage,
                       bool cpu_repack = false, bool fused = false, bool float16_blocks = false, bool cpu_gemm = false,
                       bool lendable = false, int streamed_layers = 0, ggml_backend* copies = nullptr);
  ~FluxImage3Checkpoint();
  FluxImage3Checkpoint(const FluxImage3Checkpoint&) = delete;
  FluxImage3Checkpoint& operator=(const FluxImage3Checkpoint&) = delete;

  const FluxImage3DenoiserWeights& denoiser() const { return denoiser_; }
  const std::array<FluxImage3Stream, 3>& streams() const { return streams_; }
  bool fused() const { return fused_; }
  bool packed_cpu_matmuls() const { return packed_cpu_matmuls_; }
  // The blocks for LentBlocks (lendable), in the order in which to lend them. It may not outlive the checkpoint.
  LentBlocks::Source lend_source();
  // The joint blocks that share a place, and what moves them; null without any.
  const std::vector<int>& turns() const { return turns_; }
  SharedLayers* shared() const { return shared_.get(); }

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
  FluxImage3DenoiserWeights denoiser_{};
  std::array<FluxImage3Stream, 3> streams_{};
  bool fused_ = false;
  bool packed_cpu_matmuls_ = false;
  std::vector<int> turns_;
  std::unique_ptr<SharedLayers> shared_;
};

}  // namespace vc::media
