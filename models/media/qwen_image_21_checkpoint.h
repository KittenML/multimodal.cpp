#pragma once

#include "qwen_image_21.h"

#include <ggml.h>

#include <filesystem>
#include <memory>
#include <vector>

struct ggml_backend;

namespace vc::media {

ggml_type qwen_image_21_cpu_weight_type(ggml_type stored);

class QwenImage21Checkpoint {
 public:
  // stream_blocks stages one block at a time from pinned host memory or from the mapped files on Metal.
  // float16_blocks: keep the BF16 matrices of resident blocks as F16 (same size), for matmuls with F16 sums (fast_f16_sums.h).
  QwenImage21Checkpoint(const std::filesystem::path& transformer, ggml_backend* backend, bool widen_cpu_weights,
                        bool stream_blocks = false, bool float16_blocks = false);
  ~QwenImage21Checkpoint();
  QwenImage21Checkpoint(const QwenImage21Checkpoint&) = delete;
  QwenImage21Checkpoint& operator=(const QwenImage21Checkpoint&) = delete;

  const QwenImage21ProjectionWeights& projection() const { return projection_; }
  std::span<const QwenImage21BlockWeights> blocks() const { return blocks_; }
  // True if the file's own weights are BF16, whatever type they are held in.
  bool bf16() const { return bf16_; }
  // Device block the staged uploads fill, or nullptr without stream_blocks.
  const QwenImage21BlockWeights* staged_block() const;
  // staged_block()'s device tensors, and the page-locked host bytes of block index in the same order (for an upload).
  std::vector<ggml_tensor*> staged_slot() const;
  std::vector<const void*> block_sources(size_t index) const;
  bool uses_mapped_blocks() const;
  void upload_mapped_block(size_t index) const;

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
  QwenImage21ProjectionWeights projection_{};
  std::vector<QwenImage21BlockWeights> blocks_;
  bool bf16_ = false;
};

}  // namespace vc::media
