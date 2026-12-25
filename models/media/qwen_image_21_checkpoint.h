#pragma once

#include "qwen_image_21.h"

#include <ggml.h>
#include <ggml-backend.h>

#include <filesystem>
#include <memory>
#include <vector>

struct ggml_backend;

namespace vc::media {

class WeightRing;

ggml_type qwen_image_21_cpu_weight_type(ggml_type stored);

class QwenImage21Checkpoint {
 public:
  static constexpr int kBlocks = 32;

  // Whether `index` is one of `count` items spread evenly over `total`.
  static constexpr bool spread(int index, int count, int total) { return (index + 1) * count / total > index * count / total; }

  // stream_blocks stages one block at a time from pinned host memory or from the mapped files on Metal.
  // float16_blocks: keep the BF16 matrices of the blocks on the device as F16 (same size), for matmuls with F16 sums
  // (fast_f16_sums.h). Pinned host copies stay BF16 and are converted on the device after each upload.
  // ring: uploads the weights while the model loads. Null makes one for that.
  // spare_blocks: without stream_blocks, the last blocks' matrices get a device buffer of their own, which release_spare()
  // frees and restore_spare() fills again from page-locked host copies. For a phase that needs the room and not the blocks.
  QwenImage21Checkpoint(const std::filesystem::path& transformer, ggml_backend* backend, bool widen_cpu_weights,
                        bool stream_blocks = false, bool float16_blocks = false, WeightRing* ring = nullptr,
                        int spare_blocks = 0);
  ~QwenImage21Checkpoint();
  QwenImage21Checkpoint(const QwenImage21Checkpoint&) = delete;
  QwenImage21Checkpoint& operator=(const QwenImage21Checkpoint&) = delete;

  const QwenImage21ProjectionWeights& projection() const { return projection_; }
  std::span<const QwenImage21BlockWeights> blocks() const { return blocks_; }
  // True if every matrix in the file is BF16 or Q8_0: BF16 arithmetic uses all of their precision and is the fastest for them.
  bool bf16_arithmetic() const { return bf16_arithmetic_; }
  // Device block the staged uploads fill, or nullptr without stream_blocks.
  const QwenImage21BlockWeights* staged_block() const;
  // With pinned blocks: how many of them are staged. The others get a copy on the device until the next call. The staged ones are
  // spread evenly, so each upload runs behind the blocks before it. Nothing may be running. False: the device had no room for
  // the copies, so all blocks are staged.
  bool stage_blocks(int count);
  int staged_blocks() const;
  bool staged(size_t index) const;
  // Block `index` on the device: its own tensors, or staged_block().
  const QwenImage21BlockWeights& device_block(size_t index) const;
  // staged_block()'s device tensors, and the page-locked host bytes of block index in the same order (for an upload).
  std::vector<ggml_tensor*> staged_slot() const;
  // Those of staged_slot() that an upload fills with BF16 bytes: bfloat16_to_float16_in_place() before the block runs.
  std::vector<ggml_tensor*> staged_bfloat16() const;
  std::vector<const void*> block_sources(size_t index) const;
  bool uses_mapped_blocks() const;
  // The first block whose matrices release_spare() frees, or kBlocks. Nothing of those blocks may be running then.
  int first_spare() const;
  void release_spare() const;
  // Gives released blocks their memory again, so that graphs can be built on them. Returns those of their tensors that will
  // hold BF16 bytes: convert them as bfloat16_to_float16_in_place() does, then call spare_converted(), before those blocks
  // run.
  std::vector<ggml_tensor*> allocate_spare() const;
  // Then copies them back, on a queue of its own: with `copied`, records it there behind the copies, else waits for them.
  // Freeing device memory waits for every copy in flight, so allocate the graphs' memory first.
  void copy_spare(ggml_backend_event_t copied = nullptr) const;
  void spare_converted() const;
  void upload_mapped_block(size_t index) const;

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
  QwenImage21ProjectionWeights projection_{};
  std::vector<QwenImage21BlockWeights> blocks_;
  bool bf16_arithmetic_ = false;
};

}  // namespace vc::media
