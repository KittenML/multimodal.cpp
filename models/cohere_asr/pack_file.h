#pragma once

#include <ggml-backend.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace mm_cohere_asr {

// A GGUF pack opened read-only. On Linux and macOS the whole file is also memory-mapped, so a device that can read
// host memory (the CPU, or Apple unified memory) uses the tensor bytes where they lie in the page cache. The mapping
// shares the page cache, so the pack must not be rewritten in place while it is open.
class PackFile {
 public:
  // map false reads the file through the descriptor only, as on systems without a mapping.
  explicit PackFile(const std::filesystem::path& path, bool map = true);
  ~PackFile();
  PackFile(const PackFile&) = delete;
  PackFile& operator=(const PackFile&) = delete;

  uint64_t size() const { return size_; }
  // The mapped file, or nullptr where it is read through the descriptor only.
  const uint8_t* mapped() const { return mapped_; }
  // Copies up to length bytes at offset and returns how many it copied.
  size_t read(uint64_t offset, void* output, size_t length) const;
  // Reads the mapped file ranges [begin, end) into the page cache on background threads, skipping pages already
  // there. On a cold start the first transcription then finds the weights read by several large reads at once,
  // instead of faulting them in by small reads one at a time.
  void prefetch(std::vector<std::pair<uint64_t, uint64_t>> ranges);

 private:
  intptr_t file_ = -1;
  uint64_t size_ = 0;
  const uint8_t* mapped_ = nullptr;
  std::atomic<bool> stop_{false};
  std::vector<std::thread> prefetchers_;
};

struct PackTensor {
  ggml_tensor* tensor;
  uint64_t offset;  // from the start of the file
};

// Validates the sorted tensor ranges before some are deferred until the first timing request.
void check_pack_ranges(const PackFile& pack, std::span<const PackTensor> tensors);

// Gives the listed tensors their bytes from the pack on backend's device. The tensors must be sorted by offset.
// When context is null, only the listed tensors are allocated. A view must already have a view source with a
// buffer on the same device where its bytes are written.
// A device that can wrap host memory gets the mapped file itself as the buffer, without a copy, and the file is
// prefetched behind it; views are copied into their sources, because a view source's rows are not adjacent in the
// file. Any other device gets one buffer filled by streaming the file through a few pinned host slots, so each byte
// is copied once from the page cache and the host never holds a whole tensor.
ggml_backend_buffer_t place_weights(PackFile& pack, std::span<const PackTensor> tensors, ggml_context* context,
                                    ggml_backend_t backend);

}  // namespace mm_cohere_asr
