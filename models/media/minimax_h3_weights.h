#pragma once

#include <ggml.h>
#include <ggml-backend.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace vc::media {

struct MiniMaxH3Weight {
  ggml_type type;
  int dimensions;
  std::array<int64_t, GGML_MAX_DIMS> shape;
  const uint8_t* data;
  size_t bytes;
};

// One tensor of a GGUF file: GGML type, GGML-order extents and the absolute file offset of its bytes.
struct GgufRecord {
  ggml_type type;
  int dimensions;
  std::array<int64_t, GGML_MAX_DIMS> shape;
  uint64_t offset;
  size_t bytes;
};

// Reads a GGUF file's tensor table and checks every tensor lies inside the file.
std::map<std::string, GgufRecord, std::less<>> read_gguf_records(const std::filesystem::path& path);

// Opens the publisher's existing sharded or unsharded safetensors, or a converted GGUF file (path ending in
// .gguf), without a second weight copy.
enum class Packing : uint8_t { done, unread, too_large };

// A BF16 value of 8192 or more, or one that is not a number, has no packed form (packed_weights.h).
struct CannotPack : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// pin() got no page-locked memory. No weight has moved then.
struct CannotPageLock : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class MiniMaxH3Weights {
 public:
  // With pinned_host, the tensors that `pinned` selects (all of them without it) are read into page-locked memory; the
  // others stay mapped. shared: map the files shared where the file system can, for a caller that page-locks the mapping.
  explicit MiniMaxH3Weights(const std::filesystem::path& index_or_shard, bool release_pages = false,
                           ggml_backend_buffer_type_t pinned_host = nullptr,
                           const std::function<bool(std::string_view)>& pinned = {}, bool shared = false);
  ~MiniMaxH3Weights();
  // Every file is mapped shared. A page lock on a private mapping copies the file into ordinary memory (Linux 6.1 and later).
  bool shared() const;
  MiniMaxH3Weights(const MiniMaxH3Weights&) = delete;
  MiniMaxH3Weights& operator=(const MiniMaxH3Weights&) = delete;

  const MiniMaxH3Weight& at(std::string_view name) const;
  // Puts CPU tensors on their own bytes in the mapping, so they are file pages, which the OS can drop and read again,
  // rather than a copy in RAM, and maps those pages. The returned buffer covers them; keep this object as long as it.
  ggml_backend_buffer_t place(std::span<const std::pair<std::string, ggml_tensor*>> tensors) const;
  bool contains(std::string_view name) const;
  ggml_tensor* tensor(ggml_context* context, const std::string& name, ggml_type type) const;
  void upload(ggml_tensor* target, const MiniMaxH3Weight& source, bool discard_converted_pages = false) const;
  // Maps the tensor's pages, so that a later copy from the mapping does not fault on each of them. Where a host turns
  // fault-around off that is a fault every 4 KiB. Any thread may call it.
  void populate(const MiniMaxH3Weight& source) const noexcept;
  // Releases the tensor's mapped pages (MADV_DONTNEED); a later read faults them back from the page cache.
  void discard(const MiniMaxH3Weight& source) const;
  // The same for one piece of a tensor whose pieces are released one after the other, from any thread.
  static void discard_piece(const uint8_t* data, size_t bytes) noexcept;
  // Copies parts of these mapped tensors by reading the file: no page of the mapping is touched, which takes less time. Any
  // thread may call it. Empty when one of them is not in the page cache: the mapping reads ahead better from a disk.
  std::function<void(uint8_t* to, const uint8_t* source, size_t bytes)> reader(std::span<const MiniMaxH3Weight* const> sources) const;
  // Reads the tensors that `selected` names into page-locked memory, like the constructor. Before their data is used.
  // huge_pages false: the kernel stalls to make room for them where memory holds many file pages (17 s for 13 GiB on a
  // Linux server with defrag=madvise, 1 s without).
  // narrow: the copy of an F32 tensor holds BF16 (half the bytes); throws unless every value is exactly BF16.
  // pack: which of the selected tensors are copied in the form of packed(); throws CannotPack for a value without that form.
  // limit: with more bytes than this to lock, throws CannotPageLock before any is taken.
  void pin(ggml_backend_buffer_type_t pinned_host, const std::function<bool(std::string_view)>& selected, bool huge_pages = true,
           bool narrow = false, const std::function<bool(std::string_view)>& pack = {}, size_t limit = SIZE_MAX);
  // The tensors of the last pin() come from the file again, and their page-locked memory is free.
  void unpin();
  // Type, shape and size of a tensor for the block kernels (gpu_block.h): a BF16 matrix has 13 bits for each value there
  // (packed_weights.h). `data` stays that of the source. Every other tensor stays as it is.
  static MiniMaxH3Weight packed(const MiniMaxH3Weight& source);
  // Copies parts of the packed form of these mapped tensors, `source` + n being its byte n. Any thread may call it. `result`
  // says when one of the parts could not be read or packed.
  std::function<void(uint8_t* to, const uint8_t* source, size_t bytes)> packer(std::span<const MiniMaxH3Weight* const> sources,
                                                                              std::atomic<Packing>& result) const;
  // Whether the tensor's bytes are those of the mapped file, not a page-locked copy.
  bool mapped(const MiniMaxH3Weight& source) const;
  bool release_after_upload() const noexcept { return release_pages_; }
  void release(const MiniMaxH3Weight& source) const { discard(source); }
  // Reads a mapped tensor that is not in the page cache from the file now, faster than faulting it in later.
  void read_ahead(const MiniMaxH3Weight& source) const;
  // Anonymous copy of a tensor made on first use by the calling thread, so the kernel places it on that thread's NUMA
  // node; page-cache pages of the mapped file can sit on the other socket. Not thread-safe: one request at a time.
  const uint8_t* local(const MiniMaxH3Weight& source) const;

 private:
  struct Free {
    void operator()(uint8_t* data) const;
  };
  class Mapping;
  std::unique_ptr<Mapping> mapping_;
  bool release_pages_;
  bool mapped_;
  mutable std::unordered_map<const uint8_t*, std::unique_ptr<uint8_t, Free>> local_;
};

}  // namespace vc::media
