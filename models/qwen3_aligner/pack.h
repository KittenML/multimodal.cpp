// The model's GGUF pack, mapped read-only.
#pragma once

#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>

namespace mm_qwen3_aligner {

// A sorted map from 64-bit keys to 32-bit values, searched where it lies in the pack.
struct Table {
  std::span<const int64_t> keys;
  std::span<const int32_t> values;
  const int32_t* find(int64_t key) const;
  int32_t from(int64_t key, int32_t otherwise) const {
    const int32_t* found = find(key);
    return found ? *found : otherwise;
  }
  // The value of the last key that is not above `key`, for a table of where each value begins to hold.
  int32_t run(int64_t key) const;
};

class Pack {
 public:
  explicit Pack(const std::filesystem::path& path);
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("Qwen3-ForcedAligner pack: " + what); }

  std::string text(const char* key) const;
  // The tensor `name` of these dimensions. Only `matrix` tensors may have another type than F32.
  ggml_tensor* find(const std::string& name, bool matrix, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) const;
  const uint8_t* bytes(const ggml_tensor* tensor) const;
  std::span<const float> floats(const std::string& name, int64_t n0, int64_t n1 = 1) const {
    return {reinterpret_cast<const float*>(bytes(find(name, false, n0, n1))), static_cast<size_t>(n0 * n1)};
  }
  std::span<const int32_t> integers(const std::string& name) const;
  Table table(const std::string& name) const;

  const uint8_t* data() const { return data_ + offset_; }  // of all tensors
  size_t size() const { return size_ - offset_; }
  size_t largest() const { return largest_; }
  // The process no longer needs these bytes in memory. They are read again from the file if it does.
  void release(const uint8_t* from, size_t bytes) const;

 private:
  void close();

  const uint8_t* data_ = nullptr;
  size_t size_ = 0, offset_ = 0, largest_ = 0;
  gguf_context* gguf_ = nullptr;
  ggml_context* tensors_ = nullptr;
};

}  // namespace mm_qwen3_aligner
