// A GigaAM GGUF pack, mapped read-only.
#pragma once

#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mm_gigaam {

class Pack {
 public:
  explicit Pack(const std::filesystem::path& path);
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("GigaAM pack: " + what); }

  // Throws unless this is the pack of `model`, such as gigaam-v4-rnnt, as this version reads it.
  void check(const std::string& model) const;
  std::string text(const char* key) const;
  std::vector<std::string> strings(const char* key) const;
  int number(const char* key) const;
  std::vector<int> numbers(const char* key) const;
  bool has(const char* key) const { return gguf_find_key(gguf_, key) >= 0; }

  // The tensor `name` of n0 columns and n1 rows; other than matrices, all are F32. An F32 matrix whose values F16 holds exactly,
  // as the publisher's checkpoints have them, is in the pack as an F16 tensor called `name`.f16.
  ggml_tensor* find(const std::string& name, bool matrix, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) const;
  static const uint8_t* bytes(const ggml_tensor* tensor) { return static_cast<const uint8_t*>(tensor->data); }
  // The type to compute in with what find() gave: that of the tensor, but F32 for a `name`.f16.
  static ggml_type type(const ggml_tensor* tensor) { return std::string_view(tensor->name).ends_with(".f16") ? GGML_TYPE_F32 : tensor->type; }
  const float* floats(const std::string& name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) const {
    return reinterpret_cast<const float*>(bytes(find(name, false, n0, n1, n2, n3)));
  }

  const uint8_t* data() const { return data_ + offset_; }  // of all tensors
  size_t size() const { return size_ - offset_; }

  // The process no longer needs these bytes in memory.
  void release(const uint8_t* from, size_t bytes) const;

 private:
  void close();

  const uint8_t* data_ = nullptr;
  size_t size_ = 0, offset_ = 0;
  gguf_context* gguf_ = nullptr;
  ggml_context* tensors_ = nullptr;
};

}  // namespace mm_gigaam
