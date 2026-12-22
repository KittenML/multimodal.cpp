// Read-only safetensors (or GGUF) files, memory-mapped (weights are used in place: zero copy, page cache backed).
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mm_kyutai {

struct TensorView {
  std::string dtype;            // "BF16", "F32", "I64", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
  const uint16_t* bf16() const;
  const float* f32() const;
  const int64_t* i64() const;
};

class SafeTensors {
 public:
  // Throws std::runtime_error on any malformed input (callers convert to vc errors at the plugin boundary).
  explicit SafeTensors(const std::string& path);
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;
  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const TensorView& get(const std::string& name) const;
  const std::map<std::string, TensorView>& all() const { return t_; }
  const std::map<std::string, std::string>& metadata() const { return meta_; }
  size_t file_bytes() const { return size_; }

 private:
  std::string path_;
  std::shared_ptr<const void> map_;
  size_t size_ = 0;
  std::map<std::string, TensorView> t_;
  std::map<std::string, std::string> meta_;
};

}  // namespace mm_kyutai
