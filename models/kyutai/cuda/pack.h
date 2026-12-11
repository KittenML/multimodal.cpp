// Kyutai model pack reader (models/kyutai/tools/make_pack.py writes it): weights.safetensors, config.json,
// tokenizer.model, voices/<hash>.safetensors. Host-side only; no CUDA here.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kyutai {

struct TensorInfo {
  std::string dtype;            // "BF16", "F32", "I64", ...
  std::vector<int64_t> shape;
  size_t begin = 0, end = 0;    // byte range inside the data section
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

// One safetensors file read fully into host memory.
struct SafeTensors {
  std::map<std::string, TensorInfo> tensors;
  std::vector<uint8_t> data;  // data section
  bool load(const std::string& path, std::string* err);
  const TensorInfo* find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }
  const uint8_t* ptr(const TensorInfo& t) const { return data.data() + t.begin; }
};

bool read_file(const std::string& path, std::string* out);
std::string sha256_file(const std::string& path);  // hex digest ("" on error)

}  // namespace kyutai
