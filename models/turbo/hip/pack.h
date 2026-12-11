// turbo.vcpack reader: a memory-mapped file of named FP32 / int32 / byte tensors (format: tools/make_pack.py).
// Also opens the GGML route's Chatterbox Turbo GGUF and rebuilds the same tensors from it (pack_gguf.cc).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace tth {

struct PackTensor {
  int dtype = 0;  // 0 f32, 1 i32, 2 u8, 3 GGUF Q8_0 rows (dims {rows, cols}; data points into the mapped GGUF)
  std::vector<int64_t> dims;
  const void* data = nullptr;
  uint64_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : dims) n *= d;
    return n;
  }
};

class Pack {
 public:
  ~Pack();
  // Returns false and sets *err on a bad file.
  bool open(const std::string& path, std::string* err);
  const PackTensor* find(const std::string& name) const;
  // Checked accessor: shape must match (empty = any). Sets err_ on failure and returns nullptr.
  const PackTensor* get(const std::string& name, std::vector<int64_t> shape = {});
  std::string str(const std::string& name) const;  // u8 tensor as a string
  const std::string& error() const { return err_; }
  const std::map<std::string, PackTensor>& all() const { return t_; }
  uint64_t size() const { return size_; }

 private:
  void* map_ = nullptr;
  uint64_t size_ = 0;
  std::map<std::string, PackTensor> t_;
  std::string err_;
  std::vector<std::vector<uint8_t>> owned_;  // tensors rebuilt from a GGUF
  bool load_gguf(std::string* err);
  void put(const std::string& name, std::vector<uint8_t> bytes, int dtype, std::vector<int64_t> dims);
  void view(const std::string& name, const void* data, uint64_t nbytes, int dtype, std::vector<int64_t> dims);
};

}  // namespace tth
