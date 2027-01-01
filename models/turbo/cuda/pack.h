// Turbo pack: one memory-mapped safetensors file (written by tools/export_pack.py at asset preparation), or the
// Chatterbox Turbo GGUF shared with the GGML route (audio.cpp tensor names; Q8_0/F16 tensors are dequantized to FP32
// on first use, one tensor at a time, and dropped after their device upload).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace turbo {

struct HostTensor {
  std::string dtype;            // "F32", "I32", "I64", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

class Pack {
 public:
  explicit Pack(const std::string& path);  // throws turbo::Error
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const HostTensor& get(const std::string& name) const;              // throws if missing
  const HostTensor& f32(const std::string& name, std::vector<int64_t> shape = {}) const;  // dtype/shape checked
  // Device copy (fp32), uploaded once and owned by the pack; thread-safe.
  const float* dev(const std::string& name) const;
  // Device copy of the raw bytes of any tensor (e.g. the GGUF's Q8_0 blocks, "t3.h.N.<w>.q8"); thread-safe.
  const uint8_t* dev_raw(const std::string& name) const;
  // Free a tensor's materialised host copy once the caller has uploaded it (dev() does this itself).
  void drop_host(const std::string& name) const;
  size_t device_bytes() const { return dev_bytes_; }
  const std::string& meta_json() const { return meta_; }
  const std::string& path() const { return path_; }
  const std::string& tokenizer_json() const { return tokenizer_json_; }  // GGUF only (HF tokenizer.json text)
  std::vector<std::string> names(const std::string& prefix) const;
  // After every device upload: drop the mapped file pages from the process RSS (MADV_DONTNEED; they are re-read
  // from the file if touched again, so this is safe, only slower).
  void release_host() const;

 private:
  std::string path_;
  void* map_ = nullptr;
  size_t map_len_ = 0;
  mutable std::map<std::string, HostTensor> t_;
  std::string meta_, tokenizer_json_;
  // GGUF: pack-name tensors materialised on demand (host FP32 bytes), freed after upload / release_host().
  std::map<std::string, std::function<std::vector<uint8_t>()>> lazy_;
  mutable std::map<std::string, std::vector<uint8_t>> owned_;
  mutable std::recursive_mutex lazy_mu_;
  void load_gguf();
  mutable std::mutex mu_;
  mutable std::map<std::string, float*> dev_;
  mutable size_t dev_bytes_ = 0;
};

}  // namespace turbo
