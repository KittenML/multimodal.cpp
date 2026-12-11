// Chatterbox Turbo CPU pack: one safetensors-format file written offline by tools/make_pack.py (F32/I32/U8
// tensors + string metadata), or the Chatterbox Turbo GGUF (pack_gguf.cc rebuilds the same tensors in memory). The
// file is mmapped read-only; safetensors tensors are used in place (no copy) unless a kernel needs its own packed
// layout. A tiny JSON reader covers the header and the metadata values.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vc::turbo_cpu {

// Minimal JSON value (objects, arrays, strings, numbers, true/false/null). Enough for safetensors headers.
struct Json {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  double n = 0.0;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;
  static bool parse(const char* p, size_t len, Json* out, std::string* err);
  const Json* get(const std::string& k) const {
    auto it = o.find(k);
    return it == o.end() ? nullptr : &it->second;
  }
  double num(const std::string& k, double def = 0.0) const {
    const Json* v = get(k);
    return v && v->kind == Num ? v->n : (v && v->kind == Bool ? (v->b ? 1.0 : 0.0) : def);
  }
  int i(const std::string& k, int def = 0) const { return static_cast<int>(num(k, def)); }
};

struct Tensor {
  std::string dtype;           // F32 | I32 | U8 | Q8_0 (GGUF packs: 2-D linear weights, blocks [N][K/32])
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t bytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  const float* f32() const { return static_cast<const float*>(data); }
  const int32_t* i32() const { return static_cast<const int32_t*>(data); }
  const uint8_t* u8() const { return static_cast<const uint8_t*>(data); }
};

class Pack {
 public:
  ~Pack();
  // Maps `path`, parses the header. On failure returns nullptr and sets *err.
  static std::unique_ptr<Pack> open(const std::string& path, std::string* err);
  const Tensor* find(const std::string& name) const;
  // Throws std::runtime_error if missing or the dtype/element count differs (n < 0: any count).
  const Tensor& need(const std::string& name, const char* dtype, int64_t n = -1) const;
  const Json& meta(const std::string& key) const;  // parsed JSON of a __metadata__ value (Null if absent)
  const std::string& sha256() const { return sha256_; }
  size_t size() const { return size_; }
  // Drop the file pages of a tensor from this process (after a kernel copied/packed it). GGUF packs free the
  // rebuilt copy instead, so a released tensor must not be read again.
  void release(const Tensor& t) const;
  bool is_gguf() const { return gguf_; }

 private:
  Pack() = default;
  bool load_gguf(std::string* err);  // pack_gguf.cc
  void put(const std::string& name, const void* p, size_t bytes, const char* dtype, std::vector<int64_t> shape);
  void put_ref(const std::string& name, const void* p, size_t bytes, const char* dtype, std::vector<int64_t> shape);
  bool gguf_ = false;
  mutable std::map<const void*, std::vector<uint8_t>> owned_;  // GGUF: rebuilt tensors, keyed by data pointer
  int fd_ = -1;
  void* base_ = nullptr;
  size_t size_ = 0;
  std::map<std::string, Tensor> t_;
  std::map<std::string, Json> meta_;
  std::string sha256_;
};

}  // namespace vc::turbo_cpu
