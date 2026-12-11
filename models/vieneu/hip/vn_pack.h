// VieNeu HIP weight pack: one safetensors file (tools/make_pack.py) + a minimal JSON reader for its header.
// Plain C++ (no device code). The file is memory-mapped read-only; tensors are uploaded once at load.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vnh {

// Minimal JSON value (objects keep key order irrelevant; numbers are doubles).
struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;
  const Json* get(const std::string& k) const {
    auto it = o.find(k);
    return it == o.end() ? nullptr : &it->second;
  }
  double num(const std::string& k, double def) const {
    const Json* j = get(k);
    return (j && j->type == Num) ? j->n : def;
  }
  std::string str(const std::string& k, const std::string& def = "") const {
    const Json* j = get(k);
    return (j && j->type == Str) ? j->s : def;
  }
};
bool json_parse(const std::string& text, Json* out, std::string* err);

struct TensorView {
  std::string dtype;           // "BF16", "F32", "I32", "I64"
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
};

class Pack {
 public:
  ~Pack();
  static std::unique_ptr<Pack> open(const std::string& path, std::string* err);
  const TensorView* find(const std::string& name) const;
  const std::map<std::string, std::string>& meta() const { return meta_; }
  const std::string& path() const { return path_; }
  std::string sha256_prefix() const { return sha_; }

 private:
  std::string path_, sha_;
  void* map_ = nullptr;
  size_t map_bytes_ = 0;
  std::map<std::string, TensorView> tensors_;
  std::map<std::string, std::string> meta_;
};

}  // namespace vnh
