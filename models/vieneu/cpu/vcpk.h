// Minimal reader for the lane's VCPK tensor packs (format written by tools/vcpk.py, convert_pack.py and
// codec/convert_codec.py): "VCPKv001", u64 count, then count entries {char name[64]; u32 dtype; u32 ndim;
// u64 shape[4]; u64 offset; u64 nbytes}, then 64-byte aligned blobs. dtype 0 = float32 (others are
// pack-specific). The file is memory-mapped read-only.
#pragma once
#include "mapped_pack.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>

namespace vcvn {

class Vcpk {
 public:
  struct Entry {
    char name[64];
    uint32_t dtype, ndim;
    uint64_t shape[4];
    uint64_t offset, nbytes;
  };
  bool open(const std::string& path, std::string* err) {
    if (!mapping_.open(path)) return fail(err, "cannot map " + path);
    const char* b = mapping_.data();
    const size_t size = mapping_.size();
    if (std::memcmp(b, "VCPKv001", 8) != 0) return fail(err, "not a VCPK pack: " + path);
    uint64_t n = 0;
    std::memcpy(&n, b + 8, 8);
    if (16 + n * sizeof(Entry) > size) return fail(err, "truncated pack: " + path);
    for (uint64_t i = 0; i < n; ++i) {
      Entry e;
      std::memcpy(&e, b + 16 + i * sizeof(Entry), sizeof(Entry));
      if (e.offset + e.nbytes > size) return fail(err, "tensor out of range in " + path);
      e.name[63] = 0;
      idx_[e.name] = e;
    }
    return true;
  }
  const Entry* find(const std::string& name) const {
    auto it = idx_.find(name);
    return it == idx_.end() ? nullptr : &it->second;
  }
  template <class T>
  const T* data(const std::string& name, size_t count, std::string* err) const {
    const Entry* e = find(name);
    if (!e) {
      if (err) *err = "missing tensor " + name;
      return nullptr;
    }
    if (e->nbytes != count * sizeof(T)) {
      if (err) *err = "tensor " + name + " has " + std::to_string(e->nbytes) + " bytes, expected " +
                      std::to_string(count * sizeof(T));
      return nullptr;
    }
    return reinterpret_cast<const T*>(mapping_.data() + e->offset);
  }
  size_t bytes() const { return mapping_.size(); }

 private:
  static bool fail(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
  }
  MappedPack mapping_;
  std::unordered_map<std::string, Entry> idx_;
};

}  // namespace vcvn
