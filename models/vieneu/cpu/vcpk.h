// Tensor packs of the VieNeu CPU and Perth code, memory-mapped read-only. The published packs are GGUF
// (tools/vieneu_to_gguf.py); packs converted on this machine are VCPK (format written by tools/vcpk.py,
// convert_pack.py and codec/convert_codec.py): "VCPKv001", u64 count, then count entries {char name[64]; u32 dtype;
// u32 ndim; u64 shape[4]; u64 offset; u64 nbytes}, then 64-byte aligned blobs. dtype 0 = float32 (others are
// pack-specific: 1 is GGUF BF16 or I32, 2 is I8).
#pragma once
#include "mapped_pack.h"
#include "../../turbo/gguf_table.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace vcvn {

struct VcpkEntry {
  char name[64];
  uint32_t dtype, ndim;
  uint64_t shape[4];
  uint64_t offset, nbytes;  // offset from the file start
};

// "<dir>/<stem>.gguf" if present, else "<dir>/<stem>.vcpk".
inline std::string vcpk_file(const std::string& dir, const std::string& stem) {
  const std::string gguf = dir + "/" + stem + ".gguf";
  return std::ifstream(std::filesystem::u8path(gguf)).good() ? gguf : dir + "/" + stem + ".vcpk";
}

// Every entry of a mapped VCPK or GGUF pack, each range checked against the file. False sets *why.
inline bool vcpk_entries(const char* b, size_t size, std::vector<VcpkEntry>* out, std::string* why) try {
  auto fail = [&](const char* m) {
    *why = m;
    return false;
  };
  if (turbo_gguf::is_gguf(b, size)) {
    const turbo_gguf::Table t = turbo_gguf::table(reinterpret_cast<const uint8_t*>(b), size, size);
    for (const auto& [name, s] : t.tensors) {
      VcpkEntry e{};
      if (name.size() >= sizeof(e.name)) return fail("tensor name too long in");
      std::memcpy(e.name, name.data(), name.size());
      if (s.type != 0 && s.type != 30 && s.type != 26 && s.type != 24) return fail("unsupported tensor type in");
      e.dtype = s.type == 0 ? 0 : s.type == 24 ? 2 : 1;  // VCPK's 1 is bf16 in the LM pack, int32 elsewhere
      e.ndim = (uint32_t)s.shape.size();
      for (size_t i = 0; i < s.shape.size(); ++i) e.shape[i] = (uint64_t)s.shape[i];
      e.offset = s.offset;
      e.nbytes = s.nbytes;
      out->push_back(e);
    }
    return true;
  }
  if (size < 16 || std::memcmp(b, "VCPKv001", 8) != 0) return fail("not a VCPK or GGUF pack:");
  uint64_t n = 0;
  std::memcpy(&n, b + 8, 8);
  if (n > (size - 16) / sizeof(VcpkEntry)) return fail("truncated pack:");
  for (uint64_t i = 0; i < n; ++i) {
    VcpkEntry e;
    std::memcpy(&e, b + 16 + i * sizeof(VcpkEntry), sizeof(VcpkEntry));
    if (e.offset > size || e.nbytes > size - e.offset) return fail("tensor out of range in");
    e.name[63] = 0;
    out->push_back(e);
  }
  return true;
} catch (const std::exception& e) {
  *why = std::string(e.what()) + ":";
  return false;
}

class Vcpk {
 public:
  using Entry = VcpkEntry;
  bool open(const std::string& path, std::string* err) {
    if (!mapping_.open(path)) return fail(err, "cannot map " + path);
    std::vector<Entry> entries;
    std::string why;
    if (!vcpk_entries(mapping_.data(), mapping_.size(), &entries, &why)) return fail(err, why + " " + path);
    for (const Entry& e : entries) idx_[e.name] = e;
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
