// Tensor table of a GGUF whose values the caller reads itself: engine packs re-containered in GGUF, tensor bytes as
// stored. Only string and scalar KVs. Throws std::runtime_error.
#pragma once
#include <utility>

#include "gguf_read.h"

namespace turbo_gguf {

struct Slot {
  uint32_t type = 0;                // ggml type: 0 F32, 1 F16, 24 I8, 25 I16, 26 I32, 30 BF16
  std::vector<int64_t> shape;       // logical (torch) order
  uint64_t offset = 0, nbytes = 0;  // offset from the start of the file
};

struct Table {
  std::map<std::string, std::string> kv;
  std::map<std::string, Slot> tensors;
};

// `head` holds at least the whole header of a file of `file_size` bytes. Every tensor range is checked against it.
inline Table table(const uint8_t* head, size_t head_len, uint64_t file_size) {
  if (!is_gguf(head, head_len)) throw std::runtime_error("not a GGUF file");
  detail::Cursor c{head + 4, head + head_len};
  const uint32_t version = c.get<uint32_t>();
  if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF version");
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  uint64_t alignment = 32;
  Table t;
  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string key(c.str());
    const uint32_t type = c.get<uint32_t>();
    if (type == 8) {
      t.kv[key] = std::string(c.str());
    } else if (type == 4 && key == "general.alignment") {
      alignment = c.get<uint32_t>();
    } else {
      const size_t n = detail::scalar_size(type);  // throws on arrays
      c.need(n);
      c.p += n;
    }
  }
  std::vector<std::pair<std::string, Slot>> infos;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    const std::string name(c.str());
    const uint32_t nd = c.get<uint32_t>();
    if (nd < 1 || nd > 4) throw std::runtime_error("bad GGUF tensor rank: " + name);
    Slot s;
    s.shape.resize(nd);
    uint64_t values = 1;
    for (uint32_t d = 0; d < nd; ++d) {
      const uint64_t n = c.get<uint64_t>();
      if (n < 1 || values > file_size / n) throw std::runtime_error("bad GGUF shape: " + name);
      values *= n;
      s.shape[nd - 1 - d] = (int64_t)n;
    }
    s.type = c.get<uint32_t>();
    const uint64_t width = s.type == 0 || s.type == 26 ? 4 : s.type == 1 || s.type == 25 || s.type == 30 ? 2
                                                          : s.type == 24                             ? 1
                                                                                                     : 0;
    if (!width) throw std::runtime_error("unsupported GGUF tensor type: " + name);
    s.nbytes = values * width;
    s.offset = c.get<uint64_t>();
    infos.emplace_back(name, std::move(s));
  }
  if (!alignment) throw std::runtime_error("bad GGUF alignment");
  const uint64_t data = ((uint64_t)(c.p - head) + alignment - 1) / alignment * alignment;
  for (auto& [name, s] : infos) {
    if (data > file_size || s.offset > file_size - data || s.nbytes > file_size - data - s.offset)
      throw std::runtime_error("GGUF tensor outside the file: " + name);
    s.offset += data;
    t.tensors[name] = std::move(s);
  }
  return t;
}

}  // namespace turbo_gguf
