// Where the metadata JSON and the data area of an engine file are. Two containers hold the same two byte ranges:
//   *.kt2n  the 64-byte header (include/kt2n/engine_file.h)
//   *.gguf  written by tools/kt2n_to_gguf.py: KV "kt2n.format" = the .kt2n magic, KV "kt2n.meta" = the JSON,
//           tensor data section = the .kt2n data area byte for byte (general.alignment 4096)
// Segment offsets and hashes in the JSON therefore mean the same in both.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../../../../turbo/gguf_read.h"  // header-only GGUF cursor

namespace kt2n::container {

struct Layout {
  uint64_t meta_off = 0, meta_len = 0, data_off = 0, data_len = 0;
};

inline bool is_gguf(const void* p, uint64_t size) { return turbo_gguf::is_gguf(p, size); }

// Throws std::runtime_error.
inline Layout gguf_layout(const uint8_t* base, uint64_t size, std::string_view format) {
  if (!is_gguf(base, size)) throw std::runtime_error("not a GGUF file");
  turbo_gguf::detail::Cursor c{base + 4, base + size};
  const uint32_t version = c.get<uint32_t>();
  if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF version");
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  Layout l;
  std::string_view got;
  uint32_t alignment = 0;
  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string_view key = c.str();
    const uint32_t type = c.get<uint32_t>();
    if (type == 8) {
      const std::string_view v = c.str();
      if (key == "kt2n.format") got = v;
      if (key == "kt2n.meta") {
        l.meta_off = static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(v.data()) - base);
        l.meta_len = v.size();
      }
    } else if (type == 4 && key == "general.alignment") {
      alignment = c.get<uint32_t>();
    } else {  // the converter writes no other value types; arrays throw here
      const size_t n = turbo_gguf::detail::scalar_size(type);
      c.need(n);
      c.p += n;
    }
  }
  if (got != format) throw std::runtime_error("GGUF kt2n.format is not " + std::string(format));
  if (!l.meta_len || alignment != 4096) throw std::runtime_error("GGUF lacks kt2n.meta or general.alignment 4096");
  for (uint64_t i = 0; i < n_tensors; ++i) {  // skip the tensor table: the JSON holds offsets and hashes
    c.str();
    const uint32_t nd = c.get<uint32_t>();
    if (nd > 4) throw std::runtime_error("bad GGUF tensor rank");
    for (uint32_t d = 0; d < nd; ++d) c.get<uint64_t>();
    c.get<uint32_t>();
    c.get<uint64_t>();
  }
  l.data_off = (static_cast<uint64_t>(c.p - base) + 4095) / 4096 * 4096;
  if (l.data_off > size || (size - l.data_off) % 4096) throw std::runtime_error("truncated GGUF data");
  l.data_len = size - l.data_off;
  return l;
}

// Either container, for readers of an already verified file (the S3Gen render stages).
inline Layout layout(const uint8_t* base, uint64_t size, std::string_view format) {
  if (is_gguf(base, size)) return gguf_layout(base, size, format);
  if (size < 64 || std::memcmp(base, format.data(), 8) != 0) throw std::runtime_error("not a " + std::string(format) + " file");
  Layout l;
  uint64_t file_len;
  std::memcpy(&l.meta_off, base + 16, 8);
  std::memcpy(&l.meta_len, base + 24, 8);
  std::memcpy(&l.data_off, base + 32, 8);
  std::memcpy(&l.data_len, base + 40, 8);
  std::memcpy(&file_len, base + 48, 8);
  if (file_len != size || l.meta_off != 64 || l.meta_len > size - 64 || l.data_off > size)
    throw std::runtime_error(std::string(format) + " header mismatch");
  return l;
}

}  // namespace kt2n::container
