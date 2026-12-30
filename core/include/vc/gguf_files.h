// vc/gguf_files.h: files carried inside a GGUF, in audio.cpp's embedded-files convention: the metadata keys
// audiocpp.embedded_files.names (strings), .offsets (uint64, one more than names) and .data (uint8).
// tools/sidecars_to_gguf.py writes such packs, so that the model repository holds GGUF files only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "file_range.h"

namespace vc {

// Copies the embedded file `name` of the GGUF `pack` into `out`. `name` is only looked up: it never names a path to
// write. Throws std::runtime_error when `pack` is not such a GGUF, is cut short or has no such file.
inline void extract_gguf_file(const std::filesystem::path& pack, const std::string& name,
                              const std::filesystem::path& out) {
  std::ifstream in(pack, std::ios::binary);
  const auto fail = [&](const std::string& why) -> std::runtime_error {
    return std::runtime_error(why + " in " + pack.string());
  };
  if (!in) throw fail("cannot read");
  const auto size = static_cast<uint64_t>(std::filesystem::file_size(pack));
  const auto take = [&](void* to, uint64_t n) {
    if (!in.read(static_cast<char*>(to), static_cast<std::streamsize>(n))) throw fail("truncated GGUF");
  };
  const auto u32 = [&] { uint32_t v; take(&v, 4); return v; };
  const auto u64 = [&] { uint64_t v; take(&v, 8); return v; };
  const auto skip = [&](uint64_t n) {
    const auto at = static_cast<uint64_t>(in.tellg());
    if (n > size || at > size - n) throw fail("truncated GGUF");
    in.seekg(static_cast<std::streamoff>(n), std::ios::cur);
  };
  const auto text = [&] {
    const auto n = u64();
    if (n > size) throw fail("truncated GGUF");
    std::string s(static_cast<size_t>(n), '\0');
    take(s.data(), n);
    return s;
  };
  const auto width = [&](uint32_t type) -> uint64_t {  // bytes of a scalar GGUF value type
    constexpr uint64_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type > 12 || !widths[type]) throw fail("unknown GGUF value type");
    return widths[type];
  };

  char magic[4];
  take(magic, 4);
  const auto version = u32();
  if (std::string(magic, 4) != "GGUF" || (version != 2 && version != 3)) throw fail("not a GGUF file");
  u64();  // tensor count: the files are metadata
  const auto entries = u64();
  std::vector<std::string> names;
  std::vector<uint64_t> offsets;
  std::streamoff data = -1;
  uint64_t bytes = 0;
  for (uint64_t i = 0; i < entries; ++i) {
    const auto key = text();
    const auto type = u32();
    if (type == 8) {
      text();
    } else if (type != 9) {
      skip(width(type));
    } else {
      const auto item = u32();
      const auto count = u64();
      if (count > size) throw fail("truncated GGUF");
      if (item == 8) {
        for (uint64_t k = 0; k < count; ++k) {
          auto value = text();
          if (key == "audiocpp.embedded_files.names") names.push_back(std::move(value));
        }
      } else if (key == "audiocpp.embedded_files.offsets" && item == 10) {
        for (uint64_t k = 0; k < count; ++k) offsets.push_back(u64());
      } else {
        if (key == "audiocpp.embedded_files.data" && item == 0) {
          data = in.tellg();
          bytes = count;
        }
        skip(count * width(item));
      }
    }
  }
  if (data < 0 || offsets.size() != names.size() + 1) throw fail("no embedded files");
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) throw fail("no embedded file '" + name + "'");
  const auto index = static_cast<size_t>(found - names.begin());
  const auto begin = offsets[index], end = offsets[index + 1];
  if (begin > end || end > bytes) throw fail("bad embedded file range");
  const FileRange file(pack);
  std::ofstream to(out, std::ios::binary | std::ios::trunc);
  std::vector<char> block(1 << 20);
  for (uint64_t at = begin; at < end;) {
    const auto step = static_cast<size_t>(std::min<uint64_t>(end - at, block.size()));
    if (file.read(static_cast<uint64_t>(data) + at, block.data(), step) != step) throw fail("truncated GGUF");
    to.write(block.data(), static_cast<std::streamsize>(step));
    at += step;
  }
  to.close();
  if (!to) throw std::runtime_error("cannot write " + out.string());
}

}  // namespace vc
