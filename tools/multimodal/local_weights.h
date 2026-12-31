#pragma once

#include <cstdint>
#include <istream>
#include <string>
#include <string_view>

namespace mm {

struct LocalMetadata {
  std::string precision;
  std::string other_architecture = {};
};

// A local GGUF may have no precision metadata or use another converter's conventions.
// Only diagnose an explicit conflict. Leave file validation and unknown types to the runner.
inline LocalMetadata local_metadata(std::istream& in, std::string_view architecture) {
  const auto get = [&](auto& x) { return bool(in.read(reinterpret_cast<char*>(&x), sizeof x)); };
  const auto text = [&](std::string& s) {
    uint64_t size;
    if (!get(size) || size > 128) return false;
    s.resize(static_cast<size_t>(size));
    return bool(in.read(s.data(), static_cast<std::streamsize>(size)));
  };
  // A seek discards the read buffer. Most metadata entries are just a few bytes.
  const auto skip = [&](uint64_t n) {
    if (n > 4096) return bool(in.seekg(static_cast<std::streamoff>(n), std::ios::cur));
    in.ignore(static_cast<std::streamsize>(n));
    return in.gcount() == static_cast<std::streamsize>(n);
  };
  char magic[4];
  uint32_t version;
  uint64_t tensors, entries;
  if (!get(magic) || std::string(magic, 4) != "GGUF" || !get(version) || (version != 2 && version != 3) ||
      !get(tensors) || !tensors || !get(entries) || entries > 4096)
    return {};

  // The two numbering schemes differ for Q4_K and BF16 (tools/gguf_retype.py).
  struct Type { const char* tag; uint32_t whisper, general; };
  static constexpr Type types[] = {{"f32", 0, 0}, {"f16", 1, 1}, {"q8_0", 7, 7}, {"q4_k", 12, 14}, {"bf16", 24, 32}};
  bool matched = false, uncertain = false;
  const Type *ftype = nullptr, *file_type = nullptr;
  for (uint64_t i = 0; i < entries; ++i) {
    std::string key;
    uint32_t kind;
    if (!text(key) || !get(kind)) return {};
    if (key == "general.architecture") {
      std::string arch;
      if (matched || kind != 8 || !text(arch) || arch.empty()) return {};
      if (arch != architecture) return {{}, arch};
      matched = true;
      continue;
    }
    if ((architecture == "whisper" && key == "whisper.ftype") || key == "general.file_type") {
      // An unknown precision does not rule out an architecture field later in the file.
      const bool local = key == "whisper.ftype";
      auto& declared = local ? ftype : file_type;
      if (!declared && kind == (local ? 5u : 4u)) {
        uint32_t value;
        if (!get(value)) return {};
        for (const auto& type : types)
          if (value == (local ? type.whisper : type.general)) declared = &type;
        if (!declared) uncertain = true;
        continue;
      }
      uncertain = true;
    }
    // Skip unrelated fields without allocating their contents or reading tensor data.
    constexpr unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t count = 1;
    if (kind == 9 && (!get(kind) || !get(count))) return {};
    if (kind > 12 || kind == 9) return {};
    if (kind == 8) {
      if (count > 65536) return {};
      for (uint64_t j = 0; j < count; ++j) {
        uint64_t n;
        if (!get(n) || n > (1u << 28) || !skip(n)) return {};
      }
    } else {
      // Multilingual Kokoro embeds about 38 MB of language files as a byte array.
      if (count > (1u << 27) / widths[kind] || !skip(count * widths[kind])) return {};
    }
  }
  if (!matched || uncertain || (ftype && file_type && ftype != file_type)) return {};
  const auto* declared = ftype ? ftype : file_type;
  // Q8_0 is a Whisper precision. Kokoro has no such tag to select or recommend.
  if (architecture == "kokoro_tts" && file_type && file_type->general == 7) return {};
  if (declared) return {declared->tag};
  // Kokoro packs from the converter omit general.file_type. Look at tensor
  // headers only. Float vectors also occur in reduced-precision packs.
  if (architecture != "kokoro_tts" || tensors > 4096) return {};
  std::string precision = "f32";
  for (uint64_t i = 0; i < tensors; ++i) {
    std::string name;
    uint32_t dims, kind;
    uint64_t value;
    if (!text(name) || !get(dims) || dims > 4) return {};
    for (uint32_t j = 0; j < dims; ++j)
      if (!get(value)) return {};
    if (!get(kind) || !get(value)) return {};
    if (kind == 0) continue;
    const char* tag = kind == 1 ? "f16" : kind == 30 ? "bf16" : kind == 12 ? "q4_k" : nullptr;
    if (!tag || (precision != "f32" && precision != tag)) return {};
    precision = tag;
  }
  return {precision};
}

}  // namespace mm
