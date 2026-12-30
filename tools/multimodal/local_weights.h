#pragma once

#include <cstdint>
#include <istream>
#include <string>

namespace mm {

struct WhisperMetadata {
  std::string precision;
  bool other_architecture = false;
};

// A local GGUF may have no precision metadata or use another converter's conventions.
// Only diagnose an explicit conflict. Leave file validation and unknown types to the runner.
inline WhisperMetadata local_whisper_metadata(std::istream& in) {
  const auto get = [&](auto& x) { return bool(in.read(reinterpret_cast<char*>(&x), sizeof x)); };
  const auto text = [&](std::string& s) {
    uint64_t size;
    if (!get(size) || size > 128) return false;
    s.resize(static_cast<size_t>(size));
    return bool(in.read(s.data(), static_cast<std::streamsize>(size)));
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
  bool whisper = false, uncertain = false;
  const Type *ftype = nullptr, *file_type = nullptr;
  for (uint64_t i = 0; i < entries; ++i) {
    std::string key;
    uint32_t kind;
    if (!text(key) || !get(kind)) return {};
    if (key == "general.architecture") {
      std::string arch;
      if (whisper || kind != 8 || !text(arch) || arch.empty()) return {};
      if (arch != "whisper") return {{}, true};
      whisper = true;
      continue;
    }
    if (key == "whisper.ftype" || key == "general.file_type") {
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
    if (kind > 12 || kind == 9 || count > (1u << 24)) return {};
    if (kind == 8) {
      if (count > 65536) return {};
      for (uint64_t j = 0; j < count; ++j) {
        uint64_t n;
        if (!get(n) || n > (1u << 28) || !in.seekg(static_cast<std::streamoff>(n), std::ios::cur)) return {};
      }
    } else if (!in.seekg(static_cast<std::streamoff>(count * widths[kind]), std::ios::cur)) return {};
  }
  if (!whisper || uncertain || (ftype && file_type && ftype != file_type)) return {};
  const auto* declared = ftype ? ftype : file_type;
  return {declared ? declared->tag : ""};
}

}  // namespace mm
