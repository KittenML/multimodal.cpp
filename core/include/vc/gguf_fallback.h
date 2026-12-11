// vc/gguf_fallback.h: a hand-tuned route reads only some GGUF weight types. When a pack holds another type (bf16,
// q4_k, ...) the route must not refuse or misread it: it hands the load to the model's GGML graph plugin, which reads
// every ggml type, and says so on stderr (one JSON line).
#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <set>
#include <string>

#include "vc/model.h"
#include "vc/registry.h"

namespace vc {

// ggml type ids of the tensors in a GGUF header. Empty when `path` is not a readable GGUF v2/v3 file.
inline std::set<uint32_t> gguf_tensor_types(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  const auto get = [&in](auto& value) { return static_cast<bool>(in.read(reinterpret_cast<char*>(&value), sizeof(value))); };
  const auto text = [&]() {
    uint64_t n = 0;
    if (!get(n) || n > (1ull << 40)) return false;
    in.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    return static_cast<bool>(in);
  };
  constexpr int kScalar[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // GGUF value types 0..12; 8 string, 9 array
  std::function<bool(uint32_t)> skip = [&](uint32_t kind) -> bool {
    if (kind > 12) return false;
    if (kind == 8) return text();
    if (kind == 9) {
      uint32_t item = 0;
      uint64_t count = 0;
      if (!get(item) || !get(count) || item > 12 || item == 9) return false;
      if (item != 8) {
        in.seekg(static_cast<std::streamoff>(count * kScalar[item]), std::ios::cur);
        return static_cast<bool>(in);
      }
      for (uint64_t i = 0; i < count; ++i)
        if (!text()) return false;
      return true;
    }
    in.seekg(kScalar[kind], std::ios::cur);
    return static_cast<bool>(in);
  };
  char magic[4];
  uint32_t version = 0;
  uint64_t tensors = 0, entries = 0;
  std::set<uint32_t> types;
  if (!in.read(magic, 4) || std::string(magic, 4) != "GGUF" || !get(version) || (version != 2 && version != 3) ||
      !get(tensors) || !get(entries))
    return types;
  for (uint64_t i = 0; i < entries; ++i) {
    uint32_t kind = 0;
    if (!text() || !get(kind) || !skip(kind)) return {};
  }
  for (uint64_t i = 0; i < tensors; ++i) {
    uint32_t dims = 0, type = 0;
    uint64_t offset = 0;
    if (!text() || !get(dims) || dims > 8) return {};
    in.seekg(static_cast<std::streamoff>(dims) * 8, std::ios::cur);
    if (!get(type) || !get(offset)) return {};
    types.insert(type);
  }
  return types;
}

// True when the pack at ctx.desc->pack is a GGUF holding a tensor type outside `supported`, or holding none of the
// `required` types (for a route whose matrices must be one of them: F32 norms alone do not make a pack it can read),
// and the plugin `fallback` is built in.
// Then *status and *out hold the result of loading the pack through that plugin.
inline bool load_graph_fallback(const LoadContext& ctx, std::initializer_list<uint32_t> supported, const char* model,
                                const char* fallback, Status* status, std::unique_ptr<ModelInstance>* out,
                                std::initializer_list<uint32_t> required = {}) {
  const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
  if (pack.size() < 5 || pack.compare(pack.size() - 5, 5, ".gguf") != 0) return false;
  uint32_t unsupported = UINT32_MAX;
  const std::set<uint32_t> found = gguf_tensor_types(pack);
  if (found.empty()) return false;
  if (required.size()) {
    bool any = false;
    for (const uint32_t need : required) any = any || found.count(need);
    if (!any) unsupported = *required.begin();
  }
  for (const uint32_t type : found) {
    bool known = false;
    for (const uint32_t ok : supported) known = known || ok == type;
    if (!known) unsupported = type;
  }
  if (unsupported == UINT32_MAX) return false;
  ModelPlugin* plugin = ModelRegistry::instance().find(fallback);
  if (!plugin) return false;  // the caller then reports its own error for the type
  std::fprintf(stderr,
               "{\"event\":\"route_fallback\",\"model\":\"%s\",\"detail\":\"GGUF weight type %u does not match what the "
               "hand-tuned route reads; using the GGML graph route (%s)\"}\n",
               model, unsupported, fallback);
  *status = plugin->load(ctx, out);
  return true;
}

}  // namespace vc
