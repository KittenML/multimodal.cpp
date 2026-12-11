// vc/registry.h: the model registry and lane tables (see config/lanes.json).
//
// lanes.json records, per (model, lane, mode), which backend serves it, its precision tier, and the evidence key
// that documents the choice. A skipped soft dependency is recorded as status "skipped" with a
// reason. Lookup order: exact (model, lane, mode); then (model, lane, "default"); then (model, "*", mode); then
// (model, "*", "default"). Entries with status other than "active" never resolve.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "vc/model.h"
#include "vc/status.h"

namespace vc {

struct LaneEntry {
  std::string model;       // plugin name
  std::string lane;        // e.g. "nvidia-rtx3060", "amd-rx7900xtx", "cpu-zen2-6c", "android-arm64", "*"
  std::string mode;        // e.g. "default", "stream", "p-int8"
  std::string backend;     // e.g. "kt2n", "vck-cuda", "vck-hip", "cpu-avx2", "ort-cpu", "ggml-cpu", "qnn"
  std::string tier;        // "X" or "P"
  std::string precision;   // e.g. "fp32", "bf16", "tern2+bf16", "q8_0"
  std::string evidence;    // public benchmark evidence identifier, when available
  std::string status;      // "active" | "skipped" | "disabled"
  std::string reason;      // why skipped / disabled
  std::string options_json = "{}";  // backend options merged under the model's own options
};

class LanesTable {
 public:
  // Parses lanes.json text. Unknown keys are kept out (warning in `warnings`), a missing required key is an error.
  static Status parse(std::string_view json, LanesTable* out, std::vector<std::string>* warnings = nullptr);
  static Status load_file(const std::string& path, LanesTable* out, std::vector<std::string>* warnings = nullptr);
  // The built-in table compiled into the library (core/src/registry/lanes_builtin.cc).
  static const LanesTable& builtin();

  const LaneEntry* resolve(std::string_view model, std::string_view lane, std::string_view mode) const;
  const std::vector<LaneEntry>& entries() const { return entries_; }
  void add(LaneEntry e) { entries_.push_back(std::move(e)); }

  static std::string to_json(const LaneEntry& e);

 private:
  std::vector<LaneEntry> entries_;
};

// The compiled-in plugins.
class ModelRegistry {
 public:
  static ModelRegistry& instance();
  void add(ModelPlugin* plugin);  // duplicates by name are ignored
  ModelPlugin* find(std::string_view name) const;
  const std::vector<ModelPlugin*>& plugins() const { return plugins_; }

 private:
  ModelRegistry();
  std::vector<ModelPlugin*> plugins_;
};

// Lane key of this process's device: "nvidia-<gpu>", "amd-<gpu>", "cpu-<isa>" (core/src/platform).
std::string detect_lane(int32_t device_kind, int32_t device);

}  // namespace vc
