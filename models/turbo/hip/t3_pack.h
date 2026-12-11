// T3 (GPT-2 medium) engine created from the weight pack: uploads the T3 tensors in turbo_t3.h's pointer order,
// creates the engine and sets the bundled voice prefix. Shared by the plugin (turbo_hip.cc) and the dev API.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tth {

class Pack;

struct T3Device {
  void* eng = nullptr;              // turbo_t3.h handle
  std::vector<void*> allocs;        // device weight copies
  uint64_t bytes = 0;               // device bytes (weights + KV pool)
  ~T3Device();
};

// kv_mb: KV pool budget (64-position pages of 12.6 MB). Returns false and sets *err on failure.
bool t3_from_pack(Pack& pk, int max_slots, int max_suffix, int max_rows, double kv_mb, bool graphs, T3Device* out,
                  std::string* err);

}  // namespace tth
