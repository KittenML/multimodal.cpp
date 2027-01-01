// Whether one more Whisper context fits. whisper.cpp ignores a failed weight allocation and ggml then aborts the
// process, so this has to be answered before loading.
#pragma once

#include <algorithm>
#include <cstdint>
#include <istream>
#include <sstream>
#include <string>

namespace vc::whisper {

// Weights (FP16 widened to FP32 doubles them) plus 1 GiB for KV caches, compute buffers and the beam search's KV
// cache regrow, whose failure makes whisper.cpp free the context's state.
inline uint64_t context_bytes(uint64_t pack_bytes, bool widen) {
  return (widen ? 2 : 1) * pack_bytes + (uint64_t{1} << 30);
}

// The KV cache one more beam needs: 10 MiB for Turbo's 4 text layers of width 1280.
inline uint64_t beam_cache_bytes(int text_layers, int text_state) {
  return static_cast<uint64_t>(text_layers) * static_cast<uint64_t>(text_state) * 2048;
}

// Linux: MemAvailable, capped by what a cgroup v2 limit leaves (file cache is reclaimable). Unreadable inputs do not
// limit. shortcut: only the cgroup at the mount root (a container's own); no v1 or nested limits.
inline uint64_t available_host_bytes(std::istream& meminfo, std::istream& cgroup_max, std::istream& cgroup_current,
                                     std::istream& cgroup_stat) {
  uint64_t available = UINT64_MAX, value = 0;
  std::string key;
  for (std::string line; std::getline(meminfo, line);) {
    std::istringstream fields(line);
    if (fields >> key >> value && key == "MemAvailable:") available = value * 1024;
  }
  uint64_t max = 0, current = 0, cache = 0;
  if (cgroup_max >> max && cgroup_current >> current) {  // "max" (no limit) does not parse
    while (cgroup_stat >> key >> value)
      if (key == "inactive_file" || key == "active_file") cache += value;
    const uint64_t used = current - std::min(current, cache);
    available = std::min(available, max - std::min(max, used));
  }
  return available;
}

}  // namespace vc::whisper
