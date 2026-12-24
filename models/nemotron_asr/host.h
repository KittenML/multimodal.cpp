// Host-side work that the Nemotron ASR and diarization plugins do the same way.
#pragma once

#include "vc/model.h"
#include "vc/platform/cpu_features.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace mm_nemotron {

// One thread per physical core this process may run on, at most 16. Many cloud and ARM CPUs have one thread per core,
// where half the logical count would leave half of them idle. shortcut: a cgroup CPU quota without a CPU set is not
// read; set the threads option there.
inline int default_threads() {
  // One thread per physical core this process may run on. Many cloud and ARM CPUs have one thread per core, where
  // half the logical count would leave half of them idle. shortcut: a cgroup CPU quota without a CPU set is not
  // read; set the threads option there.
  int threads = static_cast<int>(std::thread::hardware_concurrency() / 2);
#ifdef __linux__
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
    const std::vector<int>& core_of = vc::platform::cpu_topology().core_of;
    std::set<int> cores;
    int listed = 0;
    for (int cpu = 0; cpu < static_cast<int>(core_of.size()); ++cpu) {
      if (!CPU_ISSET(cpu, &cpus)) continue;
      cores.insert(core_of[cpu]);
      ++listed;
    }
    // A container that reports its own CPU count can allow CPUs the topology does not list.
    threads = listed == CPU_COUNT(&cpus) ? static_cast<int>(cores.size()) : std::min(threads, CPU_COUNT(&cpus));
  }
#endif
  return std::clamp(threads, 1, 16);
}

// Mono PCM in the request's format (MM_AUDIO_IN_PCM_F32 or _S16) as floats.
inline vc::Status append_pcm(int32_t format, const void* audio, size_t len, std::vector<float>* out) {
  const bool f32 = format == MM_AUDIO_IN_PCM_F32;
  const size_t bytes = f32 ? sizeof(float) : sizeof(int16_t);
  if ((!audio && len) || len % bytes) {
    return vc::Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron expects whole mono PCM samples", "audio");
  }
  out->resize(len / bytes);
  if (f32) {
    if (len) std::memcpy(out->data(), audio, len);
  } else {
    const auto* data = static_cast<const uint8_t*>(audio);
    for (size_t i = 0; i < out->size(); ++i) {
      (*out)[i] = static_cast<float>(static_cast<int16_t>(data[2 * i] | (data[2 * i + 1] << 8))) / 32768.f;
    }
  }
  if (!std::all_of(out->begin(), out->end(), [](float x) { return std::isfinite(x); })) {
    return vc::Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron audio contains nonfinite samples", "audio");
  }
  return vc::Status::Ok();
}

}  // namespace mm_nemotron
