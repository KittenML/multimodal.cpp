#pragma once

#include "ggml_cpu_backend.h"

#include <ggml.h>
#include <ggml-backend.h>

#if defined(__linux__) && !defined(__ANDROID__)
#include <sched.h>

#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#endif

namespace vc::media {

// Keeps each CPU thread on its own core. A container's CPUs can be scattered over a large host, where Linux leaves two
// threads on the two hardware threads of one core while other cores idle (256x256 on 16 such cores: 20.4 s, bound 12.1 s).
#if defined(__linux__) && !defined(__ANDROID__)
class CoreBinding {
 public:
  explicit CoreBinding(ggml_backend_t backend) {
    if (!is_cpu_backend(backend)) return;
    static const auto cores = threads_persist(backend) ? shared_cores() : Cores();
    if (cores.empty() || sched_getaffinity(0, sizeof(caller_), &caller_) != 0) return;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false), nullptr, true}), &ggml_free);
    if (!context) return;
    bound_ = true;
    auto* graph = ggml_new_graph_custom(context.get(), 1, false);
    ggml_build_forward_expand(graph, ggml_custom_4d(context.get(), GGML_TYPE_I8, 1, 1, 1, 1, nullptr, 0, bind,
                                                    GGML_N_TASKS_MAX, const_cast<Cores*>(&cores)));
    ggml_backend_graph_compute(backend, graph);
  }
  CoreBinding(const CoreBinding&) = delete;
  CoreBinding& operator=(const CoreBinding&) = delete;
  ~CoreBinding() {
    if (bound_) sched_setaffinity(0, sizeof(caller_), &caller_);
  }

 private:
  using Cores = std::vector<cpu_set_t>;

  // Only one thread per core is bound: fewer threads would pile onto the first cores of a machine that runs two servers.
  static void bind(ggml_tensor*, int thread, int threads, void* data) {
    const auto& cores = *static_cast<const Cores*>(data);
    if (size_t(threads) == cores.size()) sched_setaffinity(0, sizeof(cpu_set_t), &cores[thread]);
  }

  // OpenMP keeps its threads between graphs, and so does the CPU backend of tools/ggml_cpu_barrier_sleep.patch, which
  // says so with KEPT_THREADS. Plain GGML's own pool starts new ones, which would all inherit the caller's core.
  static bool threads_persist(ggml_backend_t backend) {
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    const auto features = reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
    for (auto* feature = features ? features(reg) : nullptr; feature && feature->name; ++feature)
      if (std::string_view(feature->name) == "OPENMP" || std::string_view(feature->name) == "KEPT_THREADS") return true;
    return false;
  }

  // The CPUs of every core this process may use, or nothing when no core offers it two.
  static Cores shared_cores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return {};
    std::map<std::string, cpu_set_t> cores;
    bool shared = false;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &allowed)) continue;
      std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
      std::string siblings;
      if (!std::getline(file, siblings)) return {};
      auto [core, added] = cores.try_emplace(siblings);
      if (added) CPU_ZERO(&core->second);
      CPU_SET(cpu, &core->second);
      shared |= !added;
    }
    Cores result;
    if (shared) for (const auto& [siblings, cpus] : cores) result.push_back(cpus);
    return result;
  }

  cpu_set_t caller_;
  bool bound_ = false;
};
#else
struct CoreBinding {
  explicit CoreBinding(ggml_backend_t) {}
};
#endif

}  // namespace vc::media
