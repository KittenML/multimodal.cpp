// The CPUs this process may use: those in its affinity mask (a CPU set, taskset) and no more than a container's CPU
// quota (cgroup v1 or v2) pays for, which hides no CPU. An engine that chooses its own thread count never takes more;
// a thread count that the user set wins. Header only, so that engines built on their own can include it.
#pragma once

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace vc::platform {

// `cpus` within the CPU quota of this process's groups, part of a CPU counted as one: under a quota of 1.5 two threads
// finish sooner than one. `root` holds proc/ and sys/ (tests give their own).
inline unsigned cpus_within_quota(unsigned cpus, const std::filesystem::path& root = "/") {
#if defined(__linux__)
  std::ifstream groups(root / "proc/self/cgroup");
  // "0::/group" is cgroup v2 and "4:cpu,cpuacct:/group" the CPU controller of v1. A container's own group is often the
  // mount root, so the root is always read.
  std::string line = "0::/";
  do {
    const auto controllers = line.find(':') + 1, group = line.find(':', controllers) + 1;
    if (!controllers || !group) continue;
    const bool v2 = group == controllers + 1;
    if (!v2 && ("," + line.substr(controllers, group - 1 - controllers) + ",").find(",cpu,") == std::string::npos) continue;
    const auto top = root / (v2 ? "sys/fs/cgroup" : "sys/fs/cgroup/cpu");
    // The limits of the groups above also hold.
    for (auto path = std::filesystem::path(line.substr(group)).relative_path();; path = path.parent_path()) {
      long long quota = 0, period = 0;  // "max" and -1 mean no limit
      if (v2) {
        std::ifstream(top / path / "cpu.max") >> quota >> period;
      } else {
        std::ifstream(top / path / "cpu.cfs_quota_us") >> quota;
        std::ifstream(top / path / "cpu.cfs_period_us") >> period;
      }
      if (quota > 0 && period > 0)
        cpus = unsigned(std::min<long long>(cpus, std::max(1LL, (quota + period - 1) / period)));
      if (path.empty()) break;
    }
  } while (std::getline(groups, line));
#else
  (void)root;
#endif
  return cpus;
}

// CPUs in the affinity mask; every CPU where the system has no mask.
inline unsigned affinity_cpus() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return std::max(1, CPU_COUNT(&set));
#endif
  return std::max(1u, std::thread::hardware_concurrency());
}

inline unsigned usable_cpus() { return cpus_within_quota(affinity_cpus()); }

// Every CPU of the computer, those this process may not use too.
inline unsigned online_cpus() {
#if defined(__linux__)
  if (const long n = sysconf(_SC_NPROCESSORS_ONLN); n > 0) return unsigned(n);
#endif
  return std::max(1u, std::thread::hardware_concurrency());
}

// The count an engine takes by its own rule (half the cores, at most 16, ...), within a CPU set or quota. Without one
// the rule's count stays as it is, also where it is more than the computer has.
inline int within_cpu_limit(int threads) {
  const unsigned usable = usable_cpus();
  return usable < online_cpus() ? std::min(threads, int(usable)) : threads;
}

}  // namespace vc::platform
