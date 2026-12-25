#include "util.h"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace mm_kyutai {

std::vector<int> parse_cpus(const std::string& s) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t e = s.find(',', pos);
    if (e == std::string::npos) e = s.size();
    std::string tok = s.substr(pos, e - pos);
    if (!tok.empty()) {
      size_t dash = tok.find('-');
      if (dash != std::string::npos) {
        int a = std::atoi(tok.substr(0, dash).c_str()), b = std::atoi(tok.substr(dash + 1).c_str());
        for (int c = a; c <= b; ++c) out.push_back(c);
      } else {
        out.push_back(std::atoi(tok.c_str()));
      }
    }
    pos = e + 1;
  }
  return out;
}

void pin_this_thread(int cpu) {
  if (cpu < 0) return;
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
#if defined(__ANDROID__)
  sched_setaffinity(0, sizeof(set), &set);  // bionic has no pthread_setaffinity_np; 0 is the calling thread
#else
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
#elif defined(_WIN32)
  if (cpu < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
  }
#endif
}

Pool::Pool(int nthreads, std::vector<int> cpus) : n_(std::max(1, nthreads)), cpus_(std::move(cpus)) {
  for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { loop(i); });
}

Pool::~Pool() {
  stop_.store(true);
  gen_.fetch_add(1);
  for (auto& t : th_) t.join();
}

void Pool::run(const std::function<void(int, int)>& f) {
  if (!caller_pinned_ && !cpus_.empty()) {
    pin_this_thread(cpus_[0]);
    caller_pinned_ = true;
  }
  if (n_ == 1) {
    f(0, 1);
    return;
  }
  job_ = &f;
  pending_.store(n_ - 1, std::memory_order_relaxed);
  gen_.fetch_add(1, std::memory_order_release);
  f(0, n_);
  while (pending_.load(std::memory_order_acquire) != 0) _mm_pause();
  job_ = nullptr;
}

void Pool::loop(int i) {
  if (!cpus_.empty()) pin_this_thread(cpus_[i % cpus_.size()]);
  uint64_t seen = 0;  // every worker starts from generation 0, so a job posted before it started is still seen
  while (true) {
    auto spin_start = std::chrono::steady_clock::now();
    uint64_t g;
    int64_t it = 0;
    bool spinning = true;
    // Spin ~2 ms (a decode step issues its GEMVs back to back), then poll every 30 us, and after 50 ms of
    // idleness every 500 us, so an idle server does not burn its cores.
    while ((g = gen_.load(std::memory_order_acquire)) == seen) {
      if (spinning) {
        _mm_pause();
        if ((++it & 4095) == 0 && std::chrono::steady_clock::now() - spin_start > std::chrono::milliseconds(2))
          spinning = false;
        continue;
      }
      const auto idle = std::chrono::steady_clock::now() - spin_start;
      std::this_thread::sleep_for(idle > std::chrono::milliseconds(50) ? std::chrono::microseconds(500)
                                                                       : std::chrono::microseconds(30));
    }
    seen = g;
    if (stop_.load()) return;
    (*job_)(i, n_);
    pending_.fetch_sub(1, std::memory_order_release);
  }
}

}  // namespace mm_kyutai
