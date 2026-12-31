// Multimodal.cpp whisper CPU lane: pinned fork-join thread pool.
// Thread 0 is the calling thread; workers 1..n-1 are pinned to the given CPUs and
// spin briefly (decoder steps issue many short parallel regions) before sleeping on a futex.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

namespace vcw_cpu {

inline void pin_current_thread(int cpu) {
  if (cpu < 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

class ThreadPool {
 public:
  explicit ThreadPool(const std::vector<int>& cpus, int spin_us = 300) : cpus_(cpus), spin_us_(spin_us) {
    n_ = cpus_.empty() ? 1 : (int)cpus_.size();
    for (int t = 1; t < n_; ++t) workers_.emplace_back([this, t] { loop(t); });
  }
  ~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_acq_rel);
    gen_.notify_all();
    for (auto& w : workers_) w.join();
  }
  int size() const { return n_; }
  // Pin the calling (conductor) thread to cpus[0].
  void pin_caller() { if (!cpus_.empty()) pin_current_thread(cpus_[0]); }

  // Run fn(tid, n) on all n threads; returns when all are done.
  template <class F>
  void run(F&& fn) {
    if (n_ == 1) { fn(0, 1); return; }
    std::function<void(int, int)> f = fn;
    fn_ = &f;
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_acq_rel);
    gen_.notify_all();
    f(0, n_);
    while (done_.load(std::memory_order_acquire) != n_ - 1) _mm_pause();
    fn_ = nullptr;
  }

  // Static range split helper: [begin, end) for thread t of n over count items.
  static inline void split(int count, int t, int n, int& b, int& e) {
    int q = count / n, r = count % n;
    b = t * q + (t < r ? t : r);
    e = b + q + (t < r ? 1 : 0);
  }

 private:
  void loop(int t) {
    pin_current_thread(cpus_[t]);
    uint64_t seen = 0;  // not gen_: a worker that starts after the first run() must still take that job
    for (;;) {
      uint64_t g;
      auto start = std::chrono::steady_clock::now();
      int it = 0;
      while ((g = gen_.load(std::memory_order_acquire)) == seen) {
        _mm_pause();
        if ((++it & 255) == 0) {
          auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
          if (us > spin_us_) gen_.wait(seen, std::memory_order_acquire);
        }
      }
      seen = g;
      if (stop_.load(std::memory_order_acquire)) return;
      (*fn_)(t, n_);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }
  std::vector<int> cpus_;
  int n_ = 1;
  int spin_us_;
  std::vector<std::thread> workers_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> done_{0};
  std::atomic<bool> stop_{false};
  std::function<void(int, int)>* volatile fn_ = nullptr;
};

}  // namespace vcw_cpu
