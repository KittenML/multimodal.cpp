// A few threads that share short jobs. They spin for the next job inside a Session and sleep outside one, because the
// transducer search hands out thousands of jobs of a few microseconds each.
#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mm_gigaam {

class Team {
 public:
  explicit Team(int threads) : size_(threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this, i] { serve(i); });
  }
  ~Team() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& worker : workers_) worker.join();
  }
  Team(const Team&) = delete;
  Team& operator=(const Team&) = delete;

  int size() const { return size_; }

  // Wakes the threads for a series of jobs. A second session waits for the first one's end.
  class Session {
   public:
    explicit Session(Team& team) : turn_(team.session_), team_(team) {
      {
        std::lock_guard lock(team.mutex_);
        team.open_ = true;
      }
      team.wake_.notify_all();
    }
    ~Session() { team_.open_.store(false, std::memory_order_release); }
    // Runs job(thread) on every thread of the team, this one included, and waits for all of them.
    template <typename Job>
    void run(const Job& job) {
      Team& t = team_;
      if (t.size_ == 1) return job(0);
      t.call_ = [](const void* context, int thread) { (*static_cast<const Job*>(context))(thread); };
      t.context_ = &job;
      t.left_.store(t.size_ - 1, std::memory_order_relaxed);
      t.round_.fetch_add(1, std::memory_order_release);
      job(0);
      for (int spins = 0; t.left_.load(std::memory_order_acquire) > 0;) relax(spins);
    }

   private:
    std::lock_guard<std::mutex> turn_;
    Team& team_;
  };

 private:
  static void relax(int& spins) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ volatile("yield");
#endif
    if (++spins > 4096) std::this_thread::yield();  // more threads than free cores
  }

  void serve(int thread) {
    unsigned seen = 0;
    for (;;) {
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return stop_ || open_ || round_.load(std::memory_order_acquire) != seen; });
        if (stop_) return;
      }
      for (int spins = 0;;) {
        const unsigned round = round_.load(std::memory_order_acquire);
        if (round != seen) {
          seen = round;
          call_(context_, thread);
          left_.fetch_sub(1, std::memory_order_acq_rel);
          spins = 0;
        } else if (!open_.load(std::memory_order_acquire)) {
          break;
        } else {
          relax(spins);
        }
      }
    }
  }

  const int size_;
  std::vector<std::thread> workers_;
  std::mutex session_, mutex_;
  std::condition_variable wake_;
  std::atomic<bool> open_{false};
  bool stop_ = false;
  void (*call_)(const void*, int) = nullptr;
  const void* context_ = nullptr;
  std::atomic<unsigned> round_{0};
  std::atomic<int> left_{0};
};

}  // namespace mm_gigaam
