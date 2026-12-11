// Host-side scheduling helpers for autoregressive decoding.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <utility>
#include <vector>

namespace vc::ar {

// True when every entry with a sequence number < fence has been read, given that every entry < done has been read.
// 32-bit sequence numbers wrap; the difference is compared as a signed value (valid while fewer than 2^31 entries
// separate the two).
inline bool seq_reached(uint32_t fence, uint32_t done) { return static_cast<int32_t>(fence - done) <= 0; }

class BucketTable {
 public:
  // `want`: requested bucket sizes in any order (duplicates allowed); entries outside [1, max_rows] are dropped,
  // and max_rows itself is always a bucket (so any live row count up to max_rows has one).
  void init(const std::vector<int>& want, int max_rows) {
    b_.clear();
    for (int b : want)
      if (b >= 1 && b <= max_rows) b_.push_back(b);
    std::sort(b_.begin(), b_.end());
    b_.erase(std::unique(b_.begin(), b_.end()), b_.end());
    if (b_.empty() || b_.back() < max_rows) b_.push_back(max_rows);
  }
  // Row compaction: the smallest bucket that holds n rows, -1 if none.
  int bucket_for(int n) const {
    for (int b : b_)
      if (b >= n) return b;
    return -1;
  }
  // Index of a bucket in list() (the graph index), or size() when it is not a bucket.
  size_t index_of(int bucket) const { return static_cast<size_t>(std::find(b_.begin(), b_.end(), bucket) - b_.begin()); }
  const std::vector<int>& list() const { return b_; }
  size_t size() const { return b_.size(); }
  int operator[](size_t i) const { return b_[i]; }

 private:
  std::vector<int> b_;
};

class SlotTable {
 public:
  // Slots 0 .. n-1 free; pop() hands them out 0, 1, 2, ... (a stack, so a released slot is reused first).
  void init(int n) {
    free_.clear();
    fenced_.clear();
    for (int s = n - 1; s >= 0; --s) free_.push_back(s);
  }
  size_t free_count() const { return free_.size(); }
  size_t fenced_count() const { return fenced_.size(); }
  bool empty() const { return free_.empty(); }
  int pop() {
    const int s = free_.back();
    free_.pop_back();
    return s;
  }
  // The slot's row left; queued work with sequence numbers < fence may still use it.
  void release_after(int slot, uint32_t fence) { fenced_.emplace_back(slot, fence); }
  // Every entry with a sequence number < done has been read: return the slots whose fence is reached, in release
  // order, calling on_free(slot) for each just before it goes back on the free list.
  template <class F>
  void release_ready(uint32_t done, F&& on_free) {
    for (auto it = fenced_.begin(); it != fenced_.end();) {
      if (seq_reached(it->second, done)) {
        const int s = it->first;
        on_free(s);
        free_.push_back(s);
        it = fenced_.erase(it);
      } else {
        ++it;
      }
    }
  }

 private:
  std::vector<int> free_;
  std::vector<std::pair<int, uint32_t>> fenced_;  // (slot, every entry with seq < this must be read first)
};

// Wait until done() (a run-ahead entry in mapped host memory is complete).
//   block = false: one check, no wait.
//   Phase 1: up to `spins` checks with a pause instruction between them; every 256 checks, interrupt() may end the
//            wait early (returns 0).
//   Phase 2: until done: interrupt() -> 0; failed() (e.g. the stream drained without completing the entry) and still
//            not done -> -1; stall(elapsed) is called once after `stall_after`; sleep `sleep_ns` between checks.
// Returns 1 when done.
template <class Done, class Interrupt, class Failed, class Stall>
int wait_ring(Done&& done, bool block, Interrupt&& interrupt, Failed&& failed, Stall&& stall, int spins = 20000,
              long sleep_ns = 20000, std::chrono::nanoseconds stall_after = std::chrono::seconds(1)) {
  if (done()) return 1;
  if (!block) return 0;
  for (int i = 0; i < spins; ++i) {
    if (done()) return 1;
    if ((i & 255) == 255 && interrupt()) return 0;
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
  const timespec ts{0, sleep_ns};
  const auto t0 = std::chrono::steady_clock::now();
  bool traced = false;
  while (!done()) {
    if (interrupt()) return 0;
    if (failed() && !done()) return -1;
    if (!traced && std::chrono::steady_clock::now() - t0 > stall_after) {
      traced = true;
      stall();
    }
    nanosleep(&ts, nullptr);
  }
  return 1;
}

}  // namespace vc::ar
