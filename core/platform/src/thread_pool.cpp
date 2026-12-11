// Multimodal.cpp L0 platform: CCX-aware spin thread pool. See thread_pool.h.
#include "vc/platform/thread_pool.h"

#include <algorithm>
#include <bit>
#include <string>
#include <chrono>
#include <cstdlib>
#include <sstream>

#include "vc/platform/cpu_features.h"

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace vc::platform {
namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

// Sleep while *addr == expected. A raw futex (not std::atomic::wait): libstdc++ 13's waiter-count
// fast path lost a wakeup here (worker asleep forever after the epoch moved; seen on the host).
// FUTEX_WAIT re-checks *addr atomically in the kernel, so a bump-then-wake can never be missed.
void futex_wait(std::atomic<uint32_t>* addr, uint32_t expected) {
#if defined(__linux__)
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
#else
  addr->wait(expected, std::memory_order_acquire);
#endif
}
void futex_wake_all(std::atomic<uint32_t>* addr) {
#if defined(__linux__)
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#else
  addr->notify_all();
#endif
}

void pin_current_thread(int cpu) {
#if defined(__linux__)
  if (cpu < 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
#if defined(__ANDROID__)
  sched_setaffinity(0, sizeof(set), &set);  // bionic has no pthread_setaffinity_np; pid 0 = calling thread
#else
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
#else
  (void)cpu;
#endif
}

}  // namespace

std::vector<int> parse_cpu_list(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    const auto dash = part.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::atoi(part.c_str()));
    } else {
      const int a = std::atoi(part.substr(0, dash).c_str()), b = std::atoi(part.substr(dash + 1).c_str());
      for (int i = a; i <= b; ++i) out.push_back(i);
    }
  }
  return out;
}

std::vector<int> plan_cpus(const PoolOptions& opt) {
  if (!opt.cpus.empty()) return opt.cpus;
  if (opt.placement == Placement::kNone) return {};
  const CpuTopology& t = cpu_topology();
  std::vector<int> order;  // physical cores in placement order
  if (opt.placement == Placement::kCompact || t.llc_groups.size() <= 1) {
    for (const auto& g : t.llc_groups)
      for (int c : g) order.push_back(c);
  } else {  // kSpread: round-robin over LLC groups
    size_t longest = 0;
    for (const auto& g : t.llc_groups) longest = std::max(longest, g.size());
    for (size_t i = 0; i < longest; ++i)
      for (const auto& g : t.llc_groups)
        if (i < g.size()) order.push_back(g[i]);
  }
  if (order.empty())
    for (size_t c = 0; c < t.cores.size(); ++c) order.push_back(int(c));
  std::vector<int> cpus;
  for (int c : order)  // primary threads first
    if (!t.cores[c].empty()) cpus.push_back(t.cores[c][0]);
  for (int c : order)  // then SMT siblings
    for (size_t s = 1; s < t.cores[c].size(); ++s) cpus.push_back(t.cores[c][s]);
  if (int(cpus.size()) > opt.n_threads) cpus.resize(opt.n_threads);
  return cpus;
}

namespace {
thread_local int tl_depth = 0;  // > 0 while this thread executes tasks of a pool job
}  // namespace

// Task claiming for parallel_for. kDynamic: one shared counter (any lane takes the next task). kAffine: every lane
// owns the contiguous range [l*n/L, (l+1)*n/L) and claims it from the front; a lane whose range is empty steals one
// task at a time from the BACK of another lane's range. With the same lane -> CPU mapping on every call, a lane keeps
// working on the same slice of time steps / columns from layer to layer, so activations it wrote stay in its own L2 /
// CCX L3 (dynamic claiming hands a slice to a random core, often on the other CCX). Output bits do not depend on the
// policy (outputs depend only on the task index).
namespace {
struct alignas(64) TaskRange {
  std::atomic<uint64_t> ne{0};  // low 32 bits: next (owner side), high 32 bits: end (thief side)
};
inline uint64_t pack_ne(uint64_t next, uint64_t end) { return (end << 32) | next; }
inline int64_t claim_front(TaskRange& r) {
  uint64_t v = r.ne.load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next = v & 0xffffffffu, end = v >> 32;
    if (next >= end) return -1;
    if (r.ne.compare_exchange_weak(v, pack_ne(next + 1, end), std::memory_order_relaxed)) return int64_t(next);
  }
}
inline int64_t claim_back(TaskRange& r) {
  uint64_t v = r.ne.load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next = v & 0xffffffffu, end = v >> 32;
    if (next >= end) return -1;
    if (r.ne.compare_exchange_weak(v, pack_ne(next, end - 1), std::memory_order_relaxed)) return int64_t(end - 1);
  }
}
// MM_POOL_SCHED=dynamic|affine overrides the caller's choice (screens); kAuto means dynamic.
int sched_override() {  // 0 none, 1 dynamic, 2 affine
  static const int v = [] {
    const char* e = std::getenv("MM_POOL_SCHED");
    if (!e) return 0;
    const std::string s(e);
    return s == "affine" ? 2 : s == "dynamic" ? 1 : 0;
  }();
  return v;
}
bool use_affine(vc::platform::Sched sched) {
  const int m = sched_override();
  if (m) return m == 2;
  return sched == vc::platform::Sched::kAffine;
}
}  // namespace

struct ThreadPool::Job {
  void* ctx = nullptr;
  Trampoline tr = nullptr;
  int64_t n_tasks = 0;
  bool spmd = false;
  bool affine = false;
  int n_lanes = 1;
  alignas(64) std::atomic<int64_t> next{0};
  alignas(64) std::atomic<int> helpers_left{0};
  TaskRange ranges[64];
  // Runs this lane's share of a parallel_for job.
  void work(int lane) {
    if (!affine) {
      for (;;) {
        const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_tasks) break;
        tr(ctx, i, lane, n_lanes);
      }
      return;
    }
    for (int64_t i; (i = claim_front(ranges[lane])) >= 0;) tr(ctx, i, lane, n_lanes);
    for (int k = 1; k < n_lanes; ++k) {
      TaskRange& victim = ranges[(lane + k) % n_lanes];
      for (int64_t i; (i = claim_back(victim)) >= 0;) tr(ctx, i, lane, n_lanes);
    }
  }
};

struct ThreadPool::Slot {
  alignas(64) std::atomic<Job*> job{nullptr};
  std::atomic<uint32_t> seq{0};     // futex word, bumped when a job is posted (or at stop)
  std::atomic<int> sleeping{0};
  int lane = 0;                     // this worker's rank in the posted job (written before `job`)
};

bool ThreadPool::in_task() { return tl_depth > 0; }

void ThreadPool::note_busy(int v) {
  int p = peak_busy_.load(std::memory_order_relaxed);
  while (v > p && !peak_busy_.compare_exchange_weak(p, v, std::memory_order_relaxed)) {}
}

ThreadPool::ThreadPool(const PoolOptions& opt)
    : n_threads_(std::clamp(opt.n_threads, 1, 64)), spin_us_(opt.spin_us) {
  cpus_ = plan_cpus(opt);
  if (!cpus_.empty() && int(cpus_.size()) < n_threads_) cpus_.clear();  // cannot honour: run unpinned
  if (opt.pin_caller && !cpus_.empty()) pin_current_thread(cpus_[0]);
  const int W = n_threads_ - 1;
  slots_.reset(new Slot[size_t(std::max(W, 1))]);
  idle_mask_.store(W >= 64 ? ~0ull : ((1ull << W) - 1), std::memory_order_release);
  threads_.reserve(W);
  for (int w = 0; w < W; ++w) threads_.emplace_back([this, w] { worker_main(w); });
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_seq_cst);
  for (size_t w = 0; w < threads_.size(); ++w) {
    slots_[w].seq.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&slots_[w].seq);
  }
  for (auto& th : threads_) th.join();
}

void ThreadPool::run_job(int64_t n_tasks, bool spmd, int max_lanes, Sched sched, void* ctx, Trampoline tr) {
  Job job;
  job.ctx = ctx;
  job.tr = tr;
  job.n_tasks = n_tasks;
  job.spmd = spmd;
  callers_.fetch_add(1, std::memory_order_acq_rel);
  const int k = budget_k();
  note_busy(busy_lanes());
  int cap = (n_threads_ + k - 1) / k;  // fair share among the requests holding cores right now
  if (max_lanes > 0) cap = std::min(cap, max_lanes);
  if (!spmd) cap = int(std::min<int64_t>(cap, n_tasks));
  int ids[64];
  int nh = 0;
  if (cap > 1) {
    // Reserve helper lanes first: helpers + k <= n_threads_ (k request threads each hold a core).
    int h = helpers_.load(std::memory_order_relaxed), r = 0;
    for (;;) {
      r = std::min(cap - 1, n_threads_ - budget_k() - h);
      if (r <= 0) { r = 0; break; }
      if (helpers_.compare_exchange_weak(h, h + r, std::memory_order_acq_rel, std::memory_order_relaxed)) break;
    }
    if (r > 0) {
      note_busy(busy_lanes());
      uint64_t m = idle_mask_.load(std::memory_order_acquire);
      while (nh < r && m) {
        const int w = std::countr_zero(m);
        const uint64_t bit = 1ull << w;
        if (idle_mask_.compare_exchange_weak(m, m & ~bit, std::memory_order_acq_rel, std::memory_order_acquire)) {
          ids[nh++] = w;
          m &= ~bit;
        }
      }
      if (nh < r) helpers_.fetch_sub(r - nh, std::memory_order_acq_rel);
    }
  }
  job.n_lanes = 1 + nh;
  job.affine = !spmd && job.n_lanes > 1 && n_tasks < (int64_t(1) << 31) && use_affine(sched);
  if (job.affine)
    for (int l = 0; l < job.n_lanes; ++l)
      job.ranges[l].ne.store(pack_ne(uint64_t(n_tasks * l / job.n_lanes), uint64_t(n_tasks * (l + 1) / job.n_lanes)),
                             std::memory_order_relaxed);
  job.helpers_left.store(nh, std::memory_order_relaxed);
  for (int i = 0; i < nh; ++i) {
    Slot& s = slots_[ids[i]];
    s.lane = i + 1;
    s.job.store(&job, std::memory_order_seq_cst);
    s.seq.fetch_add(1, std::memory_order_seq_cst);
    if (s.sleeping.load(std::memory_order_seq_cst)) futex_wake_all(&s.seq);
  }
  ++tl_depth;
  if (spmd) {
    tr(ctx, 0, 0, job.n_lanes);
  } else {
    job.work(0);
  }
  --tl_depth;
  // Wait for the helpers. The caller spins (it owns a lane); a helper's LAST access to `job` is its
  // helpers_left decrement, so the job may live on this stack frame.
  int iter = 0;
  while (job.helpers_left.load(std::memory_order_acquire) > 0) {
    cpu_relax();
    if (++iter > (1 << 16)) std::this_thread::yield();
  }
  callers_.fetch_sub(1, std::memory_order_acq_rel);
}

void ThreadPool::worker_main(int w) {
  if (!cpus_.empty()) pin_current_thread(cpus_[w + 1]);
  Slot& s = slots_[w];
  for (;;) {
    Job* j = s.job.load(std::memory_order_acquire);
    if (!j) {
      // Spin for spin_us while a lane could still be handed to us, then sleep on the slot futex.
      const auto t0 = std::chrono::steady_clock::now();
      int iter = 0;
      while (!(j = s.job.load(std::memory_order_acquire))) {
        if (stop_.load(std::memory_order_acquire)) return;
        cpu_relax();
        if ((++iter & 255) != 0) continue;
        const bool saturated = helpers_.load(std::memory_order_relaxed) + budget_k() >= n_threads_;
        if (saturated || std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_)) {
          const uint32_t q = s.seq.load(std::memory_order_seq_cst);
          s.sleeping.store(1, std::memory_order_seq_cst);
          if (!s.job.load(std::memory_order_seq_cst) && !stop_.load(std::memory_order_seq_cst)) futex_wait(&s.seq, q);
          s.sleeping.store(0, std::memory_order_relaxed);
        }
      }
    }
    const int lane = s.lane;
    ++tl_depth;
    if (j->spmd) {
      j->tr(j->ctx, lane, lane, j->n_lanes);
    } else {
      j->work(lane);
    }
    --tl_depth;
    s.job.store(nullptr, std::memory_order_relaxed);
    helpers_.fetch_sub(1, std::memory_order_acq_rel);
    idle_mask_.fetch_or(1ull << w, std::memory_order_release);  // claimable again (s.job is null by now)
    j->helpers_left.fetch_sub(1, std::memory_order_acq_rel);    // last access to *j
  }
}

}  // namespace vc::platform
