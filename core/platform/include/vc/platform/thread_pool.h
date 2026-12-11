// Multimodal.cpp L0 platform: CCX-aware spin thread pool.
//
// Design rules (they make kernel output independent of the thread count):
//   * Work is split into TASKS whose outputs are disjoint. A task's result depends only on its
//     task id and the inputs, never on which thread ran it or how many threads exist. Kernels
//     therefore give bit-identical output for 1..N threads ("thread-count-invariant").
//   * No reduction is ever split across threads. Where a kernel needs a cross-task reduction it
//     writes per-task partials and merges them in task order (vc/numerics/reduce.h).
//   * Workers spin for a bounded time between jobs (layer-to-layer handoff is ~1-5 us on Zen 2),
//     then sleep on a futex so an idle server burns no CPU.
//   * Placement: one worker per physical core (no SMT siblings) by default. kCompact fills one
//     last-level-cache group (a 3-core CCX on the Ryzen 5 3600) before the next; kSpread alternates.
//     An explicit CPU list overrides both (the board pins servers to logical CPUs 0-4).
//
// Concurrency contract:
//   * size() = N lanes = the calling thread + N-1 worker threads. A job never runs on more than N
//     threads, so one request gets the whole pool without oversubscribing it.
//   * Any number of threads may call parallel_for / run_spmd on ONE pool at the same time (a server
//     sharing one pool across requests). Each call runs on its own caller plus the workers it can claim.
//   * Lane budget: a request thread occupies a core whether it is inside the pool or doing serial work, so
//     helpers are only handed out while helpers + k <= N, where k = max(open RequestScopes, callers inside
//     the pool), and one call takes at most ceil(N / k) lanes. A server that opens a RequestScope per
//     request therefore never runs more than max(N, k) threads (c1: the request gets all N lanes; k >= N:
//     every call runs on its own request thread and no worker competes). Without scopes only callers
//     inside the pool are counted, and a caller arriving while every lane is taken still runs on its own
//     thread (bound N - 1 + k).
//   * Workers do not spin while the budget is exhausted (they go straight to sleep), so idle helpers never
//     steal cycles from request threads at high concurrency.
//   * A parallel_for / run_spmd issued from inside a task of the same pool runs inline on that thread
//     (no deadlock, no extra threads).
//   * run_spmd(fn) calls fn(rank, n) once per participant, with all n participants running at the same
//     time (gang start), so fn may use barriers sized n. n may be < size() when other calls hold lanes;
//     code must partition by the n it is given.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace vc::platform {

enum class Placement { kNone, kCompact, kSpread };

// Task claiming for parallel_for (output bits never depend on it; outputs depend only on the task index):
//   kDynamic: one shared counter, any lane takes the next task.
//   kAffine:  lane l owns tasks [l*n/L, (l+1)*n/L), claims them from the front, then steals single tasks from the
//             BACK of other lanes' ranges. Lanes map to the same CPUs on every call, so a lane keeps the same slice
//             of time steps / columns from layer to layer and its data stays in its own L2 / CCX L3.
//   kAuto:    kDynamic (callers that know their data footprint pass kAffine; the kernels do, see kernels/cpu).
// MM_POOL_SCHED=dynamic|affine overrides every call (screens).
enum class Sched { kAuto, kDynamic, kAffine };

struct PoolOptions {
  int n_threads = 1;                    // lanes, including the calling thread (max 64)
  Placement placement = Placement::kCompact;
  std::vector<int> cpus;                // explicit logical CPUs (index t -> cpus[t]); overrides placement
  bool pin_caller = true;               // pin the CONSTRUCTING thread to cpus[0] (single-caller latency
                                        // mode); a pool shared by request threads should pass false
  int spin_us = 300;                    // spin before sleeping between jobs
};

// Logical CPUs the pool would use for these options (one per physical core, SMT siblings last).
std::vector<int> plan_cpus(const PoolOptions& opt);
// Parse "0-4" / "0,1,2" (Linux cpulist syntax). Empty string -> empty vector.
std::vector<int> parse_cpu_list(const std::string& s);

class ThreadPool {
 public:
  explicit ThreadPool(const PoolOptions& opt);
  ~ThreadPool();  // all calls must have returned
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return n_threads_; }
  const std::vector<int>& cpus() const { return cpus_; }

  // fn(int64_t task, int lane) for every task in [0, n_tasks), claimed dynamically one at a time.
  // Output must depend only on `task` (see header comment). Blocks until all tasks finish.
  // `max_lanes` (0 = no extra limit) caps the lanes this call may use.
  template <class F>
  void parallel_for(int64_t n_tasks, F&& fn, int max_lanes = 0, Sched sched = Sched::kAuto) {
    if (n_tasks <= 0) return;
    if (n_threads_ == 1 || n_tasks == 1 || max_lanes == 1 || in_task()) {
      for (int64_t t = 0; t < n_tasks; ++t) fn(t, 0);
      return;
    }
    struct Ctx { std::remove_reference_t<F>* f; } ctx{&fn};
    run_job(n_tasks, false, max_lanes, sched, &ctx, [](void* c, int64_t task, int lane, int) {
      (*static_cast<Ctx*>(c)->f)(task, lane);
    });
  }

  // fn(int rank, int n) once per participant (SPMD), all n participants running concurrently.
  template <class F>
  void run_spmd(F&& fn, int max_lanes = 0) {
    if (n_threads_ == 1 || max_lanes == 1 || in_task()) { fn(0, 1); return; }
    struct Ctx { std::remove_reference_t<F>* f; } ctx{&fn};
    run_job(n_threads_, true, max_lanes, Sched::kDynamic, &ctx, [](void* c, int64_t, int rank, int n) {
      (*static_cast<Ctx*>(c)->f)(rank, n);
    });
  }

  // One in-flight request (RAII). Open it for the whole request on the request's thread when several
  // requests share this pool; see the lane budget above.
  class RequestScope {
   public:
    explicit RequestScope(ThreadPool& p) : p_(p) { p_.requests_.fetch_add(1, std::memory_order_acq_rel); }
    ~RequestScope() { p_.requests_.fetch_sub(1, std::memory_order_acq_rel); }
    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;
   private:
    ThreadPool& p_;
  };

  // Diagnostics for tests: lanes executing right now (callers inside the pool + claimed workers), and
  // the highest value seen since construction.
  int busy_lanes() const {
    return callers_.load(std::memory_order_relaxed) + helpers_.load(std::memory_order_relaxed);
  }
  int peak_busy_lanes() const { return peak_busy_.load(std::memory_order_relaxed); }

 private:
  using Trampoline = void (*)(void* ctx, int64_t task, int lane, int n_lanes);
  struct Job;
  struct Slot;
  static bool in_task();
  void run_job(int64_t n_tasks, bool spmd, int max_lanes, Sched sched, void* ctx, Trampoline tr);
  void worker_main(int w);
  void note_busy(int v);

  int n_threads_ = 1;
  int spin_us_ = 300;
  std::vector<int> cpus_;
  std::vector<std::thread> threads_;
  std::unique_ptr<Slot[]> slots_;                 // one per worker
  int budget_k() const {  // request threads holding a core: max(open scopes, callers inside the pool)
    return std::max(requests_.load(std::memory_order_acquire), callers_.load(std::memory_order_acquire));
  }
  alignas(64) std::atomic<uint64_t> idle_mask_{0};  // bit w set = worker w idle and claimable
  alignas(64) std::atomic<int> helpers_{0};       // claimed workers (executing lanes besides callers)
  alignas(64) std::atomic<int> callers_{0};       // threads currently inside run_job
  std::atomic<int> requests_{0};                  // open RequestScopes
  std::atomic<int> peak_busy_{0};
  std::atomic<bool> stop_{false};
};

}  // namespace vc::platform
