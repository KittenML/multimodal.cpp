// SPDX-License-Identifier: Apache-2.0
// Cross-request stage scheduler for the Sano CPU path.
//
// A Job is a chain of stages; a stage is split into independent tiles. Workers
// always take a tile from the highest-priority (oldest) job that has unclaimed
// tiles, so one request gets every core at low load (intra-request parallelism)
// and requests overlap at high load (no idle core while a stage drains).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace sano {

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("request cancelled") {}
};

class Job {
public:
    virtual ~Job() = default;
    // Prepare stage i (0-based) and return its tile count; 0 means the job is complete.
    virtual int begin_stage(int i) = 0;
    virtual void run_tile(int stage, int tile) = 0;
    // Called exactly once, from a worker, after the last stage (or on failure).
    virtual void finish(std::exception_ptr error) = 0;
    // Earliest-deadline-first key of a tile (lower runs first). Default: the job's priority,
    // i.e. oldest request first. Streaming jobs return playback deadlines per unit.
    virtual int64_t deadline(int stage, int tile) const { (void)stage; (void)tile; return int64_t(priority); }

    uint64_t priority = 0;  // lower runs first (request arrival)
    uint32_t order = 0;     // tie-break (chunk index)
    // Request-level cancellation (plugin cancel / client gone): once set, the scheduler runs no more tiles of this
    // job and finishes it with a Cancelled error at the next stage boundary. Never changes the bytes of other jobs.
    const std::atomic<bool> * cancel_flag = nullptr;
    bool cancelled() const { return cancel_flag && cancel_flag->load(std::memory_order_relaxed); }

private:
    friend class Scheduler;
    int stage_ = -1;
    int64_t key_ = 0;  // deadline of the next unclaimed tile (ready-set key)
    int ntiles_ = 0;
    int next_ = 0;
    int done_ = 0;
    std::exception_ptr error_;
};

class Scheduler {
public:
    // spin_us > 0: an idle worker polls for new work for up to spin_us microseconds before sleeping on the
    // condition variable (phones: avoids a futex wake-up per stage barrier). 0 = always sleep (default).
    Scheduler(int workers, int max_active, const std::vector<int> & cpus, int spin_us = 0);
    ~Scheduler();
    void submit(std::shared_ptr<Job> job);
    int workers() const { return int(threads_.size()); }
    int active() const;

private:
    struct Cmp {
        bool operator()(const Job * a, const Job * b) const {
            if (a->key_ != b->key_) return a->key_ < b->key_;
            if (a->priority != b->priority) return a->priority < b->priority;
            if (a->order != b->order) return a->order < b->order;
            return a < b;
        }
    };
    void loop(int index);
    void activate_locked(std::unique_lock<std::mutex> & lk);

    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::set<Job *, Cmp> ready_;
    std::unordered_map<Job *, std::shared_ptr<Job>> live_;
    int max_active_;
    int active_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;
    std::vector<int> cpus_;
    int spin_us_ = 0;
    std::atomic<uint64_t> epoch_{0};  // bumped (under m_) whenever ready_ may have gained work
};

}  // namespace sano
