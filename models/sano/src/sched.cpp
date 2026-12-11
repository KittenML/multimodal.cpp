// SPDX-License-Identifier: Apache-2.0
#include "sched.h"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <chrono>

namespace sano {

namespace {
inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_M_IX86) || defined(_M_X64)
    _mm_pause();
#endif
}
}  // namespace

Scheduler::Scheduler(int workers, int max_active, const std::vector<int> & cpus, int spin_us)
    : max_active_(max_active < 1 ? 1 : max_active), cpus_(cpus), spin_us_(spin_us < 0 ? 0 : spin_us) {
    if (workers < 1) workers = 1;
    for (int i = 0; i < workers; ++i) threads_.emplace_back([this, i] { loop(i); });
}

Scheduler::~Scheduler() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
        epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto & t : threads_) t.join();
}

int Scheduler::active() const {
    std::lock_guard<std::mutex> lk(m_);
    return active_;
}

void Scheduler::submit(std::shared_ptr<Job> job) {
    {
        std::unique_lock<std::mutex> lk(m_);
        pending_.push_back(std::move(job));
        epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
}

// Called with the lock held. Moves pending jobs into the ready set while capacity allows.
// begin_stage(0) must be cheap (it is: the front stage allocates nothing).
void Scheduler::activate_locked(std::unique_lock<std::mutex> & lk) {
    (void)lk;
    while (active_ < max_active_ && !pending_.empty()) {
        auto job = std::move(pending_.front());
        pending_.pop_front();
        Job * j = job.get();
        int n = 0;
        if (j->cancelled()) j->error_ = std::make_exception_ptr(Cancelled());
        else try {
            n = j->begin_stage(0);
        } catch (...) {
            j->error_ = std::current_exception();
            n = 0;
        }
        if (n <= 0) {
            // finished without work (or failed at setup): complete inline
            j->finish(j->error_);
            continue;
        }
        j->stage_ = 0;
        j->ntiles_ = n;
        j->next_ = 0;
        j->done_ = 0;
        j->key_ = j->deadline(0, 0);
        live_.emplace(j, std::move(job));
        ready_.insert(j);
        ++active_;
    }
}

void Scheduler::loop(int index) {
#if defined(__linux__)
    if (!cpus_.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpus_[size_t(index) % cpus_.size()], &set);
#if defined(__ANDROID__)
        sched_setaffinity(0, sizeof(set), &set);  // bionic: no pthread_setaffinity_np; pid 0 = calling thread
#else
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
    }
#else
    (void)index;
#endif
    std::unique_lock<std::mutex> lk(m_);
    while (true) {
        activate_locked(lk);
        if (ready_.empty()) {
            if (stop_) return;
            if (spin_us_ > 0) {
                const uint64_t e = epoch_.load(std::memory_order_acquire);
                lk.unlock();
                const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
                bool changed = false;
                for (int i = 0;; ++i) {
                    if (epoch_.load(std::memory_order_acquire) != e) { changed = true; break; }
                    cpu_relax();
                    if ((i & 63) == 63 && std::chrono::steady_clock::now() >= until) break;
                }
                lk.lock();
                if (changed || !ready_.empty() || stop_) continue;
            }
            cv_.wait(lk);
            continue;
        }
        Job * j = *ready_.begin();
        const int tile = j->next_++;
        const int stage = j->stage_;
        ready_.erase(ready_.begin());
        if (j->next_ < j->ntiles_) {  // re-key on the next unclaimed tile
            j->key_ = j->deadline(stage, j->next_);
            ready_.insert(j);
        }
        lk.unlock();
        if (!j->error_ && !j->cancelled()) {
            try {
                j->run_tile(stage, tile);
            } catch (...) {
                std::lock_guard<std::mutex> g(m_);
                if (!j->error_) j->error_ = std::current_exception();
            }
        }
        lk.lock();
        if (++j->done_ < j->ntiles_) continue;
        // stage complete: this worker owns the job until it is re-inserted
        lk.unlock();
        int n = 0;
        if (!j->error_ && j->cancelled()) j->error_ = std::make_exception_ptr(Cancelled());
        if (!j->error_) {
            try {
                n = j->begin_stage(stage + 1);
            } catch (...) {
                j->error_ = std::current_exception();
                n = 0;
            }
        }
        if (n > 0) {
            lk.lock();
            j->stage_ = stage + 1;
            j->ntiles_ = n;
            j->next_ = 0;
            j->done_ = 0;
            j->key_ = j->deadline(stage + 1, 0);
            ready_.insert(j);
            if (n > 1) {
                epoch_.fetch_add(1, std::memory_order_release);
                cv_.notify_all();
            }
            continue;
        }
        j->finish(j->error_);
        lk.lock();
        --active_;
        live_.erase(j);  // may destroy the job
        epoch_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
    }
}

}  // namespace sano
