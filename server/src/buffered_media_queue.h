#pragma once

#include "host.h"

namespace vc {

class BufferedMediaQueue {
 public:
  explicit BufferedMediaQueue(std::function<void()> interrupt) : interrupt_(std::move(interrupt)) {}
  ~BufferedMediaQueue() { stop(); }

  void start() { worker_ = std::thread(&BufferedMediaQueue::serve, this); }

  Error submit(int64_t deadline_ns, std::shared_ptr<Sink> sink, std::function<json()> run, uint64_t* handle) {
    std::lock_guard lock(mu_);
    if (stopping_) return unavailable_error("media model is stopping");
    *handle = next_id_++;
    queue_.push_back({*handle, deadline_ns, MM_OK, std::move(sink), std::move(run)});
    ready_.notify_one();
    return {};
  }

  void cancel(uint64_t id, int reason) {
    const auto code = reason == 1 ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mu_);
    if (current_ && current_->id == id) {
      current_->cancelled = code;
      interrupt_();
    }
    for (auto& work : queue_) if (work.id == id) work.cancelled = code;
  }

  // Tells the client of the running request how many of its steps are finished.
  void progress(int step, int steps) {
    std::lock_guard lock(mu_);
    if (current_) current_->sink->on_event({{"type", "progress"}, {"step", step}, {"steps", steps}});
  }

  void interrupt_if_cancelled() {
    std::lock_guard lock(mu_);
    if (current_ && current_->cancelled != MM_OK) interrupt_();
  }

  void stop() {
    {
      std::lock_guard lock(mu_);
      if (stopping_) return;
      stopping_ = true;
      if (current_) {
        current_->cancelled = MM_ERR_CANCELLED;
        interrupt_();
      }
      for (auto& work : queue_) work.cancelled = MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

 private:
  struct Work {
    uint64_t id = 0;
    int64_t deadline_ns = 0;
    int cancelled = MM_OK;
    std::shared_ptr<Sink> sink;
    std::function<json()> run;
  };

  void serve() {
    for (;;) {
      Work job;
      int status;
      {
        std::unique_lock lock(mu_);
        ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        current_ = &job;
        status = job.cancelled;
      }
      json result;
      if (status == MM_OK && job.deadline_ns > 0 && now_ns() >= job.deadline_ns)
        status = MM_ERR_DEADLINE_EXCEEDED;
      if (status == MM_OK) {
        try {
          result = job.run();
        } catch (const std::exception& error) {
          status = MM_ERR_INTERNAL;
          result = Error::make(status, 500, "media_generation_failed", error.what()).to_json();
        }
      }
      {
        std::lock_guard lock(mu_);
        if (job.cancelled != MM_OK) status = job.cancelled;
        current_ = nullptr;
      }
      if (status == MM_ERR_CANCELLED || status == MM_ERR_DEADLINE_EXCEEDED)
        result = Error::make(status, 499, "media_cancelled", "media generation cancelled").to_json();
      job.sink->on_done(status, std::move(result));
    }
  }

  std::function<void()> interrupt_;
  std::mutex mu_;
  std::condition_variable ready_;
  std::deque<Work> queue_;
  Work* current_ = nullptr;
  uint64_t next_id_ = 1;
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace vc
