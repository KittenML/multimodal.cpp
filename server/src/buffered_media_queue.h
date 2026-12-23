#pragma once

#include "host.h"

#include <atomic>

namespace vc {

class BufferedMediaQueue {
 public:
  explicit BufferedMediaQueue(std::function<void()> interrupt) : interrupt_(std::move(interrupt)) {}

  // Work for a queued request that a second thread may do while the request before it runs. It must not throw, and return soon
  // once `cancelled` is set. The request's own run() starts after it.
  using Prepare = std::function<void(const std::atomic<bool>& cancelled)>;
  ~BufferedMediaQueue() { stop(); }

  void start(bool prepares = false) {
    worker_ = std::thread(&BufferedMediaQueue::serve, this);
    if (prepares) helper_ = std::thread(&BufferedMediaQueue::prepare, this);
  }

  Error submit(int64_t deadline_ns, std::shared_ptr<Sink> sink, std::function<json()> run, uint64_t* handle, Prepare prepare = {}) {
    std::lock_guard lock(mu_);
    if (stopping_) return unavailable_error("media model is stopping");
    *handle = next_id_++;
    queue_.push_back({*handle, deadline_ns, MM_OK, std::move(sink), std::move(run), nullptr});
    if (prepare) queue_.back().ahead = std::make_shared<Ahead>(std::move(prepare));
    ready_.notify_all();
    return {};
  }

  void cancel(uint64_t id, int reason) {
    const auto code = reason == 1 ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mu_);
    if (current_ && current_->id == id) {
      current_->cancel(code);
      interrupt_();
    }
    for (auto& work : queue_) if (work.id == id) work.cancel(code);
  }

  // Tells the client of the running request how many of its steps are finished, with a rough picture (base64 PNG) if any.
  void progress(int step, int steps, std::string preview_b64 = {}) {
    std::lock_guard lock(mu_);
    if (!current_) return;
    json event{{"type", "progress"}, {"step", step}, {"steps", steps}};
    if (!preview_b64.empty()) event["preview_b64"] = std::move(preview_b64);
    current_->sink->on_event(std::move(event));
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
        current_->cancel(MM_ERR_CANCELLED);
        interrupt_();
      }
      for (auto& work : queue_) work.cancel(MM_ERR_CANCELLED);
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (helper_.joinable()) helper_.join();
  }

 private:
  struct Ahead {
    explicit Ahead(Prepare prepare) : run(std::move(prepare)) {}
    Prepare run;
    std::atomic<bool> cancelled{false};
    enum { waiting, running, done } state = waiting;
  };
  struct Work {
    uint64_t id = 0;
    int64_t deadline_ns = 0;
    int cancelled = MM_OK;
    std::shared_ptr<Sink> sink;
    std::function<json()> run;
    std::shared_ptr<Ahead> ahead;

    void cancel(int code) {
      cancelled = code;
      if (ahead) ahead->cancelled = true;
    }
  };

  // Only the next request is prepared, and only while another one runs.
  void prepare() {
    const auto next = [&] { return current_ && !queue_.empty() ? queue_.front().ahead : nullptr; };
    std::unique_lock lock(mu_);
    for (;;) {
      ready_.wait(lock, [&] { return stopping_ || (next() && next()->state == Ahead::waiting); });
      if (stopping_) return;
      const auto ahead = next();
      ahead->state = Ahead::running;
      lock.unlock();
      ahead->run(ahead->cancelled);
      lock.lock();
      ahead->state = Ahead::done;
      ready_.notify_all();
    }
  }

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
        ready_.notify_all();
        if (job.ahead) ready_.wait(lock, [&] { return job.ahead->state != Ahead::running; });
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
  std::thread worker_, helper_;
};

}  // namespace vc
