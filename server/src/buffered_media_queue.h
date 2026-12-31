#pragma once

#include "host.h"

#include <atomic>
#include <stdexcept>

namespace vc {

// Thrown by a request's run() when only running it shows that it cannot be taken: the answer is `error`, not a 500.
struct MediaRejected : std::runtime_error {
  explicit MediaRejected(Error why) : std::runtime_error(why.message), error(std::move(why)) {}
  Error error;
};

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

  // Tells the client of the running request how many of its steps are finished, counted over all of its images. Step 0: the
  // prompt has been read, and the first step starts.
  void progress(int step, int steps, std::string preview_b64 = {}) {
    std::lock_guard lock(mu_);
    if (current_ && (step || !current_->image)) {
      json event{{"type", "progress"}, {"step", current_->image * steps + step}, {"steps", current_->images * steps}};
      if (!preview_b64.empty()) event["preview_b64"] = std::move(preview_b64);
      current_->sink->on_event(std::move(event));
    }
  }

  // For run(): the `count` images of its request, made one after the other by make(), which reads the seed in `settings`.
  // Each image gets the next seed. The reply is the first image's, and its "data" lists every image with its seed.
  json images(int count, json& settings, const std::function<json()>& make) {
    const auto first = settings.at("seed").get<uint64_t>();
    json reply, data = json::array();
    for (int index = 0; index < count; ++index) {
      {
        std::lock_guard lock(mu_);
        current_->image = index;
        current_->images = count;
      }
      const auto seed = (first + index) & uint64_t(INT64_MAX);  // stays a seed that a request may send
      settings["seed"] = seed;
      auto one = make();
      data.push_back({{"b64_json", one.at("image_b64")}, {"seed", seed}});
      if (index == 0) reply = std::move(one);
    }
    reply["data"] = std::move(data);
    return reply;
  }

  // For run(): whether its request has been cancelled.
  bool cancelled() {
    std::lock_guard lock(mu_);
    return current_ && current_->cancelled != MM_OK;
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
    int image = 0, images = 1;  // the image being made, of how many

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
        } catch (const MediaRejected& rejected) {
          status = rejected.error.status;
          result = rejected.error.to_json();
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
