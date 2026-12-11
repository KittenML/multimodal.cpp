#pragma once

// The subset of std::jthread / std::stop_token the CLI uses. The libc++ in Xcode 16 (the macos-15 release runner)
// does not ship them, so macOS release builds failed with "no type named 'stop_token' in namespace 'std'".

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace mm {

class StopToken {
 public:
  struct State {
    std::mutex mutex;
    std::condition_variable wake;
    std::atomic<bool> stop{false};
  };

  StopToken() = default;
  explicit StopToken(std::shared_ptr<State> state) : state_(std::move(state)) {}

  bool stop_requested() const { return state_ && state_->stop.load(); }

  // Sleeps for up to `timeout`, returning early (true) once a stop is requested.
  template <class Rep, class Period>
  bool sleep_for(std::chrono::duration<Rep, Period> timeout) const {
    if (!state_) {
      std::this_thread::sleep_for(timeout);
      return false;
    }
    std::unique_lock lock(state_->mutex);
    return state_->wake.wait_for(lock, timeout, [this] { return state_->stop.load(); });
  }

 private:
  std::shared_ptr<State> state_;
};

// Like std::jthread: the callable gets a StopToken first, and destruction requests a stop and joins.
class StopThread {
 public:
  StopThread() = default;
  template <class F, class... Args>
  explicit StopThread(F&& function, Args&&... args) : state_(std::make_shared<StopToken::State>()) {
    thread_ = std::thread(std::forward<F>(function), StopToken(state_), std::forward<Args>(args)...);
  }
  StopThread(StopThread&&) noexcept = default;
  StopThread& operator=(StopThread&& other) noexcept {
    if (this != &other) {
      reset();
      thread_ = std::move(other.thread_);
      state_ = std::move(other.state_);
    }
    return *this;
  }
  StopThread(const StopThread&) = delete;
  StopThread& operator=(const StopThread&) = delete;
  ~StopThread() { reset(); }

  bool joinable() const { return thread_.joinable(); }
  void request_stop() {
    if (!state_) return;
    {
      std::lock_guard lock(state_->mutex);
      state_->stop = true;
    }
    state_->wake.notify_all();
  }
  void join() {
    if (thread_.joinable()) thread_.join();
  }

 private:
  void reset() {
    request_stop();
    join();
  }

  std::thread thread_;
  std::shared_ptr<StopToken::State> state_;
};

}  // namespace mm
