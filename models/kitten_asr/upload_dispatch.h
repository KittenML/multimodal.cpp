#pragma once

#include <deque>
#include <functional>
#include <future>
#include <stdexcept>
#include <utility>

namespace vc::kitten_asr {

// All queue decisions are made by the Instance mutex owner. A CPU upload
// producer waits on a future while the one SDK-owning worker runs the task.
class UploadCommands {
 public:
  std::future<void> submit(std::function<void()> call, bool stopping) {
    if (stopping) throw std::runtime_error("KittenASR is shutting down");
    std::packaged_task<void()> command(std::move(call));
    auto complete = command.get_future();
    commands_.push_back(std::move(command));
    return complete;
  }

  bool empty() const { return commands_.empty(); }

  // Alternate ready jobs and completed upload groups. A ready final/cancel
  // may pass one pending group, but never defer it for an unbounded sequence.
  bool should_run(bool realtime_ready, bool terminal_ready) const {
    return !empty() && (!realtime_ready || (prefer_upload_ && (!terminal_ready || terminal_bypassed_)));
  }

  std::packaged_task<void()> take() {
    auto command = std::move(commands_.front());
    commands_.pop_front();
    prefer_upload_ = false;
    terminal_bypassed_ = false;
    return command;
  }

  void took_realtime(bool terminal) {
    if (prefer_upload_ && terminal && !empty()) terminal_bypassed_ = true;
    prefer_upload_ = true;
  }

 private:
  std::deque<std::packaged_task<void()>> commands_;
  bool prefer_upload_ = false;
  bool terminal_bypassed_ = false;
};

}  // namespace vc::kitten_asr
