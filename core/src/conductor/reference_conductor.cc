// The CPU reference conductor runs one thread. Each turn launches a step for every source with ready rows,
// starting with the interactive class, then collects the results.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "vc/conductor.h"
#include "vc/platform.h"

namespace vc {

namespace {

class ReferenceConductor final : public Conductor {
 public:
  ReferenceConductor() : thread_([this] { loop(); }) {}
  ~ReferenceConductor() override { stop(); }

  Status add_source(WorkSource* src) override {
    if (!src) return Status::Error(MM_ERR_INVALID_ARGUMENT, "null source");
    std::lock_guard<std::mutex> lk(mu_);
    sources_.push_back(src);
    cv_.notify_all();
    return Status::Ok();
  }
  void remove_source(WorkSource* src) override {
    std::unique_lock<std::mutex> lk(mu_);
    sources_.erase(std::remove(sources_.begin(), sources_.end(), src), sources_.end());
    idle_cv_.wait(lk, [&] { return !in_turn_; });
  }
  void wake() override {
    std::lock_guard<std::mutex> lk(mu_);
    wakeups_++;
    cv_.notify_all();
  }
  void set_observer(mm_step_observer fn, void* user) override {
    std::lock_guard<std::mutex> lk(mu_);
    observer_ = fn;
    observer_user_ = user;
  }
  uint64_t steps() const override { return steps_.load(); }
  void stop() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_) return;
      stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

 private:
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    uint64_t seen = 0;
    while (!stopping_) {
      std::vector<WorkSource*> ready;
      for (auto* s : sources_)
        if (s->ready_rows() > 0) ready.push_back(s);
      if (ready.empty()) {
        cv_.wait_for(lk, std::chrono::milliseconds(5), [&] { return stopping_ || wakeups_ != seen; });
        seen = wakeups_;
        continue;
      }
      std::stable_sort(ready.begin(), ready.end(), [](WorkSource* a, WorkSource* b) {
        auto rank = [](int32_t c) { return c == 0 ? 2 : c; };
        return rank(a->priority_class()) < rank(b->priority_class());
      });
      in_turn_ = true;
      auto observer = observer_;
      void* observer_user = observer_user_;
      lk.unlock();
      for (auto* s : ready) {
        mm_step_info info{};
        info.struct_size = sizeof(info);
        info.step = steps_.fetch_add(1);
        info.launch_ns = monotonic_ns();
        info.device_ns = -1;
        const int32_t rows = s->launch_next(info.step, &info);
        if (rows > 0) s->collect(true);
        if (rows > 0 && observer) observer(observer_user, &info);
      }
      lk.lock();
      in_turn_ = false;
      idle_cv_.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_, idle_cv_;
  std::vector<WorkSource*> sources_;
  mm_step_observer observer_ = nullptr;
  void* observer_user_ = nullptr;
  std::atomic<uint64_t> steps_{0};
  uint64_t wakeups_ = 0;
  bool stopping_ = false;
  bool in_turn_ = false;
  std::thread thread_;
};

}  // namespace

std::unique_ptr<Conductor> make_reference_conductor() { return std::make_unique<ReferenceConductor>(); }

}  // namespace vc
