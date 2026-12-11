// The event publisher: per-id sequence numbers, routing (per-id callback, engine sink, poll queue + eventfd),
// buffer lifetime for polled events. Callbacks run on one publisher thread, in publish order (so in seq order per
// id); the poll queue is filled on the publishing thread.
#include "vc/publisher.h"

#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "vc/platform.h"

#if defined(__linux__)
#include <sys/eventfd.h>
#include <unistd.h>
#endif

namespace vc {

namespace {

struct IdState {
  mm_model_id model = 0;
  uint64_t user_data = 0;
  mm_event_cb cb = nullptr;
  void* cb_user = nullptr;
  uint64_t next_seq = 0;
  bool terminal = false;
};

struct Held {
  EventRecord rec;
  mm_event ev{};
  mm_event_cb cb = nullptr;  // where it goes (nullptr = poll queue)
  void* cb_user = nullptr;
};

void fill_event(Held& h, uint64_t id, const IdState& st, uint64_t seq) {
  mm_event& e = h.ev;
  const EventRecord& r = h.rec;
  e = mm_event{};
  e.kind = r.kind;
  e.status = r.status;
  e.id = id;
  e.user_data = st.user_data;
  e.seq = seq;
  e.at_ns = r.at_ns ? r.at_ns : monotonic_ns();
  e.model = st.model;
  e.segment_index = r.segment_index;
  e.phrase_index = r.phrase_index;
  e.data = r.data.empty() ? nullptr : r.data.data();
  e.data_len = r.data.size();
  e.sample_begin = r.sample_begin;
  e.samples = r.samples;
  e.chunk_index = r.chunk_index;
  e.is_final = r.is_final;
  e.sample_rate = r.sample_rate;
  e.text = r.kind == MM_EVENT_TRANSCRIPT ? r.text.c_str() : nullptr;
  e.t0_ms = r.t0_ms;
  e.t1_ms = r.t1_ms;
  e.name = r.owned_name.empty() ? r.name : r.owned_name.c_str();
  e.fields_json = r.fields_json.empty() ? nullptr : r.fields_json.c_str();
  e.error = r.has_error ? &r.error : nullptr;
  e.voice = r.voice;
}

bool is_terminal(int32_t kind) { return kind == MM_EVENT_DONE || kind == MM_EVENT_VOICE_BUILT; }

class PublisherImpl final : public Publisher {
 public:
  PublisherImpl() {
#if defined(__linux__)
    efd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
    thread_ = std::thread([this] { callback_loop(); });
  }
  ~PublisherImpl() override {
    shutdown();
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_thread_ = true;
    }
    cb_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
#if defined(__linux__)
    if (efd_ >= 0) ::close(efd_);
#endif
  }

  void open(uint64_t id, mm_model_id model, uint64_t user_data, mm_event_cb cb, void* cb_user) override {
    std::lock_guard<std::mutex> lk(mu_);
    IdState& st = ids_[id];
    st.model = model;
    st.user_data = user_data;
    st.cb = cb;
    st.cb_user = cb_user;
  }

  void close(uint64_t id) override {
    std::lock_guard<std::mutex> lk(mu_);
    ids_.erase(id);
  }

  bool terminal_delivered(uint64_t id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ids_.find(id);
    return it == ids_.end() || it->second.terminal;
  }

  void set_sink(mm_event_cb fn, void* user) override {
    std::lock_guard<std::mutex> lk(mu_);
    sink_ = fn;
    sink_user_ = user;
  }

  void set_cancel_hook(void (*fn)(void*, uint64_t), void* user) override {
    std::lock_guard<std::mutex> lk(mu_);
    cancel_hook_ = fn;
    cancel_user_ = user;
  }

  void publish(uint64_t id, EventRecord&& rec) override {
    auto h = std::make_unique<Held>();
    h->rec = std::move(rec);
    std::unique_lock<std::mutex> lk(mu_);
    auto it = ids_.find(id);
    if (it == ids_.end() || it->second.terminal) return;  // unknown or already finished id: dropped
    IdState& st = it->second;
    fill_event(*h, id, st, st.next_seq++);
    if (is_terminal(h->rec.kind)) st.terminal = true;
    h->cb = st.cb ? st.cb : sink_;
    h->cb_user = st.cb ? st.cb_user : sink_user_;
    if (h->cb) {
      cb_queue_.push_back(std::move(h));
      lk.unlock();
      cb_cv_.notify_one();
      return;
    }
    poll_queue_.push_back(std::move(h));
    lk.unlock();
    signal();
    poll_cv_.notify_all();
  }

  int event_fd() const override { return efd_; }

  int32_t poll(mm_event* out, int32_t max, int32_t timeout_ms, int32_t* n) override {
    if (!out || max < 0 || !n) return MM_ERR_INVALID_ARGUMENT;
    *n = 0;
    std::unique_lock<std::mutex> lk(mu_);
    auto ready = [&] { return !poll_queue_.empty() || shutdown_; };
    if (!ready()) {
      if (timeout_ms == 0) return MM_OK;
      if (timeout_ms < 0) poll_cv_.wait(lk, ready);
      else poll_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int32_t k = 0;
    while (k < max && !poll_queue_.empty()) {
      std::unique_ptr<Held> h = std::move(poll_queue_.front());
      poll_queue_.pop_front();
      out[k++] = h->ev;
      outstanding_[{h->ev.id, h->ev.seq}] = std::move(h);
    }
    *n = k;
    if (poll_queue_.empty()) drain_fd();
    return MM_OK;
  }

  void release(const mm_event* events, int32_t n) override {
    if (!events || n <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (int32_t k = 0; k < n; ++k) outstanding_.erase({events[k].id, events[k].seq});
  }

  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      shutdown_ = true;
    }
    poll_cv_.notify_all();
    signal();
  }

  void flush() override {
    std::unique_lock<std::mutex> lk(mu_);
    idle_cv_.wait(lk, [&] { return cb_queue_.empty() && !in_callback_; });
  }

 private:
  void signal() {
#if defined(__linux__)
    if (efd_ >= 0) {
      const uint64_t one = 1;
      [[maybe_unused]] ssize_t w = ::write(efd_, &one, sizeof one);
    }
#endif
  }
  void drain_fd() {
#if defined(__linux__)
    if (efd_ >= 0) {
      uint64_t v;
      [[maybe_unused]] ssize_t r = ::read(efd_, &v, sizeof v);
    }
#endif
  }

  void callback_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      cb_cv_.wait(lk, [&] { return !cb_queue_.empty() || stop_thread_; });
      if (cb_queue_.empty() && stop_thread_) return;
      std::unique_ptr<Held> h = std::move(cb_queue_.front());
      cb_queue_.pop_front();
      in_callback_ = true;
      auto hook = cancel_hook_;
      void* hook_user = cancel_user_;
      lk.unlock();
      const int32_t rc = h->cb(h->cb_user, &h->ev);
      if (rc != 0 && !is_terminal(h->ev.kind) && hook) hook(hook_user, h->ev.id);
      h.reset();
      lk.lock();
      in_callback_ = false;
      if (cb_queue_.empty()) idle_cv_.notify_all();
    }
  }

  mutable std::mutex mu_;
  std::condition_variable poll_cv_, cb_cv_, idle_cv_;
  std::unordered_map<uint64_t, IdState> ids_;
  std::deque<std::unique_ptr<Held>> poll_queue_, cb_queue_;
  std::map<std::pair<uint64_t, uint64_t>, std::unique_ptr<Held>> outstanding_;
  mm_event_cb sink_ = nullptr;
  void* sink_user_ = nullptr;
  void (*cancel_hook_)(void*, uint64_t) = nullptr;
  void* cancel_user_ = nullptr;
  bool shutdown_ = false;
  bool stop_thread_ = false;
  bool in_callback_ = false;
  int efd_ = -1;
  std::thread thread_;
};

}  // namespace

std::unique_ptr<Publisher> make_publisher() { return std::make_unique<PublisherImpl>(); }

}  // namespace vc
