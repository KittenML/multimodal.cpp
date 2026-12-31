// Interim ASR backend: whisper.cpp (MIT, a borrowed ggml sub-backend) until the Whisper lane's plugin lands.
// One shared context (weights loaded once), `workers` whisper_state objects, a FIFO of jobs; cancel aborts the
// running decode through whisper's abort callback.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

#include "host.h"
#include "whisper.h"

namespace vc {
namespace {

class WhisperBackend final : public Backend {
 public:
  ~WhisperBackend() override { shutdown(); }

  bool init(const json& cfg, std::string* err) {
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = cfg.value("use_gpu", true);
    cp.gpu_device = cfg.value("device", 0);
    cp.flash_attn = cfg.value("flash_attn", true);
    model_ = cfg.value("model_file", "");
    ctx_ = whisper_init_from_file_with_params(model_.c_str(), cp);
    if (!ctx_) {
      *err = "whisper_init_from_file failed for " + model_;
      return false;
    }
    threads_ = cfg.value("threads", 4);
    const int workers = std::max(1, cfg.value("workers", 1));
    for (int i = 0; i < workers; ++i) {
      whisper_state* st = whisper_init_state(ctx_);
      if (!st) {
        *err = "whisper_init_state failed";
        return false;
      }
      pool_.emplace_back([this, st] { work(st); });
    }
    return true;
  }

  std::string kind() const override { return "asr"; }
  json info() const override {
    return json{{"backend", "whisper.cpp"}, {"sample_rate", 16000}, {"model_file", model_},
                {"response_formats", {"json", "text", "verbose_json", "srt", "vtt"}}};
  }
  json stats() override {
    std::lock_guard<std::mutex> lk(mu_);
    return json{{"active_requests", active_}, {"queued_requests", int(q_.size())}, {"requests_done", done_}};
  }

  Error start_asr(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (p.vad.value_or(false))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "vad requires the whisper.cpp plugin (backend multimodal, plugin whisper-turbo)", "vad");
    if (p.beam_size > 8)
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_beam_size",
                         "beam_size must be an integer from 0 (default) to 8 (1 is greedy)", "beam_size");
    auto j = std::make_shared<Job>();
    j->p = std::move(p);
    j->sink = std::move(sink);
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return unavailable_error("shutting down");
    j->id = ++next_;
    jobs_[j->id] = j;
    q_.push_back(j);
    cv_.notify_one();
    *handle = j->id;
    return {};
  }

  void cancel(uint64_t h, int) override {
    std::shared_ptr<Job> j;
    bool queued = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(h);
      if (it == jobs_.end()) return;
      j = it->second;
      j->cancel = true;
      auto qi = std::find(q_.begin(), q_.end(), j);
      if (qi != q_.end()) {
        q_.erase(qi);
        jobs_.erase(it);
        queued = true;
      }
    }
    if (queued) j->sink->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 499, "request_cancelled", "cancelled").to_json());
  }

  void shutdown() override {
    std::deque<std::shared_ptr<Job>> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
      left.swap(q_);
      for (auto& [id, j] : jobs_) j->cancel = true;
      cv_.notify_all();
    }
    for (auto& t : pool_) t.join();
    for (auto& j : left)
      j->sink->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 503, "shutdown", "shutting down").to_json());
    if (ctx_) whisper_free(ctx_);
    ctx_ = nullptr;
  }

 private:
  struct Job {
    uint64_t id = 0;
    AsrParams p;
    std::shared_ptr<Sink> sink;
    std::atomic<bool> cancel{false};
  };

  void work(whisper_state* st) {
    while (true) {
      std::shared_ptr<Job> j;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) break;
        j = q_.front();
        q_.pop_front();
        ++active_;
      }
      run(st, *j);
      {
        std::lock_guard<std::mutex> lk(mu_);
        --active_;
        ++done_;
        jobs_.erase(j->id);
      }
    }
    whisper_free_state(st);
  }

  void run(whisper_state* st, Job& j) {
    whisper_full_params wp = whisper_full_default_params(j.p.beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH
                                                                         : WHISPER_SAMPLING_GREEDY);
    if (j.p.beam_size > 1) wp.beam_search.beam_size = j.p.beam_size;
    if (j.p.beam_size == 1) wp.greedy.best_of = 1;
    wp.n_threads = threads_;
    wp.print_progress = wp.print_realtime = wp.print_timestamps = wp.print_special = false;
    wp.translate = false;
    wp.language = j.p.language.empty() ? "auto" : j.p.language.c_str();
    wp.detect_language = false;
    wp.temperature = float(j.p.temperature);
    if (!j.p.prompt.empty()) wp.initial_prompt = j.p.prompt.c_str();
    wp.abort_callback = [](void* ud) { return static_cast<Job*>(ud)->cancel.load(); };
    wp.abort_callback_user_data = &j;
    const int rc = whisper_full_with_state(ctx_, st, wp, j.p.pcm.data(), int(j.p.pcm.size()));
    if (j.cancel) {
      j.sink->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 499, "request_cancelled", "cancelled").to_json());
      return;
    }
    if (rc != 0) {
      j.sink->on_done(MM_ERR_INTERNAL, Error::make(MM_ERR_INTERNAL, 500, "transcription_failed",
                                                   "whisper_full failed (" + std::to_string(rc) + ")").to_json());
      return;
    }
    json segs = json::array();
    std::string text;
    const int n = whisper_full_n_segments_from_state(st);
    for (int i = 0; i < n; ++i) {
      const std::string t = whisper_full_get_segment_text_from_state(st, i);
      json s = {{"id", i}, {"start", whisper_full_get_segment_t0_from_state(st, i) / 100.0},
                {"end", whisper_full_get_segment_t1_from_state(st, i) / 100.0}, {"text", t},
                {"no_speech_prob", whisper_full_get_segment_no_speech_prob_from_state(st, i)}};
      j.sink->on_event(json{{"type", "segment"}, {"segment", s}});
      segs.push_back(s);
      text += t;
    }
    while (!text.empty() && text.front() == ' ') text.erase(0, 1);
    const char* lang = whisper_lang_str(whisper_full_lang_id_from_state(st));
    j.sink->on_done(MM_OK, json{{"text", text}, {"segments", segs}, {"language", lang ? lang : ""},
                                {"duration", double(j.p.pcm.size()) / 16000.0}});
  }

  whisper_context* ctx_ = nullptr;
  std::string model_;
  int threads_ = 4;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> q_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::vector<std::thread> pool_;
  uint64_t next_ = 0, done_ = 0;
  int active_ = 0;
  bool stop_ = false;
};

}  // namespace

std::unique_ptr<Backend> make_whisper_backend(const std::string&, const json& cfg, std::string* err) {
  auto b = std::make_unique<WhisperBackend>();
  if (!b->init(cfg, err)) return nullptr;
  return b;
}

}  // namespace vc
