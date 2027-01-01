// implementation CPU stub models: "stub-tts" and "stub-asr". Deterministic fake PCM and transcripts, so the ABI, the
// publisher, the server and the harness can be developed and tested with no GPU and no model files.
//
// stub-tts: 24 kHz; 50 ms of audio per input byte (cap 30 s); a tone per voice plus seeded PCG32 noise, so the
//   bytes depend only on (text, voice, seed): batch-invariant and seeded-deterministic by construction.
//   STREAM output: 200 ms chunks; COMPLETE: one chunk. Sessions: commit speaks the text appended so far as one
//   phrase (PHRASE_DONE after it); done flushes and ends the session. Option {"chunk_delay_ms": N} sleeps N ms
//   before each chunk (a slow "device", for cancel / admission / shutdown tests).
// stub-asr: transcript "stub transcript: <n> samples at <rate> Hz" with t0 = 0 and t1 = the audio duration.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace {

using vc::EventRecord;
using vc::Status;

constexpr int32_t kTtsRate = 24000;
constexpr int32_t kSamplesPerByte = kTtsRate / 20;
constexpr int32_t kMaxSamples = kTtsRate * 30;
constexpr int32_t kChunk = kTtsRate / 5;

struct Pcg32 {
  uint64_t state, inc;
  Pcg32(uint64_t seed, uint64_t seq) : state(0), inc((seq << 1u) | 1u) {
    next();
    state += seed;
    next();
  }
  uint32_t next() {
    const uint64_t old = state;
    state = old * 6364136223846793005ULL + inc;
    const uint32_t xorshifted = uint32_t(((old >> 18u) ^ old) >> 27u);
    const uint32_t rot = uint32_t(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
  }
};

// One worker thread per instance: jobs run in submit order (the "device").
class Worker {
 public:
  Worker() : t_([this] { loop(); }) {}
  ~Worker() { stop(); }
  void post(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      q_.push_back(std::move(fn));
    }
    cv_.notify_one();
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
    }
    cv_.notify_one();
    if (t_.joinable()) t_.join();
  }

 private:
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
      if (q_.empty()) return;  // stop_ and drained
      auto fn = std::move(q_.front());
      q_.pop_front();
      lk.unlock();
      fn();
      lk.lock();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> q_;
  bool stop_ = false;
  std::thread t_;
};

EventRecord done_event(int32_t status, const char* message = nullptr) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    vc::fill_error(Status::Error(status, message ? message : "cancelled"), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

// What a text or prompt that begins with "break" gets. The '%' and the dash test how the message travels.
constexpr const char* kBreaks = "the stub engine stopped at 100%20 of its limit \xe2\x80\x94 raise max_new_tokens";

// ---------------------------------------------------------------- stub-tts
struct TtsJob {
  uint64_t id = 0;
  std::string text;
  uint64_t voice = 1;
  uint64_t seed = 0;
  int32_t format = MM_FORMAT_PCM;
  int32_t output = MM_OUTPUT_STREAM;
  std::atomic<bool> cancelled{false};
  // sessions
  bool session = false;
  int32_t phrases = 0;
  bool closed = false;
  int64_t sample_cursor = 0;
  int32_t chunk_cursor = 0;
};

class StubTts final : public vc::ModelInstance {
 public:
  StubTts(vc::EventSink* sink, int32_t chunk_delay_ms) : sink_(sink), delay_ms_(chunk_delay_ms) {}
  ~StubTts() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_TEXT_SESSIONS | MM_CAP_BATCH_INVARIANT |
                MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = kTtsRate;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "stub-tts emits pcm or f32 only", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
    if (p.speed != 0 && p.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "stub-tts supports speed 1.0 only", "speed");
    if (p.voice > 2) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    const std::string_view control = p.control_json ? p.control_json : "";
    const bool require_extended = control.find("\"require_extended_deadline\":true") != std::string_view::npos;
    const bool require_short = control.find("\"require_short_deadline\":true") != std::string_view::npos;
    if (require_extended || require_short) {
      using namespace std::chrono;
      const auto now = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
      const auto remaining = nanoseconds(p.deadline_ns - now);
      if (require_extended && remaining < minutes(15))
        return Status::Error(MM_ERR_INVALID_INPUT, "the default speech deadline was not extended", "input");
      if (require_short && (remaining <= nanoseconds(0) || remaining > seconds(2)))
        return Status::Error(MM_ERR_INVALID_INPUT, "the short speech deadline was not preserved", "input");
    }
    auto job = std::make_shared<TtsJob>();
    job->id = h.id;
    job->text.assign(p.text, p.text_len);
    job->voice = p.voice ? p.voice : 1;
    job->seed = (p.flags & MM_REQ_SEED) ? p.seed : 0x5eed;
    // Another sound, so a test can tell which parts of a text were asked for with expression.
    if (p.control_json && std::strstr(p.control_json, "\"emotion\":true")) job->seed ^= 1;
    // A part that goes on from the first one of a long text sounds different, for the server's tests.
    if (p.control_json && std::strstr(p.control_json, "\"continue_audio_b64\":\"UklGR") &&
        std::strstr(p.control_json, "\"continue_text\":\"Hello.\""))
      job->seed ^= 2;
    job->format = p.format;
    job->output = p.output;
    track(job);
    worker_.post([this, job] {
      // A text that begins with "break" fails as an engine that reaches its token limit: after the audio of a stream.
      const bool breaks = job->text.starts_with("break");
      if (!job->cancelled && !(breaks && job->output == MM_OUTPUT_COMPLETE)) render(*job, job->text, -1);
      if (job->cancelled) finish(job, MM_ERR_CANCELLED);
      else if (breaks) finish(job, MM_ERR_INVALID_INPUT, kBreaks);
      else finish(job, MM_OK);
    });
    return Status::Ok();
  }

  Status tts_session_open(const vc::RequestHandle& h, const mm_tts_session_params& p) override {
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_STREAM_FORMAT, "sessions emit pcm or f32", "format");
    if (p.speed != 0 && p.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "stub-tts supports speed 1.0 only", "speed");
    auto job = std::make_shared<TtsJob>();
    job->id = h.id;
    job->session = true;
    job->voice = p.voice ? p.voice : 1;
    job->seed = (p.flags & MM_REQ_SEED) ? p.seed : 0x5eed;
    job->format = p.format;
    track(job);
    return Status::Ok();
  }
  Status tts_session_append(uint64_t id, const char* text, size_t len) override {
    auto job = find(id);
    if (!job || !job->session) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown session");
    std::lock_guard<std::mutex> lk(mu_);
    if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "input already closed", "input");
    job->text.append(text ? text : "", text ? len : 0);
    return Status::Ok();
  }
  Status tts_session_commit(uint64_t id) override { return flush(id, false); }
  Status tts_session_done(uint64_t id) override { return flush(id, true); }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (std::strcmp(name, "alpha") == 0) { *out = 1; return Status::Ok(); }
    if (std::strcmp(name, "beta") == 0) { *out = 2; return Status::Ok(); }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > 2) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", v == 1 ? "alpha" : "beta");
    std::snprintf(out->language, sizeof out->language, "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = R"([{"name":"alpha","language":"en","kind":0},{"name":"beta","language":"en","kind":0}])";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    auto job = find(id);
    if (!job) return Status::Ok();
    job->cancelled = true;
    if (job->session) {
      bool post = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (!job->closed) {
          job->closed = true;
          post = true;
        }
      }
      if (post) worker_.post([this, job] { finish(job, MM_ERR_CANCELLED); });
    }
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = 1;
    out->n_buckets = 1;
    out->buckets[0] = 1;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
    return Status::Ok();
  }

  void shutdown() override {
    std::map<uint64_t, std::shared_ptr<TtsJob>> jobs;
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs = jobs_;
    }
    for (auto& kv : jobs) cancel(kv.first, MM_CANCEL_SHUTDOWN);
    worker_.stop();
  }

 private:
  void track(const std::shared_ptr<TtsJob>& job) {
    std::lock_guard<std::mutex> lk(mu_);
    jobs_[job->id] = job;
  }
  std::shared_ptr<TtsJob> find(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(id);
    return it == jobs_.end() ? nullptr : it->second;
  }
  void finish(const std::shared_ptr<TtsJob>& job, int32_t status, const char* message = nullptr) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (jobs_.erase(job->id) == 0) return;  // already finished
    }
    sink_->publish(job->id, done_event(status, message));
  }
  Status flush(uint64_t id, bool close) {
    auto job = find(id);
    if (!job || !job->session) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown session");
    std::string text;
    int32_t phrase = -1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "input already closed", "input");
      text.swap(job->text);
      if (!text.empty()) phrase = job->phrases++;
      if (close) job->closed = true;
    }
    worker_.post([this, job, text, phrase, close] {
      if (!text.empty() && !job->cancelled) {
        render(*job, text, phrase);
        EventRecord pd;
        pd.kind = MM_EVENT_PHRASE_DONE;
        pd.phrase_index = phrase;
        sink_->publish(job->id, std::move(pd));
      }
      if (close) finish(job, job->cancelled ? MM_ERR_CANCELLED : MM_OK);
    });
    return Status::Ok();
  }

  // Renders `text` and publishes AUDIO events (phrase >= 0: a session phrase).
  void render(TtsJob& job, const std::string& text, int32_t phrase) {
    const int64_t n = std::min<int64_t>(int64_t(text.size()) * kSamplesPerByte, kMaxSamples);
    uint64_t h = 1469598103934665603ULL;  // FNV-1a of the text: the noise stream depends on the input
    for (unsigned char c : text) h = (h ^ c) * 1099511628211ULL;
    Pcg32 rng(job.seed ^ h, job.voice);
    const double f = 220.0 + 20.0 * double(job.voice);
    std::vector<float> pcm(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      const double tone = 0.25 * std::sin(2.0 * 3.14159265358979323846 * f * double(i) / kTtsRate);
      const double noise = (double(rng.next()) / 4294967296.0 - 0.5) * 0.02;
      pcm[size_t(i)] = float(tone + noise);
    }
    const int64_t step = (job.output == MM_OUTPUT_COMPLETE && !job.session) ? std::max<int64_t>(n, 1) : kChunk;
    for (int64_t b = 0; b < n; b += step) {
      if (delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
      if (job.cancelled) return;
      const int64_t e = std::min(n, b + step);
      EventRecord ev;
      ev.kind = MM_EVENT_AUDIO;
      ev.sample_rate = kTtsRate;
      ev.sample_begin = job.sample_cursor;
      ev.samples = int32_t(e - b);
      ev.chunk_index = job.chunk_cursor++;
      ev.phrase_index = phrase;
      ev.is_final = e == n;
      if (job.format == MM_FORMAT_F32) {
        ev.data.resize(size_t(e - b) * 4);
        std::memcpy(ev.data.data(), pcm.data() + b, ev.data.size());
      } else {
        ev.data.resize(size_t(e - b) * 2);
        for (int64_t i = b; i < e; ++i) {
          const float x = std::max(-1.0f, std::min(1.0f, pcm[size_t(i)]));
          const int16_t s = int16_t(std::lrint(x * 32767.0f));
          std::memcpy(ev.data.data() + size_t(i - b) * 2, &s, 2);
        }
      }
      job.sample_cursor += e - b;
      sink_->publish(job.id, std::move(ev));
    }
  }

  vc::EventSink* sink_;
  int32_t delay_ms_ = 0;
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<TtsJob>> jobs_;
  Worker worker_;  // last: joined first on destruction
};

// ---------------------------------------------------------------- stub-asr
struct AsrJob {
  bool chinese = false;  // the prompt "chinese" gives two Chinese segments, the second one cut inside a character
  bool silent = false;  // the prompt "silence" stands for a recording without speech
  bool early = false;   // with the prompt "early", live audio gets some text before its end
  bool slow = false;    // the prompt "slow" takes half a second
  bool breaks = false;  // with the prompt "break", it fails after its text
  bool words = false;   // with the prompt "words", the transcript comes with three timed words
  bool zeros = false;   // with the prompt "zeros", the transcript says how many samples of live audio were zero
  bool speakers = false;  // with the prompt "speakers", or a latency, it is a diarizer: a turn that goes on, then two
                          // that ended
  bool crowd = false;     // the prompt "crowd" is a diarizer that uses all of its eight names
  uint64_t silent_samples = 0;
  std::string read;     // the prompt "read ..." gives the rest of the prompt as the text
  uint64_t id = 0;
  int32_t input = 0;
  int32_t rate = 16000;
  uint64_t bytes = 0;
  std::atomic<bool> cancelled{false};
  bool closed = false;
};

class StubAsr final : public vc::ModelInstance {
 public:
  StubAsr(vc::EventSink* sink, int32_t max_audio_s) : sink_(sink), max_audio_s_(max_audio_s) {}
  ~StubAsr() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_BATCH_INVARIANT;
    out->sample_rate = 16000;
    out->max_audio_s = max_audio_s_;
  }

  Status asr_submit(const vc::RequestHandle& h, const mm_asr_params& p) override {
    if (refused(p)) return Status::Error(MM_ERR_OVERLOADED, "too many requests");
    auto job = open(h, p);
    job->bytes = p.audio_len;
    job->closed = true;
    worker_.post([this, job] { transcribe(job); });
    return Status::Ok();
  }
  Status asr_stream_open(const vc::RequestHandle& h, const mm_asr_params& p) override {
    if (refused(p)) return Status::Error(MM_ERR_OVERLOADED, "too many requests");
    open(h, p);
    return Status::Ok();
  }
  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(id);
    if (it == jobs_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    if (!audio && len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL");
    it->second->bytes += len;
    if (it->second->zeros) {
      const auto* samples = static_cast<const float*>(audio);
      it->second->silent_samples += uint64_t(std::count(samples, samples + len / sizeof(float), 0.f));
    }
    if (it->second->speakers && it->second->bytes == len)
      worker_.post([this, id] { sink_->publish(id, turn("speaker_0", 0, 500, false)); });
    if (std::exchange(it->second->early, false))
      worker_.post([this, id] {
        EventRecord text;
        text.kind = MM_EVENT_TRANSCRIPT;
        text.text = "early ";
        sink_->publish(id, std::move(text));
      });
    return Status::Ok();
  }
  Status asr_stream_finalize(uint64_t id) override {
    std::shared_ptr<AsrJob> job;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
      it->second->closed = true;
      job = it->second;
    }
    worker_.post([this, job] { transcribe(job); });
    return Status::Ok();
  }
  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<AsrJob> job;
    bool post = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return Status::Ok();
      job = it->second;
      job->cancelled = true;
      if (!job->closed) {
        job->closed = true;
        post = true;
      }
    }
    if (post) worker_.post([this, job] { transcribe(job); });
    return Status::Ok();
  }
  void shutdown() override {
    std::map<uint64_t, std::shared_ptr<AsrJob>> jobs;
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs = jobs_;
    }
    for (auto& kv : jobs) cancel(kv.first, MM_CANCEL_SHUTDOWN);
    worker_.stop();
  }

 private:
  // Every second request with the prompt "busy" is refused, so the second part of a long recording is.
  bool refused(const mm_asr_params& p) { return p.prompt && std::string_view(p.prompt) == "busy" && busy_++ % 2; }
  std::shared_ptr<AsrJob> open(const vc::RequestHandle& h, const mm_asr_params& p) {
    auto job = std::make_shared<AsrJob>();
    job->id = h.id;
    job->input = p.input;
    job->rate = p.input == MM_AUDIO_IN_ENCODED ? 16000 : p.sample_rate;
    job->chinese = p.prompt && std::string_view(p.prompt) == "chinese";
    job->silent = p.prompt && std::string_view(p.prompt) == "silence";
    job->early = p.prompt && std::string_view(p.prompt) == "early";
    job->slow = p.prompt && std::string_view(p.prompt) == "slow";
    job->breaks = p.prompt && std::string_view(p.prompt) == "break";
    job->words = p.prompt && std::string_view(p.prompt) == "words";
    job->zeros = p.prompt && std::string_view(p.prompt) == "zeros";
    job->crowd = p.prompt && std::string_view(p.prompt) == "crowd";
    job->speakers = job->crowd || (p.prompt && std::string_view(p.prompt) == "speakers") ||
                    (p.control_json && std::string_view(p.control_json).find("latency") != std::string_view::npos);
    if (p.prompt && std::string_view(p.prompt).starts_with("read ")) job->read = p.prompt + 5;
    if (p.prompt && std::string_view(p.prompt) == "language") job->read = p.language ? p.language : "none";
    std::lock_guard<std::mutex> lk(mu_);
    jobs_[h.id] = job;
    return job;
  }
  static EventRecord turn(const std::string& speaker, int64_t from, int64_t to, bool over) {
    EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.is_final = over;
    if (over) event.text = speaker;
    event.t0_ms = from;
    event.t1_ms = to;
    event.fields_json = "{\"speaker\":\"" + speaker + "\"}";
    return event;
  }
  void transcribe(const std::shared_ptr<AsrJob>& job) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (jobs_.erase(job->id) == 0) return;
    }
    if (job->cancelled) {
      sink_->publish(job->id, done_event(MM_ERR_CANCELLED));
      return;
    }
    if (job->slow) std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const uint64_t samples = job->input == MM_AUDIO_IN_PCM_F32   ? job->bytes / 4
                             : job->input == MM_AUDIO_IN_PCM_S16 ? job->bytes / 2
                                                                 : job->bytes;
    EventRecord t;
    t.kind = MM_EVENT_TRANSCRIPT;
    t.is_final = 1;
    t.segment_index = 0;
    if (!job->silent) t.text = "stub transcript: " + std::to_string(samples) + " samples at " + std::to_string(job->rate) + " Hz";
    if (job->zeros) t.text += ", " + std::to_string(job->silent_samples) + " of them zero";
    if (!job->read.empty()) t.text = job->read;
    t.t0_ms = 0;
    t.t1_ms = job->rate > 0 ? int64_t(samples * 1000 / uint64_t(job->rate)) : -1;
    if (job->speakers) {
      sink_->publish(job->id, turn("speaker_0", 0, 1500, true));
      for (int i = 7; job->crowd && i > 1; --i) sink_->publish(job->id, turn("speaker_" + std::to_string(i), 0, 1500, true));
      t = turn("speaker_1", 1250, 62500, true);
    }
    if (job->chinese) {
      EventRecord first = t;
      first.text = "大家好。";
      sink_->publish(job->id, std::move(first));
      t.segment_index = 1;
      t.text = "今天天气很好。\xe4\xbd";
    }
    // The prompt "words" stands for a model that times its words.
    if (job->words) t.fields_json = R"({"words":[{"word":"a<b","start":0.25,"end":0.5},{"word":"二","start":0.5,"end":0.5},{"word":"c","start":1.5,"end":2}]})";
    sink_->publish(job->id, std::move(t));
    sink_->publish(job->id, job->breaks ? done_event(MM_ERR_INVALID_INPUT, kBreaks) : done_event(MM_OK));
  }

  vc::EventSink* sink_;
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<AsrJob>> jobs_;
  std::atomic<unsigned> busy_{0};
  const int32_t max_audio_s_;
  Worker worker_;
};

class StubTtsPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "stub-tts"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_TEXT_SESSIONS; }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    vc::json::Value opt;
    std::string err;
    if (!vc::json::parse(ctx.options_json, &opt, &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "options_json");
    *out = std::make_unique<StubTts>(ctx.sink, int32_t(opt.number_or("chunk_delay_ms", 0)));
    return Status::Ok();
  }
};

class StubAsrPlugin final : public vc::ModelPlugin {
 public:
  explicit StubAsrPlugin(const char* name) : name_(name) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN; }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    vc::json::Value opt;
    std::string err;
    if (!vc::json::parse(ctx.options_json, &opt, &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "options_json");
    *out = std::make_unique<StubAsr>(ctx.sink, int32_t(opt.number_or("max_audio_s", 20)));
    return Status::Ok();
  }

 private:
  const char* name_;
};

}  // namespace

MM_DECLARE_PLUGINS(stub) {
  static StubTtsPlugin tts;
  static StubAsrPlugin asr{"stub-asr"};
  static StubAsrPlugin splits{"moonshine-stub"};  // the server leaves a live stream of a Moonshine model uncut
  registry.add(&tts);
  registry.add(&asr);
  registry.add(&splits);
}
