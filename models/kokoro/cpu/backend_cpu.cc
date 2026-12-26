// kokoro cpu-avx2 / cpu-neon backend (lanes cpu-zen2-6c, cpu-x86_64, android-arm64): the tts08 CPU executor running
// the Kokoro-82M graph (engine/mm_kokoro.{h,cpp}) behind vc::ModelInstance. No Python in this process: the text front
// end is the out-of-process misaki helper pool (../frontend/g2p_helper.h).
//
// Request path:
//   tts_submit -> validate -> G2P queue -> G2P threads (one per helper process) -> KPipeline chunks (ids, style row)
//   -> ready queue -> one of K engine threads, each owning one executor (an InferenceModel whose packed weights are
//   views of executor 0's: one weight copy per process) -> segments in order -> int16 -> events.
// Parallelism (adaptive, KOKORO-31): when a segment starts, its executor takes max(1, budget / active) OpenMP threads,
// where `active` counts the requests in synthesis; a lone request spans the whole CPU budget (c1 latency) and a
// saturated server runs one thread per request (throughput). The AdaIN statistics are thread-count invariant
// (kt_adain_det), so a request's bytes do not depend on the thread count or on the other requests (c1 == c64 bytes).
// RNG: one torch-compatible CPU stream per request, seeded with the request seed and kept across its segments, exactly
// as torch.manual_seed(seed) once per request in the PyTorch reference (the board worker), so seeded requests draw the
// reference's noise.
//
// Options (mm_model_desc.options_json), all optional:
//   "instances": K executors (default = threads budget), "threads": OpenMP budget (default = CPUs in the process
//   affinity mask), "adaptive": true, "g2p_instances": 2, "g2p_langs": "a", "g2p_cmd": [...],
//   "default_voice": "af_heart", "warmup": 0, "verify_sha256": true, "max_input_chars": 100000
#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../frontend/g2p_helper.h"
#include "../backend.h"
#include "engine/mm_kokoro.h"

namespace mm_kokoro {

namespace {

using vc::EventRecord;
using vc::Status;

int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

int affinity_cpus() {
#if defined(__linux__)
  cpu_set_t s;
  CPU_ZERO(&s);
  if (sched_getaffinity(0, sizeof s, &s) == 0) return CPU_COUNT(&s);
#endif
  return int(std::thread::hardware_concurrency());
}

struct Seg {
  std::vector<int32_t> ids;
  int style_row = 0;
};

struct Job {
  uint64_t id = 0;
  std::string text, lang;
  int voice = 1;
  uint64_t seed = 0;
  float speed = 1.f;
  int32_t format = MM_FORMAT_PCM, output = MM_OUTPUT_STREAM;
  int64_t deadline_ns = 0, submit_ns = 0;
  std::atomic<bool> cancelled{false};
  std::atomic<int> stop{0};  // the engine's cooperative cancel flag (vck_set_cancel_flag): set with `cancelled`
  bool running = false, finished = false;  // guarded by the instance mutex
  std::vector<Seg> segs;
  int64_t sample_cursor = 0;
  int32_t chunk_cursor = 0;
  std::vector<uint8_t> complete;  // MM_OUTPUT_COMPLETE / STREAM_FILE buffer
};

struct Executor {
  vck_model* m = nullptr;
  size_t shared_bytes = 0;
};

class KokoroCpu final : public vc::ModelInstance {
 public:
  KokoroCpu(vc::EventSink* sink, Pack pack, std::unique_ptr<G2PPool> g2p, std::string langs, size_t max_chars)
      : sink_(sink), pack_(std::move(pack)), g2p_(std::move(g2p)), langs_(std::move(langs)), max_chars_(max_chars) {}
  ~KokoroCpu() override {
    shutdown();
    for (auto& x : ex_)
      if (x.m) vck_free_model(x.m);
  }

  Status start(const std::string& arch, const std::string& weights, int instances, int budget, bool adaptive, int warmup) {
    budget_ = std::max(1, budget);
    adaptive_ = adaptive;
    const int64_t t0 = now_ns();
    ex_.resize(size_t(std::max(1, instances)));
    // Without adaptive threading each executor keeps this share; with it, run_job picks a count per segment.
    const int threads = adaptive ? budget_ : std::max(1, budget_ / int(ex_.size()));
    arch_ = arch;
    weights_ = weights;
    load_threads_ = threads;
    // Executor 0 loads before the model is ready. The others load behind it, on one thread of their own, because each
    // load derives and packs every weight again before it takes executor 0's copy. A warm-up speaks on every executor,
    // so it needs them all first.
    for (size_t i = 0; i < (warmup > 0 ? ex_.size() : size_t(1)); ++i)
      if (!load_executor(i))
        return Status::Error(MM_ERR_INTERNAL, std::string("kokoro cpu: load failed: ") + vck_last_error(), "pack");
    load_s_ = double(now_ns() - t0) / 1e9;
    Status ws = warm(warmup);
    if (!ws.ok()) return ws;
    idle_.reserve(ex_.size());
    for (size_t i = ex_.size(); i-- > 0;)
      if (ex_[i].m) idle_.push_back(i);  // executor 0 on top
    for (size_t i = 0; i < ex_.size(); ++i) engine_threads_.emplace_back([this, i] { engine_loop(i); });
    if (warmup <= 0 && ex_.size() > 1) loader_ = std::thread([this] { load_the_rest(); });
    for (int i = 0; i < g2p_->instances(); ++i) g2p_threads_.emplace_back([this] { g2p_loop(); });
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_SEEDED_DETERMINISM | MM_CAP_BATCH_INVARIANT;
    out->sample_rate = kSampleRate;
    out->precision_tier = MM_TIER_X;
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    size_t act = 0;
    for (const auto& x : ex_) act += vck_activation_bytes(x.m);
    char mem0[512] = "{}";
    if (!ex_.empty()) vck_memory_json(ex_[0].m, mem0, sizeof mem0);
    char b[1400];
    std::snprintf(b, sizeof b,
                  "{\"backend\":\"cpu\",\"build\":%s,\"executors\":%zu,\"threads_budget\":%d,\"adaptive\":%s,"
                  "\"weights_shared_bytes\":%zu,\"activation_bytes\":%zu,\"load_s\":%.3f,\"active\":%d,\"max_active\":%d,"
                  "\"requests\":%llu,\"segments\":%llu,\"engine_busy_s\":%.3f,\"g2p_queue\":%zu,\"ready_queue\":%zu,"
                  "\"g2p_calls\":%llu,\"g2p_respawns\":%llu,\"g2p_ms_total\":%.1f,\"executor0_memory\":%s}",
                  vc::json::quote(vck_build_info()).c_str(), ex_.size(), budget_, adaptive_ ? "true" : "false", shared_bytes_,
                  act, load_s_, active_, max_active_, (unsigned long long)requests_, (unsigned long long)segments_,
                  busy_ns_ / 1e9, g2pq_.size(), readyq_.size(), (unsigned long long)(g2p_ ? g2p_->calls() : 0),
                  (unsigned long long)(g2p_ ? g2p_->respawns() : 0), g2p_ns_ / 1e6, mem0);
    return b;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be empty", "input");
    if (p.text_len > max_chars_) return Status::Error(MM_ERR_REQUEST_TOO_LARGE, "input is too long", "input");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && p.format != MM_FORMAT_WAV)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "kokoro emits pcm, wav or f32", "response_format");
    if (p.sampler.present) return Status::Error(MM_ERR_INVALID_REQUEST, "kokoro has no sampler settings", "sampler");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "kokoro has no request controls", "control_json");
    if (p.marking == MM_MARKING_WATERMARK)
      return Status::Error(MM_ERR_UNSUPPORTED, "kokoro has no watermark yet", "marking");
    const double speed = p.speed == 0.0 ? 1.0 : p.speed;
    if (!(speed >= 0.5 && speed <= 2.0)) return Status::Error(MM_ERR_INVALID_REQUEST, "speed must be between 0.5 and 2", "speed");
    const uint64_t voice = p.voice ? p.voice : uint64_t(pack_.default_voice);
    if (voice < 1 || voice > pack_.voices.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    std::string lang = lang_of(int(voice));
    if (lang.empty()) return Status::Error(MM_ERR_INVALID_VOICE, "this voice's language is not served here", "voice");
    if (p.language && *p.language) {
      lang = request_language(p.language, lang);
      if (lang.empty() || langs_.find(lang) == std::string::npos)
        return Status::Error(MM_ERR_UNSUPPORTED, "Kokoro language is not loaded; see g2p_langs", "language");
    }
    auto job = std::make_shared<Job>();
    job->id = h.id;
    job->text.assign(p.text, p.text_len);
    job->lang = lang;
    job->voice = int(voice);
    job->seed = (p.flags & MM_REQ_SEED) ? p.seed : 0;
    job->speed = float(speed);
    job->format = p.format;
    job->output = p.output;
    job->deadline_ns = p.deadline_ns;
    job->submit_ns = now_ns();
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_[job->id] = job;
      g2pq_.push_back(job);
    }
    g2p_cv_.notify_one();
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    uint64_t id = 0;
    Status s = resolve_voice(&pack_, name ? name : "", &id);
    if (!s.ok()) return s;
    if (lang_of(int(id)).empty()) return Status::Error(MM_ERR_INVALID_VOICE, std::string("voice '") + name + "' is not served here (g2p_langs)", "voice");
    *out = id;
    return Status::Ok();
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > pack_.voices.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", pack_.voice_names[v - 1].c_str());
    std::snprintf(out->language, sizeof out->language, "%s", language_label(pack_.voice_names[v - 1].front()));
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string o = "[";
    bool first = true;
    for (size_t i = 0; i < pack_.voice_names.size(); ++i) {
      const std::string l = lang_of(int(i) + 1);
      if (l.empty()) continue;
      o += first ? "" : ",";
      first = false;
      o += "{\"name\":" + vc::json::quote(pack_.voice_names[i]) + ",\"language\":\"" + language_label(l.front()) +
           "\",\"kind\":0}";
    }
    *out = o + "]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::shared_ptr<Job> job;
    bool finish_now = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return Status::Ok();
      job = it->second;
      job->cancelled = true;
      job->stop.store(1, std::memory_order_relaxed);  // a running synthesis stops before its next graph node
      auto q = std::find(g2pq_.begin(), g2pq_.end(), job);
      if (q != g2pq_.end()) {
        g2pq_.erase(q);
        finish_now = true;
      }
      auto r = std::find(readyq_.begin(), readyq_.end(), job);
      if (r != readyq_.end()) {
        readyq_.erase(r);
        finish_now = true;
      }
      // a job in G2P or in synthesis is finished by its thread at the next segment boundary
    }
    if (finish_now) finish(job, reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED, "cancelled");
    return Status::Ok();
  }
  void release(uint64_t) override {}

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = 1;  // no cross-request batching on CPU: K concurrent executors instead
    out->n_buckets = 1;
    out->buckets[0] = 1;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_STANDARD;
    out->max_queue = 0;
    return Status::Ok();
  }

  void shutdown() override {
    if (stopping_.exchange(true)) return;
    std::vector<std::shared_ptr<Job>> live;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : jobs_) live.push_back(kv.second);
    }
    for (auto& j : live) cancel(j->id, MM_CANCEL_SHUTDOWN);
    g2p_cv_.notify_all();
    eng_cv_.notify_all();
    if (g2p_) g2p_->stop();
    for (auto& t : g2p_threads_)
      if (t.joinable()) t.join();
    for (auto& t : engine_threads_)
      if (t.joinable()) t.join();
    if (loader_.joinable()) loader_.join();
    {
      std::lock_guard<std::mutex> lk(mu_);
      g2p_.reset();  // closes the helpers' stdin: they exit
    }
    std::vector<std::shared_ptr<Job>> rest;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : jobs_) rest.push_back(kv.second);
    }
    for (auto& j : rest) finish(j, MM_ERR_CANCELLED, "model unloaded");
  }

 private:
  std::string lang_of(int voice) const {
    const char c = pack_.voice_names[size_t(voice - 1)][0];
    if (*language_label(c) && langs_.find(c) != std::string::npos) return std::string(1, c);
    return "";
  }

  void finish(const std::shared_ptr<Job>& job, int32_t status, const char* msg) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (job->finished) return;
      job->finished = true;
      jobs_.erase(job->id);
    }
    EventRecord ev;
    ev.kind = MM_EVENT_DONE;
    ev.status = status;
    if (status != MM_OK) {
      vc::fill_error(Status::Error(status, msg ? msg : "failed"), &ev.error);
      ev.has_error = true;
    }
    sink_->publish(job->id, std::move(ev));
  }

  Status phonemize_stream(const Job& job, std::vector<std::string>* chunks) {
    std::vector<std::vector<std::string>> lines;
    std::istringstream text(job.text);
    for (std::string line; std::getline(text, line);) {
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
      if (Status s = g2p_->phonemize(sentence_lines(line), job.lang, &lines.emplace_back()); !s.ok()) return s;
    }
    *chunks = stream_pieces(lines);
    return Status::Ok();
  }

  void g2p_loop() {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        g2p_cv_.wait(lk, [&] { return stopping_ || !g2pq_.empty(); });
        if (stopping_) return;
        job = g2pq_.front();
        g2pq_.pop_front();
      }
      if (job->cancelled) {
        finish(job, MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      std::vector<std::string> chunks;
      const int64_t t0 = now_ns();
      Status s = !g2p_ ? Status::Error(MM_ERR_CANCELLED, "stopping")
                 : job->output == MM_OUTPUT_STREAM ? phonemize_stream(*job, &chunks)
                                                   : g2p_->phonemize(job->text, job->lang, &chunks);
      const int64_t t1 = now_ns();
      if (!s.ok()) {
        finish(job, s.code, s.message.c_str());
        continue;
      }
      std::vector<Seg> segs;
      for (const auto& c : chunks) {
        Seg sg;
        std::vector<int> ids;
        phonemes_to_ids(pack_, c, &ids, &sg.style_row);
        if (ids.size() <= 2) continue;  // nothing speakable in this chunk (KPipeline yields no audio for it)
        sg.ids.assign(ids.begin(), ids.end());
        segs.push_back(std::move(sg));
      }
      if (segs.empty()) {
        finish(job, MM_ERR_INVALID_INPUT, "the input has no speakable text");
        continue;
      }
      bool drop = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        g2p_ns_ += double(t1 - t0);
        if (job->cancelled || job->finished) {
          drop = true;
        } else {
          job->segs = std::move(segs);
          readyq_.push_back(job);
        }
      }
      if (drop) finish(job, MM_ERR_CANCELLED, "cancelled");
      else eng_cv_.notify_all();  // only the executor on top of idle_ takes it
    }
  }

  // Warm-up before the instance is visible: grows each executor's activation buffers and pages its weights in.
  // Always checks that the front end phonemizes, so a broken one fails the load; n adds test syntheses per executor.
  Status warm(int n) {
    std::vector<std::string> chunks;
    Status s = g2p_->phonemize("Hello there. This is a short warm up sentence for the engine, with a few more words.",
                               langs_.substr(0, 1), &chunks);
    if (!s.ok()) return s;
    if (chunks.empty()) return Status::Error(MM_ERR_INTERNAL, "kokoro warm-up: no phonemes");
    if (n <= 0) return Status::Ok();
    std::vector<int> ids;
    int row = 0;
    phonemes_to_ids(pack_, chunks[0], &ids, &row);
    std::vector<int32_t> ids32(ids.begin(), ids.end());
    const float* style = pack_.voices[size_t(pack_.default_voice - 1)].data() + size_t(row) * kStyleDim;
    std::vector<std::thread> ts;
    std::atomic<int> bad{0};
    const int per = std::max(1, budget_ / int(ex_.size()));
    for (auto& x : ex_)
      ts.emplace_back([&, m = x.m] {
        vck_set_threads(m, per);
        for (int r = 0; r < n; ++r) {
          vck_rng* rng = vck_rng_new(0);
          float* a = nullptr;
          size_t len = 0;
          if (vck_synthesize(m, ids32.data(), ids32.size(), style, 1.f, rng, &a, &len) != 0) bad++;
          vck_free(a);
          vck_rng_free(rng);
        }
      });
    for (auto& t : ts) t.join();
    if (bad) return Status::Error(MM_ERR_INTERNAL, std::string("kokoro warm-up failed: ") + vck_last_error());
    return Status::Ok();
  }

  // Executor i's model: its own weights for 0, a view of executor 0's for the rest.
  bool load_executor(size_t i) {
    vck_model* m = nullptr;
    size_t shared = 0;
    const int rc = i == 0 ? vck_load(arch_.c_str(), weights_.c_str(), load_threads_, &m)
                          : vck_load_shared(arch_.c_str(), weights_.c_str(), load_threads_, ex_[0].m, &m, &shared);
    if (rc != 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    ex_[i] = Executor{m, shared};
    shared_bytes_ += shared;
    return true;
  }

  // Loads executors 1.. while the model already serves, and puts each below the executors that have spoken.
  // One thread for all of them: a load's temporary memory is large, and on the engine threads it would stay with each
  // one's allocator arena and add to what that executor holds later.
  void load_the_rest() {
    for (size_t i = 1; i < ex_.size() && !stopping_; ++i) {
      if (!load_executor(i)) {
        std::fprintf(stderr, "kokoro cpu: executor %zu did not load, the others serve: %s\n", i, vck_last_error());
        continue;
      }
      std::lock_guard<std::mutex> lk(mu_);
      idle_.insert(idle_.begin(), i);
      eng_cv_.notify_all();
    }
  }

  void engine_loop(size_t slot) {
    vck_model* m = nullptr;
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        // The executor that finished last takes the next request. An executor keeps working memory sized to the longest
        // text it has spoken, so requests that arrive one at a time must reuse one and not go round all of them.
        eng_cv_.wait(lk, [&] { return stopping_ || (!readyq_.empty() && !idle_.empty() && idle_.back() == slot); });
        if (stopping_) return;
        idle_.pop_back();
        m = ex_[slot].m;
        job = readyq_.front();
        readyq_.pop_front();
        job->running = true;
        ++active_;
        max_active_ = std::max(max_active_, active_);
        ++requests_;
        if (!readyq_.empty() && !idle_.empty()) eng_cv_.notify_all();
      }
      run_job(m, *job, job);
      {
        std::lock_guard<std::mutex> lk(mu_);
        --active_;
        idle_.push_back(slot);
      }
    }
  }

  void run_job(vck_model* m, Job& job, const std::shared_ptr<Job>& ref) {
    vck_rng* rng = vck_rng_new(job.seed);
    vck_set_cancel_flag(m, &job.stop);
    const float* voice = pack_.voices[size_t(job.voice - 1)].data();
    int32_t status = MM_OK;
    std::string msg;
    for (size_t i = 0; i < job.segs.size(); ++i) {
      if (job.cancelled) { status = MM_ERR_CANCELLED; msg = "cancelled"; break; }
      if (job.deadline_ns && now_ns() > job.deadline_ns) { status = MM_ERR_DEADLINE_EXCEEDED; msg = "deadline exceeded"; break; }
      if (adaptive_) {
        int act;
        {
          std::lock_guard<std::mutex> lk(mu_);
          act = active_;
        }
        vck_set_threads(m, std::max(1, budget_ / std::max(1, act)));
      }
      const Seg& s = job.segs[i];
      float* a = nullptr;
      size_t n = 0;
      const int64_t t0 = now_ns();
      const int rc = vck_synthesize(m, s.ids.data(), s.ids.size(), voice + size_t(s.style_row) * kStyleDim, job.speed, rng,
                                    &a, &n);
      const int64_t t1 = now_ns();
      {
        std::lock_guard<std::mutex> lk(mu_);
        busy_ns_ += double(t1 - t0);
        ++segments_;
      }
      if (rc == VCK_CANCELLED) {
        status = MM_ERR_CANCELLED;
        msg = "cancelled";
        vck_free(a);
        break;
      }
      if (rc != 0) {
        status = MM_ERR_SPEECH_GENERATION_FAILED;
        msg = std::string("kokoro engine: ") + vck_last_error();
        vck_free(a);
        break;
      }
      // Every piece starts with 0.3 s of silence and ends with more, which is longer than Kokoro pauses between sentences.
      // A later piece of a stream keeps 50 ms of it.
      size_t quiet = 0;
      constexpr size_t keep = kSampleRate / 20;
      if (i && job.output == MM_OUTPUT_STREAM)
        while (quiet + keep < n && std::abs(a[quiet + keep]) < 0.003f) ++quiet;
      publish_audio(job, int(i), a + quiet, n - quiet, i + 1 == job.segs.size());
      vck_free(a);
    }
    vck_set_cancel_flag(m, nullptr);
    vck_rng_free(rng);
    finish(ref, status, msg.empty() ? nullptr : msg.c_str());
  }

  // Segments of one job are synthesised in order on one executor, so they are published as they come.
  void publish_audio(Job& job, int seg_index, const float* x, size_t n, bool last) {
    std::vector<uint8_t> bytes;
    if (job.format == MM_FORMAT_F32) {
      bytes.resize(n * 4);
      if (n) std::memcpy(bytes.data(), x, n * 4);
    } else {
      to_pcm16(x, n, &bytes);
    }
    const bool buffered = job.output != MM_OUTPUT_STREAM;
    if (buffered) {
      job.complete.insert(job.complete.end(), bytes.begin(), bytes.end());
      if (!last) {
        job.sample_cursor += int64_t(n);
        return;
      }
      bytes.swap(job.complete);
      if (job.format == MM_FORMAT_WAV) {
        std::vector<uint8_t> h = wav_header(uint32_t(bytes.size()));
        bytes.insert(bytes.begin(), h.begin(), h.end());
      }
    } else if (job.format == MM_FORMAT_WAV && job.chunk_cursor == 0) {
      std::vector<uint8_t> h = wav_header(0xFFFFFFFFu);
      bytes.insert(bytes.begin(), h.begin(), h.end());
    }
    const int64_t samples = buffered ? job.sample_cursor + int64_t(n) : int64_t(n);
    EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kSampleRate;
    ev.segment_index = buffered ? -1 : seg_index;
    ev.sample_begin = buffered ? 0 : job.sample_cursor;
    ev.samples = int32_t(samples);
    ev.chunk_index = job.chunk_cursor++;
    ev.is_final = last ? 1 : 0;
    ev.data = std::move(bytes);
    job.sample_cursor = buffered ? samples : job.sample_cursor + int64_t(n);
    sink_->publish(job.id, std::move(ev));
  }

  vc::EventSink* sink_;
  Pack pack_;
  std::unique_ptr<G2PPool> g2p_;
  std::string langs_;
  size_t max_chars_;
  std::vector<Executor> ex_;
  int budget_ = 1;
  bool adaptive_ = true;
  size_t shared_bytes_ = 0;
  double load_s_ = 0;

  mutable std::mutex mu_;
  std::condition_variable g2p_cv_, eng_cv_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::deque<std::shared_ptr<Job>> g2pq_, readyq_;
  std::vector<size_t> idle_;  // executors waiting for a request, the one that finished last at the back
  std::string arch_, weights_;
  int load_threads_ = 1;
  std::atomic<bool> stopping_{false};
  int active_ = 0, max_active_ = 0;
  uint64_t requests_ = 0, segments_ = 0;
  double busy_ns_ = 0, g2p_ns_ = 0;
  std::vector<std::thread> g2p_threads_, engine_threads_;
  std::thread loader_;
};

std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> o;
  std::string cur;
  for (char c : s) {
    if (c == ' ') {
      if (!cur.empty()) o.push_back(cur);
      cur.clear();
    } else {
      cur += c;
    }
  }
  if (!cur.empty()) o.push_back(cur);
  return o;
}

}  // namespace

Status make_cpu_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CPU) return Status::Error(MM_ERR_NO_BACKEND, "kokoro cpu backend needs device_kind cpu", "device");
  if (!ctx.desc->pack || !*ctx.desc->pack)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "kokoro needs desc.pack = the pack directory", "pack");
  vc::json::Value opt;
  std::string perr;
  if (!vc::json::parse(ctx.options_json, &opt, &perr)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
  const std::string dir = ctx.desc->pack;
  const bool gguf = dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;  // the GGUF pack (gguf_pack.h)
  Pack pack;
  Status s = load_pack(dir, opt.bool_or("verify_sha256", true), opt.string_or("default_voice", "af_heart"), &pack);
  if (!s.ok()) return s;
  if (ctx.desc->revision && *ctx.desc->revision && pack.revision != ctx.desc->revision)
    return Status::Error(MM_ERR_INTEGRITY, "kokoro pack revision " + pack.revision + " != requested " + ctx.desc->revision, "revision");

  const std::string langs = opt.string_or("g2p_langs", gguf ? kAllLangs : "a");
  G2PHelperOptions g;
  if (const vc::json::Value* c = opt.get("g2p_cmd"); c && c->is_array()) {
    for (const auto& a : c->arr) g.argv.push_back(a.str);
  } else if (const char* e = std::getenv("MM_KOKORO_G2P_CMD")) {
    g.argv = split_ws(e);
  } else if (gguf) {
    g.argv = {g2p_helper_path(), "--pack", dir};
  } else {
    g.argv = {"python3", dir + "/misaki_helper.py"};
  }
  g.instances = int(opt.number_or("g2p_instances", 2));
  g.env.push_back("MM_KOKORO_G2P_LANGS=" + langs);
  std::unique_ptr<G2PPool> pool;
  s = G2PPool::start(g, &pool);
  if (!s.ok()) return s;
  const int budget = int(opt.number_or("threads", affinity_cpus()));
  const int instances = int(opt.number_or("instances", budget));
  auto inst = std::make_unique<KokoroCpu>(ctx.sink, std::move(pack), std::move(pool), langs,
                                          size_t(opt.number_or("max_input_chars", 100000)));
  s = inst->start(gguf ? dir : dir + "/cpu/kokoro_fp32_arch.json", gguf ? dir : dir + "/cpu/kokoro_fp32.bin", instances, budget,
                  opt.bool_or("adaptive", true), int(opt.number_or("warmup", 0)));
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

#if defined(MM_KOKORO_HAS_ARM) && defined(MM_KOKORO_ARM_FROM_CPU)
// arm64 (lanes.json backend vcn-arm64): the same tts08 executor with its NEON kernels
// (cpu/backend.cmake defines both macros on aarch64 when no arm/backend.cmake provides its own backend).
Status make_arm_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
  return make_cpu_instance(ctx, out);
}
#endif

}  // namespace mm_kokoro
