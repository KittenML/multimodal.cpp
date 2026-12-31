// kokoro vck-cuda backend (lane nvidia-rtx3060, kokoro-cuda): the CUDA forward (kokoro_cuda.cu) behind vc::ModelInstance.
// Started from kokoro-hip's backend_hip.cc (a4905df): the request path, G2P pool and publishing are the same.
//
// Request path (no Python in this process):
//   tts_submit -> validate -> G2P queue -> G2P worker threads (one per out-of-process misaki helper, g2p_helper.h)
//   -> segments (KPipeline chunks: ids, style row, seed) -> engine queue -> ONE engine thread that, whenever the device
//   is free, takes every queued segment (<= max_batch) and runs one batched forward (kk_synth: requests packed along
//   time with per-request norms/LSTM state; stage B in micro-batches) -> int16 conversion -> events in segment order.
// Determinism: every kernel reduces in a fixed order that does not depend on the batch (k_gemm, k_conv_v2, per-segment
// norms/LSTM/scans), and the noise is Philox keyed by (segment seed, sample index), so a request's bytes do not
// depend on what it was batched with (MM_CAP_BATCH_INVARIANT; checked by kokoro_abi_check --invariance).
//
// Options (mm_model_desc.options_json), all optional:
//   "g2p_cmd": ["python3", "<pack>/misaki_helper.py"]  the helper command (env MM_KOKORO_G2P_CMD = one path also works)
//   "g2p_instances": 4, "g2p_langs": "a,b"   helper processes; misaki lang codes loaded in each (a = en-us, b = en-gb)
//   "default_voice": "af_heart", "max_batch": 16, "microbatch": 8, "arena_mb": 64 (each engine's activation arena at start; it grows to what the
//   batches need),
//   "max_batch_tokens": 2048 (token budget per batch, bounds the arena that long segments need), "warmup": 3,
//   "engines": 3 (execution contexts on the device, one engine thread each, sharing one weight copy: stage A of one
//   batch overlaps the generator of the other. The first takes any queued work; the others only while an engine is
//   busy and a second request is unfinished, or a cancelled request is still being computed, so requests sent one at a
//   time grow one activation arena),
//   "verify_sha256": true (false: the file is read ahead), "max_input_chars": 100000
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../frontend/g2p_helper.h"
#include "../prosody_only.h"
#include "../backend.h"
#include "kokoro_cuda.h"
#include "vc/read_ahead.h"

namespace mm_kokoro {

namespace {

using vc::EventRecord;
using vc::Status;

int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

struct Job {
  uint64_t id = 0;
  std::string text, lang;
  int voice = 1;
  uint64_t seed = 0;
  float speed = 1.f;
  int32_t format = MM_FORMAT_PCM, output = MM_OUTPUT_STREAM;
  int64_t deadline_ns = 0;
  std::atomic<bool> cancelled{false};
  // engine-thread state (guarded by the instance mutex for the counters, engine thread only for the audio)
  int nseg = 0, queued = 0, running = 0, published = 0;
  bool finished = false;
  bool orphaned = false;  // cancelled while an engine was computing it
  int64_t sample_cursor = 0;
  int32_t chunk_cursor = 0;
  std::vector<uint8_t> complete;  // MM_OUTPUT_COMPLETE / STREAM_FILE buffer
  // In-order delivery: with several engine threads a job's segments can finish out of order; they are held here
  // and published strictly by segment index (pub_mu serialises one job's publishing).
  std::mutex pub_mu;
  std::map<int, std::pair<std::vector<uint8_t>, int64_t>> held;  // segment index -> (bytes, samples)
  int next_pub = 0;
};

struct Seg {
  std::shared_ptr<Job> job;
  int index = 0;
  std::vector<int> ids;
  int style_row = 0;
  uint64_t seed = 0;
};

class KokoroCuda final : public vc::ModelInstance {
 public:
  KokoroCuda(vc::EventSink* sink, Pack pack, std::unique_ptr<G2PPool> g2p, std::string langs, int max_batch, size_t max_chars)
      : sink_(sink), pack_(std::move(pack)), g2p_(std::move(g2p)), max_batch_(max_batch), max_chars_(max_chars),
        langs_(std::move(langs)) {}
  ~KokoroCuda() override { shutdown(); }

  // Starts the engine thread (which creates the device engine on itself) and the G2P workers; blocks until warm.
  Status start(int device, const std::string& weights, int arena_mb, int microbatch, int warmup, int engines) {
    std::promise<Status> ready;
    auto fut = ready.get_future();
    engine_thread_ = std::thread([this, device, weights, arena_mb, microbatch, warmup, &ready] {
      if (const auto error = cudaSetDevice(device); error != cudaSuccess) {
        auto message = std::string("kokoro: cudaSetDevice failed (") + cudaGetErrorName(error) + "): " +
                       cudaGetErrorString(error);
        if (error == cudaErrorCompatNotSupportedOnDevice)
          message += ". Use the installed NVIDIA driver's libcuda.so.1 before the CUDA forward compatibility library";
        ready.set_value(Status::Error(MM_ERR_NO_BACKEND, std::move(message)));
        return;
      }
      eng_ = kk_create(weights.c_str(), device, arena_mb);
      if (!eng_) {
        ready.set_value(Status::Error(MM_ERR_INTERNAL, std::string("kokoro: engine create failed: ") + kk_last_error()));
        return;
      }
      kk_set_microbatch(eng_, microbatch);
      Status ws = warm(eng_, warmup);
      ready.set_value(ws);
      if (!ws.ok()) return;
      engine_loop(eng_);
    });
    Status s = fut.get();
    if (!s.ok()) {
      if (engine_thread_.joinable()) engine_thread_.join();
      if (eng_) kk_destroy(eng_);
      eng_ = nullptr;
      return s;
    }
    for (int i = 1; i < engines; ++i) {  // clones: own stream/arena/cuBLAS handle, the base engine's weights
      std::promise<Status> r2;
      auto f2 = r2.get_future();
      clone_threads_.emplace_back([this, device, arena_mb, microbatch, &r2] {
        kk_engine* c = nullptr;
        if (cudaSetDevice(device) == cudaSuccess) c = kk_clone(eng_, arena_mb);
        if (!c) {
          r2.set_value(Status::Error(MM_ERR_INTERNAL, std::string("kokoro: engine clone failed: ") + kk_last_error()));
          return;
        }
        kk_set_microbatch(c, microbatch);
        {
          std::lock_guard<std::mutex> lk(mu_);
          clones_.push_back(c);
        }
        Status ws = warm(c, 1);
        r2.set_value(ws);
        if (!ws.ok()) return;
        engine_loop(c);
      });
      Status cs = f2.get();
      if (!cs.ok()) {
        shutdown();
        return cs;
      }
    }
    for (int i = 0; i < g2p_->instances(); ++i) g2p_threads_.emplace_back([this] { g2p_loop(); });
    return Status::Ok();
  }

  void set_max_batch_tokens(int t) { max_batch_tokens_ = std::max(64, t); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_SEEDED_DETERMINISM |
                MM_CAP_BATCH_INVARIANT;
    out->sample_rate = kSampleRate;
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    char b[1024];
    std::snprintf(b, sizeof b,
                  "{\"backend\":\"vck-cuda\",\"batches\":%llu,\"segments\":%llu,\"engine_busy_s\":%.3f,\"queue_segments\":%zu,"
                  "\"g2p_queue\":%zu,\"g2p_calls\":%llu,\"g2p_respawns\":%llu,\"max_batch_seen\":%d,\"engines\":%zu,"
                  "\"arena_peak_mb\":%zu,\"last_profile\":%s}",
                  (unsigned long long)batches_, (unsigned long long)segments_, busy_ns_ / 1e9, segq_.size(), g2pq_.size(),
                  (unsigned long long)(g2p_ ? g2p_->calls() : 0), (unsigned long long)(g2p_ ? g2p_->respawns() : 0), max_batch_seen_, clones_.size() + 1, arena_peak_ >> 20,
                  vc::json::quote(last_profile_).c_str());
    return b;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be empty", "input");
    if (too_long({p.text, p.text_len}, max_chars_)) return Status::Error(MM_ERR_REQUEST_TOO_LARGE, "input is too long", "input");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && p.format != MM_FORMAT_WAV)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "kokoro emits pcm, wav or f32", "response_format");
    if (p.sampler.present)
      return Status::Error(MM_ERR_INVALID_REQUEST, "kokoro has no sampler settings", "sampler");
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
        return unavailable_language(langs_);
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
      auto q = std::find(g2pq_.begin(), g2pq_.end(), job);
      if (q != g2pq_.end()) {  // still waiting for the front end
        g2pq_.erase(q);
        finish_now = true;
      } else {  // drop its queued segments; running ones are skipped at the engine's next checkpoint
        if (job->queued > 0) {
          segq_.erase(std::remove_if(segq_.begin(), segq_.end(), [&](const Seg& s) { return s.job == job; }), segq_.end());
          job->queued = 0;
        }
        if (job->running > 0 && !job->orphaned) {
          job->orphaned = true;
          ++orphaned_;
        }
        finish_now = true;  // the client sees the cancel now; engine threads discard this job's output
      }
    }
    if (finish_now) {
      { std::lock_guard<std::mutex> pl(job->pub_mu); }  // a publish in progress completes before DONE; later ones see cancelled
      finish(job, reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED, "cancelled");
    }
    return Status::Ok();
  }
  void release(uint64_t) override {}

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = max_batch_;
    out->n_buckets = 1;
    out->buckets[0] = max_batch_;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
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
    helper_cv_.notify_all();
    if (g2p_) g2p_->stop();  // wakes workers waiting for a helper; a call in progress finishes (helpers are alive)
    for (auto& t : g2p_threads_)
      if (t.joinable()) t.join();
    if (engine_thread_.joinable()) engine_thread_.join();
    for (auto& t : clone_threads_)
      if (t.joinable()) t.join();
    for (kk_engine* c : clones_) kk_destroy(c);  // clones first: they use the base engine's weights
    clones_.clear();
    if (eng_) kk_destroy(eng_);
    eng_ = nullptr;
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
      vc::fill_error(Status::Error(status, msg), &ev.error);
      ev.has_error = true;
    }
    sink_->publish(job->id, std::move(ev));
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
      Status s = g2p_ ? g2p_->phonemize(job->text, job->lang, &chunks) : Status::Error(MM_ERR_CANCELLED, "stopping");
      if (!s.ok()) {
        finish(job, s.code, s.message.c_str());
        continue;
      }
      if (reject_prosody_only(chunks, job->text)) {
        finish(job, MM_ERR_INVALID_INPUT, "the input has no speakable text");
        continue;
      }
      std::vector<Seg> segs;
      for (size_t i = 0; i < chunks.size(); ++i) {
        Seg sg;
        sg.job = job;
        sg.index = int(segs.size());
        phonemes_to_ids(pack_, chunks[i], &sg.ids, &sg.style_row);
        if (sg.ids.size() <= 2) continue;  // nothing speakable in this chunk
        // per-segment seed: the initial server's rule (board quality captures used it)
        sg.seed = job->seed * 1000003ULL + uint64_t(sg.index);
        segs.push_back(std::move(sg));
      }
      if (segs.empty()) {
        finish(job, MM_ERR_INVALID_INPUT, "the input has no speakable text");
        continue;
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (job->cancelled || job->finished) {
          // cancel() saw queued == 0: finish here
        } else {
          job->nseg = int(segs.size());
          job->queued = job->nseg;
          for (auto& sg : segs) segq_.push_back(std::move(sg));
          segs.clear();
        }
      }
      if (!segs.empty()) {
        finish(job, MM_ERR_CANCELLED, "cancelled");
      } else {
        eng_cv_.notify_one();     // the primary, which takes any queued work
        helper_cv_.notify_one();  // one extra engine, which takes it only if engine_loop's rule allows
      }
    }
  }

  Status warm(kk_engine* eng, int n) {
    // Warm-up runs on the engine thread before the instance is visible: allocator, kernel loads, page-ins.
    if (n <= 0) return Status::Ok();
    std::vector<std::string> chunks;
    Status s = g2p_->phonemize("Hello there. This is a short warm up sentence for the engine.", "a", &chunks);
    if (!s.ok()) return s;
    if (chunks.empty()) return Status::Error(MM_ERR_INTERNAL, "kokoro warm-up: no phonemes");
    std::vector<int> ids;
    int row = 0;
    phonemes_to_ids(pack_, chunks[0], &ids, &row);
    for (int r = 0; r < n; ++r) {
      const int b = r == 0 ? 1 : 8;
      std::vector<int> ntok(size_t(b), int(ids.size())), toks;
      std::vector<float> ref, spd(size_t(b), 1.f);
      std::vector<unsigned long long> seeds(static_cast<size_t>(b));
      for (int i = 0; i < b; ++i) {
        toks.insert(toks.end(), ids.begin(), ids.end());
        const float* rv = pack_.voices[size_t(pack_.default_voice - 1)].data() + size_t(row) * kStyleDim;
        ref.insert(ref.end(), rv, rv + kStyleDim);
        seeds[size_t(i)] = uint64_t(i);
      }
      std::vector<float*> outp(static_cast<size_t>(b));
      std::vector<int> olen(static_cast<size_t>(b)), ofr(static_cast<size_t>(b));
      if (kk_synth(eng, b, ntok.data(), toks.data(), ref.data(), spd.data(), seeds.data(), nullptr, nullptr, outp.data(),
                   olen.data(), ofr.data()) != 0)
        return Status::Error(MM_ERR_INTERNAL, std::string("kokoro warm-up failed: ") + kk_last_error());
      for (float* q : outp) kk_free(q);
    }
    return Status::Ok();
  }

  void engine_loop(kk_engine* eng) {
    const bool primary = eng == eng_;
    std::vector<Seg> batch;
    for (;;) {
      batch.clear();
      std::vector<std::shared_ptr<Job>> expired;
      {
        std::unique_lock<std::mutex> lk(mu_);
        // One request at a time stays on the prewarmed primary engine, so only its arena grows. The extra engines
        // join while an engine is busy and a second request is unfinished, or is still computing a cancelled one.
        // They wait apart from the primary, so a wake-up one of them declines is never the only one.
        (primary ? eng_cv_ : helper_cv_).wait(lk, [&] {
          return stopping_ || (!segq_.empty() && (primary || orphaned_ != 0 || (active_engines_ != 0 && jobs_.size() > 1)));
        });
        if (stopping_) return;
        const int64_t now = now_ns();
        int tokens = 0;
        while (!segq_.empty() && int(batch.size()) < max_batch_) {
          // token budget: long segments batch fewer at a time (bounds the activation arena)
          const int t = int(segq_.front().ids.size());
          if (!batch.empty() && tokens + t > max_batch_tokens_) break;
          tokens += t;
          Seg s = std::move(segq_.front());
          segq_.pop_front();
          Job& j = *s.job;
          j.queued--;
          if (j.deadline_ns && now > j.deadline_ns) {
            j.cancelled = true;
            if (std::find(expired.begin(), expired.end(), s.job) == expired.end()) expired.push_back(s.job);
            continue;
          }
          j.running++;
          batch.push_back(std::move(s));
        }
        // drop the rest of an expired job's queued segments
        for (auto& e : expired) {
          segq_.erase(std::remove_if(segq_.begin(), segq_.end(), [&](const Seg& s) { return s.job == e; }), segq_.end());
          e->queued = 0;
        }
        if (!batch.empty()) {
          ++active_engines_;
          if (primary && !segq_.empty()) helper_cv_.notify_all();  // more than one batch was waiting
        }
      }
      for (auto& e : expired)
        if (e->running == 0) finish(e, MM_ERR_DEADLINE_EXCEEDED, "deadline exceeded");
      if (batch.empty()) continue;
      run_batch(eng, batch);
      std::lock_guard<std::mutex> lk(mu_);
      --active_engines_;
    }
  }

  struct BatchCtx {
    KokoroCuda* self;
    std::vector<Seg>* batch;
    std::vector<char> done;
  };
  static int skip_cb(void* user, int i) {
    auto* c = static_cast<BatchCtx*>(user);
    return (*c->batch)[size_t(i)].job->cancelled.load() ? 1 : 0;
  }
  static void ready_cb(void* user, int i, const float* audio, int n, int) {
    auto* c = static_cast<BatchCtx*>(user);
    c->done[size_t(i)] = c->self->deliver((*c->batch)[size_t(i)], audio, size_t(n)) ? 1 : 0;
  }

  void run_batch(kk_engine* eng, std::vector<Seg>& batch) {
    const int n = int(batch.size());
    std::vector<int> ntok(static_cast<size_t>(n)), toks;
    std::vector<float> ref, spd(static_cast<size_t>(n));
    std::vector<unsigned long long> seeds(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      Seg& s = batch[size_t(i)];
      ntok[size_t(i)] = int(s.ids.size());
      toks.insert(toks.end(), s.ids.begin(), s.ids.end());
      const float* rv = pack_.voices[size_t(s.job->voice - 1)].data() + size_t(s.style_row) * kStyleDim;
      ref.insert(ref.end(), rv, rv + kStyleDim);
      spd[size_t(i)] = s.job->speed;
      seeds[size_t(i)] = s.seed;
    }
    BatchCtx ctx{this, &batch, std::vector<char>(size_t(n), 0)};
    const int64_t t0 = now_ns();
    int rc = kk_synth2(eng, n, ntok.data(), toks.data(), ref.data(), spd.data(), seeds.data(), &skip_cb, &ready_cb,
                       &ctx, nullptr);
    std::string err = rc != 0 ? std::string(kk_last_error()) : std::string();
    const int64_t t1 = now_ns();
    {
      std::lock_guard<std::mutex> lk(mu_);
      batches_++;
      segments_ += uint64_t(n);
      busy_ns_ += double(t1 - t0);
      max_batch_seen_ = std::max(max_batch_seen_, n);
      last_profile_ = kk_last_profile(eng);
      arena_peak_ = std::max(arena_peak_, kk_arena_peak(eng));
    }
    for (int i = 0; i < n; ++i) {
      Seg& s = batch[size_t(i)];
      std::shared_ptr<Job> job = s.job;
      bool cancelled = false, idle = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--job->running == 0 && job->orphaned) --orphaned_;
        cancelled = job->cancelled.load();
        idle = job->running == 0 && job->queued == 0;
      }
      if (ctx.done[size_t(i)]) continue;  // delivered (and finished by deliver() when it was the last segment)
      if (rc != 0) finish(job, MM_ERR_SPEECH_GENERATION_FAILED, ("kokoro engine: " + err).c_str());
      else if (cancelled && idle) finish(job, MM_ERR_CANCELLED, "cancelled");
    }
  }

  // Called on an engine thread when one segment's audio is complete: converts it, then publishes every held segment
  // of the job that is next in order; the job finishes with its last segment.
  bool deliver(Seg& s, const float* x, size_t n) {
    Job& job = *s.job;
    if (job.cancelled.load()) return false;
    std::vector<uint8_t> bytes;
    if (job.format == MM_FORMAT_F32) {
      bytes.resize(n * 4);
      std::memcpy(bytes.data(), x, n * 4);
    } else {
      to_pcm16(x, n, &bytes);
    }
    bool finished = false;
    {
      std::lock_guard<std::mutex> pl(job.pub_mu);
      if (job.cancelled.load()) return false;
      job.held[s.index] = {std::move(bytes), int64_t(n)};
      for (auto it = job.held.find(job.next_pub); it != job.held.end(); it = job.held.find(job.next_pub)) {
        const bool last = job.next_pub == job.nseg - 1;
        publish_audio(job, job.next_pub, std::move(it->second.first), it->second.second, last);
        job.held.erase(it);
        job.next_pub++;
        if (last) finished = true;
      }
    }
    if (finished) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        job.published = job.nseg;
      }
      finish(s.job, MM_OK, nullptr);
    }
    return true;
  }

  // Publishes one segment's converted bytes (called with job.pub_mu held, in segment order).
  void publish_audio(Job& job, int seg_index, std::vector<uint8_t>&& bytes, int64_t n, bool last) {
    const bool buffered = job.output != MM_OUTPUT_STREAM;
    if (buffered) {
      job.complete.insert(job.complete.end(), bytes.begin(), bytes.end());
      if (!last) return;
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
    job.sample_cursor += int64_t(n);
    sink_->publish(job.id, std::move(ev));
  }

  vc::EventSink* sink_;
  Pack pack_;
  std::unique_ptr<G2PPool> g2p_;
  int max_batch_;
  int max_batch_tokens_ = 2048;
  size_t max_chars_;
  std::string langs_;  // g2p_langs codes the helpers load
  kk_engine* eng_ = nullptr;

  mutable std::mutex mu_;
  std::condition_variable g2p_cv_, eng_cv_, helper_cv_;  // eng_cv_: the primary engine; helper_cv_: the extra ones
  int active_engines_ = 0;  // engines running a batch; guarded by mu_
  int orphaned_ = 0;        // cancelled requests an engine is still computing; guarded by mu_
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::deque<std::shared_ptr<Job>> g2pq_;
  std::deque<Seg> segq_;
  std::atomic<bool> stopping_{false};
  uint64_t batches_ = 0, segments_ = 0;
  double busy_ns_ = 0;
  int max_batch_seen_ = 0;
  std::string last_profile_;
  std::vector<std::thread> g2p_threads_;
  std::thread engine_thread_;
  std::vector<std::thread> clone_threads_;
  std::vector<kk_engine*> clones_;
  size_t arena_peak_ = 0;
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

Status make_cuda_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CUDA) return Status::Error(MM_ERR_NO_BACKEND, "kokoro vck-cuda needs a CUDA device", "device");
  if (!ctx.desc->pack || !*ctx.desc->pack)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "kokoro needs desc.pack = the pack directory", "pack");
  vc::json::Value opt;
  std::string perr;
  if (!vc::json::parse(ctx.options_json, &opt, &perr)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
  const std::string dir = ctx.desc->pack;
  const bool gguf = dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;  // the GGUF pack (gguf_pack.h)
  const bool verify = opt.bool_or("verify_sha256", true);
  vc::ReadAhead ahead;  // the check reads the whole file into memory; without it, this does while the engine starts
  if (gguf && !verify) ahead.start({{std::filesystem::u8path(dir)}});
  Pack pack;
  Status s = load_pack(dir, verify, opt.string_or("default_voice", "af_heart"), &pack);
  if (!s.ok()) return s;
  if (ctx.desc->revision && *ctx.desc->revision && pack.revision != ctx.desc->revision)
    return Status::Error(MM_ERR_INTEGRITY, "kokoro pack revision " + pack.revision + " != requested " + ctx.desc->revision, "revision");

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
  g.instances = int(opt.number_or("g2p_instances", 4));
  const std::string langs = opt.string_or("g2p_langs", gguf ? kAllLangs : "a,b");
  g.env.push_back("MM_KOKORO_G2P_LANGS=" + langs);
  std::unique_ptr<G2PPool> pool;
  // The helpers start before the device engine (they import for seconds; spawn never forks the GPU runtime).
  s = G2PPool::start(g, &pool);
  if (!s.ok()) return s;
  auto inst = std::make_unique<KokoroCuda>(ctx.sink, std::move(pack), std::move(pool), langs, int(opt.number_or("max_batch", 16)),
                                          size_t(opt.number_or("max_input_chars", 100000)));
  inst->set_max_batch_tokens(int(opt.number_or("max_batch_tokens", 2048)));
  s = inst->start(ctx.device, gguf ? dir : dir + "/kokoro", int(opt.number_or("arena_mb", 64)), int(opt.number_or("microbatch", 8)),
                  int(opt.number_or("warmup", 3)), std::max(1, int(opt.number_or("engines", 3))));
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace mm_kokoro
