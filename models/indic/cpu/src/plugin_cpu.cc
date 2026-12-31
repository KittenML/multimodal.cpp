// models/indic/cpu: the "ort-cpu" backend of the indic-conformer plugin.
//
// IndicConformer 600M multilingual on x86-64 CPUs: the Multimodal.cpp CPU engine (indic_engine.cpp: native filterbank,
// ONNX Runtime CPU EP / MLAS FP32 with exact graph rewrites, cached greedy RNNT, 257-column CTC heads with an exact
// margin guard) behind vc::ModelInstance. No Python anywhere in the serving path.
//
// Scheduling. One ORT intra-op pool of `threads` workers (degree of parallelism; ORT starts threads - 1 and the
// calling thread is the last one) is shared by `workers` request threads. One request alone gets the whole pool for
// every GEMM; under load several requests' parallel sections interleave on the same pool, so all cores stay busy
// with one weight copy. Requests run FIFO; the queue is bounded (`max_queue`, MM_ERR_OVERLOADED beyond it).
//
// Request contract (INDIC-25): `language` required (BCP 47 primary subtag or IndicConformer code; the pack's
// languages load on first use); control_json {"decoder": "ctc" | "rnnt"} (default: the pack/options default),
// unknown keys fail closed; PCM input (F32 or S16) at 16 kHz (the server decodes containers and resamples);
// 257 samples to `max_audio_s`. Output: one final TRANSCRIPT (t0 = 0, t1 = duration) then DONE.
//
// Options (lanes.json entry options, then mm_model_desc.options_json on top), all optional:
//   encoder      encoder graph, relative to the pack (default: vc_pack/pack.json "encoder", else
//                vc_pack/encoder_vc.onnx if present, else assets/encoder.onnx)
//   languages    languages to load at start (list or comma string; default pack.json "languages" or ["hi"])
//   decoders     "ctc" | "rnnt" | "both" (default "both");  default_decoder "ctc" | "rnnt" (default "ctc")
//   threads      ORT pool degree of parallelism (default: physical cores in the process's CPU set)
//   workers      request threads (default: threads)
//   spin         ORT pool spinning (default true);  affinity  ORT pool thread affinity string (default none)
//   ctc_fast     language-column CTC head + margin guard (default true);  guard_margin (default 1e-3)
//   max_queue    queued requests before MM_ERR_OVERLOADED (default 256);  max_audio_s (default 400)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../../../core/src/registry/json_lite.h"
#include "backend.h"
#include "indic_engine.h"
#include "vc/registry.h"
#include "vc/platform/usable_cpus.h"

namespace vc::indic {
namespace {

using vc::EventRecord;
using vc::Status;
namespace json = vc::json;
using cpu::Engine;
using cpu::EngineError;
using cpu::ErrKind;

constexpr int32_t kRate = 16000;

int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The process's CPU set grouped by physical core (Linux sysfs thread_siblings_list), cores ordered by their first
// logical CPU: e.g. a Ryzen 5 3600 restricted to 0-4,6-10 -> {0,6} {1,7} {2,8} {3,9} {4,10}.
std::vector<std::vector<int>> cores_in_affinity() {
  cpu_set_t set;
  CPU_ZERO(&set);
  std::vector<std::vector<int>> cores;
  if (sched_getaffinity(0, sizeof(set), &set) != 0) return cores;
  std::map<std::string, std::vector<int>> by_key;
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (!CPU_ISSET(c, &set)) continue;
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
    std::string s;
    if (!(f && std::getline(f, s))) s = "cpu" + std::to_string(c);
    by_key[s].push_back(c);
  }
  for (auto& kv : by_key) cores.push_back(kv.second);
  std::sort(cores.begin(), cores.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
  return cores;
}

// Placement (pin = "auto"): ONE request alone must get one thread per physical core, or two GEMM threads can land on
// SMT siblings of one core and a request takes ~2x (seen: encoder 1,135 vs 581-602 ms in fresh processes on
// 0-4,6-10). So the ORT pool's threads - 1 workers are pinned to cores 1..n-1 (first logical CPU each), request
// worker 0 to core 0, and the other request workers to the remaining logical CPUs (the SMT siblings), which only
// work when several requests are in flight. Jobs go to the lowest-numbered idle worker, so a lone request always
// runs on worker 0.
struct Placement {
  std::string pool_affinity;  // ORT syntax, 1-based logical CPU ids, one per pool thread
  std::vector<int> worker_cpu;  // -1 = not pinned
};

Placement auto_placement(const std::vector<std::vector<int>>& cores, int threads, int workers) {
  Placement p;
  p.worker_cpu.assign(workers, -1);
  if ((int)cores.size() < threads || threads < 1) return p;  // fewer cores than threads: leave it to the OS
  for (int i = 1; i < threads; ++i) p.pool_affinity += (i > 1 ? ";" : "") + std::to_string(cores[i][0] + 1);
  std::vector<int> rest;  // logical CPUs not taken by the pool threads or worker 0
  for (size_t k = 0; k < cores.size(); ++k)
    for (size_t j = 0; j < cores[k].size(); ++j)
      if (!(j == 0 && (int)k < threads)) rest.push_back(cores[k][j]);
  p.worker_cpu[0] = cores[0][0];
  for (int w = 1; w < workers && !rest.empty(); ++w) p.worker_cpu[w] = rest[(w - 1) % rest.size()];
  return p;
}

std::vector<int> parse_cpu_list(const std::string& s) {  // "0,6-10"
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const size_t dash = item.find('-');
    if (dash == std::string::npos) out.push_back(std::stoi(item));
    else for (int c = std::stoi(item.substr(0, dash)); c <= std::stoi(item.substr(dash + 1)); ++c) out.push_back(c);
  }
  return out;
}

EventRecord done_event(const Status& s) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = s.code;
  if (!s.ok()) {
    vc::fill_error(s, &ev.error);
    ev.has_error = true;
  }
  return ev;
}

// BCP 47 primary subtag, lower case ("hi-IN" -> "hi").
std::string language_key(const char* tag) {
  std::string s = tag ? tag : "";
  const size_t cut = s.find_first_of("-_");
  if (cut != std::string::npos) s.resize(cut);
  for (auto& ch : s) ch = (char)std::tolower((unsigned char)ch);
  return s;
}

std::vector<std::string> string_list(const json::Value* v) {
  std::vector<std::string> out;
  if (!v) return out;
  if (v->is_array()) {
    for (auto& x : v->arr)
      if (x.is_string() && !x.str.empty()) out.push_back(x.str);
  } else if (v->is_string()) {
    std::stringstream ss(v->str);
    std::string item;
    while (std::getline(ss, item, ','))
      if (!item.empty()) out.push_back(item);
  }
  return out;
}

struct Job {
  uint64_t id = 0;
  std::vector<float> pcm;
  const cpu::Lang* lang = nullptr;
  std::string lang_code;
  int head = cpu::kCtc;
  int64_t deadline_ns = 0;
  int64_t submit_ns = 0;
  bool stream = false;
  bool closed = false;  // streams: finalized (or cancelled)
  int32_t input = MM_AUDIO_IN_PCM_F32;
  std::atomic<bool> cancelled{false};
  Ort::RunOptions run;  // SetTerminate() stops a running request between/inside ORT kernels
};

class CpuInstance final : public vc::ModelInstance {
 public:
  CpuInstance(vc::EventSink* sink, std::unique_ptr<Engine> engine, std::vector<int> worker_cpu, bool default_rnnt,
              size_t max_queue, double max_audio_s, std::string config_json)
      : sink_(sink), engine_(std::move(engine)), default_rnnt_(default_rnnt), max_queue_(max_queue),
        max_samples_((size_t)(max_audio_s * kRate)), config_json_(std::move(config_json)),
        idle_(worker_cpu.size(), false), wake_(worker_cpu.size()) {
    for (size_t i = 0; i < worker_cpu.size(); ++i) threads_.emplace_back([this, i, cpu = worker_cpu[i]] { loop(i, cpu); });
  }
  ~CpuInstance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    // Every request is computed alone (batch 1) and MLAS never splits a GEMM's reduction across threads, so the
    // output does not depend on concurrency or on the pool size (checked: tools/check_exact.py, 1 vs 5 threads).
    out->caps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_BATCH_INVARIANT;
    out->sample_rate = kRate;
    out->max_audio_s = int32_t(max_samples_ / kRate);
    out->precision_tier = MM_TIER_X;
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"queued\":%zu,\"running\":%d,\"done\":%llu,\"failed\":%llu,\"cancelled\":%llu,"
                  "\"rejected\":%llu,\"guard_fallbacks\":%llu,\"config\":",
                  queue_.size(), running_, (unsigned long long)n_done_, (unsigned long long)n_failed_,
                  (unsigned long long)n_cancelled_, (unsigned long long)n_rejected_,
                  (unsigned long long)n_fallbacks_);
    return std::string(buf) + config_json_ + "}";
  }

  Status asr_submit(const vc::RequestHandle& h, const mm_asr_params& p) override {
    std::shared_ptr<Job> job;
    if (Status s = make_job(h, p, false, &job); !s.ok()) return s;
    if (Status s = append(job.get(), p.audio, p.audio_len); !s.ok()) return s;
    if (job->pcm.size() < (size_t)Engine::kMinSamples)
      return Status::Error(MM_ERR_INVALID_AUDIO_DURATION, "audio is shorter than 257 samples", "file");
    job->closed = true;
    return enqueue(job);
  }

  Status asr_stream_open(const vc::RequestHandle& h, const mm_asr_params& p) override {
    std::shared_ptr<Job> job;
    if (Status s = make_job(h, p, true, &job); !s.ok()) return s;
    std::lock_guard<std::mutex> lk(mu_);
    streams_[job->id] = job;
    return Status::Ok();
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(id);
    if (it == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    if (!audio && len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL");
    return append(it->second.get(), audio, len);
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::shared_ptr<Job> job;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = streams_.find(id);
      if (it == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
      job = it->second;
      job->closed = true;
      streams_.erase(it);
    }
    if (job->pcm.size() < (size_t)Engine::kMinSamples) {
      finish(job, Status::Error(MM_ERR_INVALID_AUDIO_DURATION, "audio is shorter than 257 samples", "file"));
      return Status::Ok();
    }
    Status s = enqueue(job);
    if (!s.ok()) finish(job, s);  // the stream id exists: report through its terminal event
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<Job> job;
    bool open_stream = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = streams_.find(id); it != streams_.end()) {
        job = it->second;
        streams_.erase(it);
        open_stream = true;
      } else if (auto jt = live_.find(id); jt != live_.end()) {
        job = jt->second;
      } else {
        return Status::Ok();  // already finished: idempotent
      }
      job->cancelled = true;
      job->run.SetTerminate();  // a running request stops at the next ORT kernel boundary
    }
    if (open_stream) finish(job, Status::Error(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();  // queued / running jobs publish DONE(CANCELLED) from their worker
  }

  void shutdown() override {
    std::vector<uint64_t> ids;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_) return;
      stopping_ = true;
      for (auto& kv : live_) ids.push_back(kv.first);
      for (auto& kv : streams_) ids.push_back(kv.first);
    }
    for (uint64_t id : ids) cancel(id, MM_CANCEL_SHUTDOWN);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t i = 0; i < idle_.size(); ++i) idle_[i] = false;
    }
    for (auto& w : wake_) w.notify_all();
    for (auto& t : threads_)
      if (t.joinable()) t.join();
    threads_.clear();
  }

 private:
  Status make_job(const vc::RequestHandle& h, const mm_asr_params& p, bool stream, std::shared_ptr<Job>* out) {
    if (p.task != MM_ASR_TRANSCRIBE)
      return Status::Error(MM_ERR_UNSUPPORTED, "indic-conformer transcribes only (no translation)", "task");
    if (p.timestamps == MM_TIMESTAMPS_WORD)
      return Status::Error(MM_ERR_UNSUPPORTED, "word timestamps are not implemented for indic-conformer",
                           "timestamp_granularities");
    if (p.beam_size > 1) return Status::Error(MM_ERR_UNSUPPORTED, "indic-conformer decodes greedily", "beam_size");
    if (p.prompt && *p.prompt) return Status::Error(MM_ERR_UNSUPPORTED, "indic-conformer takes no prompt", "prompt");
    if (p.input != MM_AUDIO_IN_PCM_F32 && p.input != MM_AUDIO_IN_PCM_S16)
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT,
                           "indic-conformer takes PCM (f32 or s16) at 16 kHz; the server decodes containers", "file");
    if (p.sample_rate != kRate)
      return Status::Error(MM_ERR_INVALID_AUDIO, "indic-conformer takes 16 kHz PCM (resample first)", "sample_rate");
    if (!p.language || !*p.language)
      return Status::Error(MM_ERR_INVALID_LANGUAGE,
                           "language is required (IndicConformer has one head per language; no detection)", "language");
    auto job = std::make_shared<Job>();
    job->lang_code = language_key(p.language);
    if (!engine_->pack_has_language(job->lang_code))
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + std::string(p.language) + "' is not served by this pack",
                           "language");
    job->head = default_rnnt_ ? cpu::kRnnt : engine_->default_head();
    if (p.control_json && *p.control_json) {
      json::Value c;
      std::string err;
      if (!json::parse(p.control_json, &c, &err) || !c.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control must be a JSON object: " + err, "control");
      for (auto& m : c.obj) {
        if (m.first == "decoder") {
          if (!m.second.is_string() || (m.second.str != "ctc" && m.second.str != "rnnt"))
            return Status::Error(MM_ERR_INVALID_REQUEST, "control.decoder must be \"ctc\" or \"rnnt\"", "control");
          job->head = m.second.str == "ctc" ? cpu::kCtc : cpu::kRnnt;
        } else {
          return Status::Error(MM_ERR_INVALID_REQUEST, "unknown control key '" + m.first + "' (known: decoder)",
                               "control");
        }
      }
    }
    if (!engine_->has_head(job->head))
      return Status::Error(MM_ERR_UNSUPPORTED,
                           std::string("this model was loaded without the ") + (job->head ? "RNNT" : "CTC") + " head",
                           "control");
    job->id = h.id;
    job->input = p.input;
    job->stream = stream;
    job->deadline_ns = p.deadline_ns;
    job->submit_ns = mono_ns();
    *out = std::move(job);
    return Status::Ok();
  }

  Status append(Job* job, const void* audio, size_t len) {
    const size_t bps = job->input == MM_AUDIO_IN_PCM_F32 ? 4 : 2;
    if (len % bps) return Status::Error(MM_ERR_INVALID_AUDIO, "audio length is not a whole number of samples", "file");
    const size_t n = len / bps;
    if (job->pcm.size() + n > max_samples_)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than this model's limit", "file");
    const size_t at = job->pcm.size();
    job->pcm.resize(at + n);
    if (bps == 4) {
      std::memcpy(job->pcm.data() + at, audio, len);
    } else {
      const auto* s = static_cast<const int16_t*>(audio);
      for (size_t i = 0; i < n; ++i) job->pcm[at + i] = (float)s[i] / 32768.f;  // int16 / 32768, exact
    }
    return Status::Ok();
  }

  Status enqueue(const std::shared_ptr<Job>& job) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "model is shutting down");
      if (queue_.size() >= max_queue_) {
        ++n_rejected_;
        return Status::Error(MM_ERR_OVERLOADED, "indic-conformer queue is full");
      }
      queue_.push_back(job);
      live_[job->id] = job;
      for (size_t i = 0; i < idle_.size(); ++i) {  // the lowest-numbered idle worker takes it (worker 0 = core 0)
        if (idle_[i]) {
          idle_[i] = false;
          wake_[i].notify_one();
          break;
        }
      }
    }
    return Status::Ok();
  }

  void finish(const std::shared_ptr<Job>& job, const Status& s) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_.erase(job->id);
      if (s.ok()) ++n_done_;
      else if (s.code == MM_ERR_CANCELLED) ++n_cancelled_;
      else ++n_failed_;
    }
    sink_->publish(job->id, done_event(s));
  }

  void loop(size_t self, int cpu) {
    if (cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpu, &set);
#if defined(__ANDROID__)
      sched_setaffinity(0, sizeof(set), &set);  // bionic: no pthread_setaffinity_np; 0 = this thread
#else
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
    }
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        while (queue_.empty()) {
          if (stopping_) return;  // stopping and drained
          idle_[self] = true;
          wake_[self].wait(lk, [&] { return !idle_[self] || stopping_; });
          idle_[self] = false;
        }
        job = std::move(queue_.front());
        queue_.pop_front();
        ++running_;
      }
      run(job);
      std::lock_guard<std::mutex> lk(mu_);
      --running_;
    }
  }

  void run(const std::shared_ptr<Job>& job) {
    const int64_t start_ns = mono_ns();
    if (job->cancelled) return finish(job, Status::Error(MM_ERR_CANCELLED, "cancelled"));
    if (job->deadline_ns > 0 && start_ns > job->deadline_ns)
      return finish(job, Status::Error(MM_ERR_DEADLINE_EXCEEDED, "deadline passed while queued"));
    double st[MM_INDIC_NSTATS] = {0};
    std::string text;
    try {
      const cpu::Lang& lang = engine_->language(job->lang_code);
      // A request alone borrows the idle ORT pool cores for its frontend; under load it keeps to its own thread.
      int helpers = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_ == 1 && queue_.empty()) helpers = engine_->frontend_cpu_count();
      }
      text = engine_->transcribe(job->pcm.data(), job->pcm.size(), lang, job->head, &job->run, st, helpers);
    } catch (const EngineError& e) {
      const int32_t code = e.kind == ErrKind::Language   ? MM_ERR_INVALID_LANGUAGE
                           : e.kind == ErrKind::TooShort ? MM_ERR_INVALID_AUDIO_DURATION
                           : e.kind == ErrKind::Head     ? MM_ERR_UNSUPPORTED
                                                         : MM_ERR_TRANSCRIPTION_FAILED;
      return finish(job, job->cancelled ? Status::Error(MM_ERR_CANCELLED, "cancelled") : Status::Error(code, e.what()));
    } catch (const std::exception& e) {
      return finish(job, job->cancelled ? Status::Error(MM_ERR_CANCELLED, "cancelled")
                                        : Status::Error(MM_ERR_TRANSCRIPTION_FAILED, e.what()));
    }
    if (job->cancelled) return finish(job, Status::Error(MM_ERR_CANCELLED, "cancelled"));
    if (st[11] > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      n_fallbacks_ += (uint64_t)st[11];
    }
    EventRecord t;
    t.kind = MM_EVENT_TRANSCRIPT;
    t.is_final = 1;
    t.segment_index = 0;
    t.text = std::move(text);
    t.t0_ms = 0;
    t.t1_ms = (int64_t)(job->pcm.size() * 1000 / kRate);
    char f[640];
    std::snprintf(f, sizeof f,
                  "{\"language\":\"%s\",\"decoder\":\"%s\",\"encoder_frames\":%.0f,\"effective_batch_requests\":1,"
                  "\"guard_fallbacks\":%.0f,\"stage_ms\":{\"queue\":%.3f,\"frontend\":%.3f,\"encoder\":%.3f,"
                  "\"decode\":%.3f,\"total\":%.3f}}",
                  job->lang_code.c_str(), job->head == cpu::kCtc ? "ctc" : "rnnt", st[4], st[11],
                  (start_ns - job->submit_ns) / 1e6, st[0], st[1], st[2], st[3]);
    t.fields_json = f;
    sink_->publish(job->id, std::move(t));
    finish(job, Status::Ok());
  }

 private:
  vc::EventSink* sink_;
  std::unique_ptr<Engine> engine_;
  bool default_rnnt_;
  size_t max_queue_;
  size_t max_samples_;
  std::string config_json_;
  mutable std::mutex mu_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<uint64_t, std::shared_ptr<Job>> live_;     // queued or running
  std::map<uint64_t, std::shared_ptr<Job>> streams_;  // open input streams
  int running_ = 0;
  bool stopping_ = false;
  uint64_t n_done_ = 0, n_failed_ = 0, n_cancelled_ = 0, n_rejected_ = 0, n_fallbacks_ = 0;
  std::vector<bool> idle_;                       // worker i is parked on wake_[i]
  std::vector<std::condition_variable> wake_;
  std::vector<std::thread> threads_;  // last: joined first on destruction (shutdown())
};

const json::Value* opt(const json::Value& a, const json::Value& b, const char* key) {
  if (const json::Value* v = b.is_object() ? b.get(key) : nullptr) return v;
  return a.is_object() ? a.get(key) : nullptr;
}

}  // namespace

Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "indic-conformer needs desc.pack = the pack directory", "pack");
  const std::string pack = ctx.desc->pack;
  json::Value lane_opts, desc_opts, manifest;
  std::string err;
  if (ctx.lane_entry && !json::parse(ctx.lane_entry->options_json, &lane_opts, &err))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "lanes.json options: " + err, "options_json");
  if (!json::parse(ctx.options_json, &desc_opts, &err) || !desc_opts.is_object())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + err, "options_json");
  static const std::set<std::string> kKnown = {"encoder", "languages", "decoders", "default_decoder", "threads",
                                               "workers", "spin", "affinity", "ctc_fast", "guard_margin",
                                               "max_queue", "max_audio_s", "pin", "worker_cpus", "frontend_split"};
  for (auto& m : desc_opts.obj)
    if (!kKnown.count(m.first))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown indic-conformer option '" + m.first + "'", "options_json");
  {
    std::ifstream f(pack + "/vc_pack/pack.json");
    std::stringstream ss;
    if (f) {
      ss << f.rdbuf();
      if (!json::parse(ss.str(), &manifest, &err))
        return Status::Error(MM_ERR_INTEGRITY, "vc_pack/pack.json: " + err, "pack");
    }
  }
  auto num = [&](const char* k, double d) {
    const json::Value* v = opt(lane_opts, desc_opts, k);
    return v && v->is_number() ? v->num : d;
  };
  auto boolean = [&](const char* k, bool d) {
    const json::Value* v = opt(lane_opts, desc_opts, k);
    return v && v->is_bool() ? v->b : d;
  };
  auto str = [&](const char* k, const std::string& d) {
    const json::Value* v = opt(lane_opts, desc_opts, k);
    return v && v->is_string() ? v->str : d;
  };
  std::string encoder = str("encoder", manifest.string_or("encoder", ""));
  if (encoder.empty()) {
    encoder = std::ifstream(pack + "/vc_pack/encoder_vc.onnx").good() ? "vc_pack/encoder_vc.onnx" : "";
  } else if (encoder.find('/') == std::string::npos) {
    encoder = "vc_pack/" + encoder;  // pack.json names files inside vc_pack/
  }
  const std::string encoder_path = encoder.empty() ? std::string() : (encoder[0] == '/' ? encoder : pack + "/" + encoder);
  std::vector<std::string> langs = string_list(opt(lane_opts, desc_opts, "languages"));
  if (langs.empty()) langs = string_list(manifest.get("languages"));
  if (langs.empty()) langs = {"hi"};
  std::string lang_list;
  for (auto& l : langs) lang_list += (lang_list.empty() ? "" : ",") + l;
  const std::string decoders = str("decoders", "both");
  if (decoders != "ctc" && decoders != "rnnt" && decoders != "both")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "decoders must be ctc, rnnt or both", "options_json");
  const std::string default_decoder = str("default_decoder", decoders == "rnnt" ? "rnnt" : "ctc");
  const auto cores = cores_in_affinity();
  const int own = cores.empty() ? 1 : (int)cores.size(), allowed = vc::platform::within_cpu_limit(own);
  const int threads = std::max(1, (int)num("threads", (double)allowed));
  const int workers = std::max(1, (int)num("workers", threads));
  // Pins would hold a team under a CPU quota on the first cores, where others on this computer may be held too.
  const std::string pin = str("pin", allowed < own ? "off" : "auto");
  if (pin != "auto" && pin != "off") return Status::Error(MM_ERR_INVALID_ARGUMENT, "pin must be auto or off", "options_json");
  Placement place = pin == "auto" ? auto_placement(cores, threads, workers) : Placement{"", std::vector<int>(workers, -1)};
  if (const json::Value* v = opt(lane_opts, desc_opts, "affinity"); v && v->is_string()) place.pool_affinity = v->str;
  if (const json::Value* v = opt(lane_opts, desc_opts, "worker_cpus"); v && v->is_string()) {
    const auto list = parse_cpu_list(v->str);
    for (int w = 0; w < workers; ++w) place.worker_cpu[w] = list.empty() ? -1 : list[w % list.size()];
  }
  const std::string affinity = place.pool_affinity;
  std::string worker_cpus;
  for (int w = 0; w < workers; ++w) worker_cpus += (w ? "," : "") + std::to_string(place.worker_cpu[w]);

  mm_indic_config c{};
  c.assets_dir = pack.c_str();
  c.encoder_path = encoder_path.empty() ? nullptr : encoder_path.c_str();
  c.language = lang_list.c_str();
  c.decoding = decoders == "ctc" ? 0 : decoders == "rnnt" ? 1 : 2;
  c.encoder_threads = threads;
  c.small_threads = 1;
  c.allow_spinning = boolean("spin", true) ? 1 : 0;
  c.rnnt_cache = 1;
  c.frontend = 0;
  c.decoder_threads = 0;
  c.ctc_fast = boolean("ctc_fast", true) ? 1 : 0;
  c.joint_block = 1;
  c.guard_margin = (float)num("guard_margin", 1e-3);
  c.global_pool = threads;
  c.global_pool_affinity = affinity.empty() ? nullptr : affinity.c_str();
  c.global_spin = c.allow_spinning;
  std::unique_ptr<Engine> engine;
  try {
    engine = std::make_unique<Engine>(c);
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTEGRITY, std::string("indic-conformer pack load failed: ") + e.what(), "pack");
  }
  if (pin == "auto" && boolean("frontend_split", true) && (int)cores.size() >= threads) {
    std::vector<int> fe;
    for (int i = 1; i < threads; ++i) fe.push_back(cores[i][0]);  // the pool's cores
    engine->set_frontend_cpus(fe);
  }
  char cfg[2048];
  std::snprintf(cfg, sizeof cfg,
                "{\"backend\":\"ort-cpu\",\"encoder\":%s,\"languages\":%s,\"decoders\":\"%s\","
                "\"default_decoder\":\"%s\",\"threads\":%d,\"workers\":%d,\"spin\":%s,\"ctc_fast\":%s,"
                "\"ort\":\"%s\",\"pin\":\"%s\",\"pool_affinity\":\"%s\",\"worker_cpus\":[%s]}",
                json::quote(encoder.empty() ? "assets/encoder.onnx" : encoder).c_str(), json::quote(lang_list).c_str(),
                decoders.c_str(), default_decoder.c_str(), threads, workers, c.allow_spinning ? "true" : "false",
                c.ctc_fast ? "true" : "false", Ort::GetVersionString().c_str(), pin.c_str(), affinity.c_str(),
                worker_cpus.c_str());
  if (default_decoder != "ctc" && default_decoder != "rnnt")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_decoder must be ctc or rnnt", "options_json");
  if (!engine->has_head(default_decoder == "rnnt" ? cpu::kRnnt : cpu::kCtc))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_decoder is not among the loaded decoders", "options_json");
  *out = std::make_unique<CpuInstance>(ctx.sink, std::move(engine), place.worker_cpu, default_decoder == "rnnt",
                                       (size_t)std::max(1.0, num("max_queue", 256)), num("max_audio_s", 400), cfg);
  return Status::Ok();
}

}  // namespace vc::indic
