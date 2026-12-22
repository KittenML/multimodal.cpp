// IndicConformer 600M on NVIDIA GPUs: the "vck-cuda" backend of the Multimodal.cpp "indic-conformer" plugin (lane
// indic-cuda, updated). Production form of the initial engine: no Python and no TorchScript on the request path.
//
// Request path: mm_asr_submit -> asr_submit (validate language / decoder, decode WAV or PCM to 16 kHz, admission by
// queue length) -> FIFO queue -> one device thread. Whenever the device is free it takes the queued requests (up to
// `max_batch` requests and `max_rows` encoder frames), groups them by decoder and language, sorts each group by
// length and runs it in sub-batches of at most `chunk_rows` encoder frames, shortest first; each sub-batch's
// transcripts are published as soon as it finishes. Engine (mm_indic.cu): CUDA log-mel front end (cuFFT), dw-striding
// subsampling, 24 FastConformer layers on varlen-packed rows, per-language CTC head or g-cached greedy RNNT.
// Then: detokenise -> one final TRANSCRIPT (t0 = 0, t1 = duration) -> DONE.
//
// Options (mm_model_desc.options_json; every key optional, unknown keys fail closed):
//   "math": "f32" (default, X tier: FP32 FFMA GEMMs, TF32 off) | "tf32" (T32 class, labelled)
//   "decoder": "ctc" (default) | "rnnt"      default head when a request names none (control_json {"decoder": ...})
//   "default_language": none (language required) | e.g. "hi"
//   "max_batch": 32         requests per device batch (initial etune: 32 beat 64)
//   "max_rows": 8192        encoder frames per device batch
//   "chunk_rows": 0         sub-batch size in encoder frames (0 = the whole batch in one call)
//   "max_audio_s": 163      longest request (the precomputed rel-pos window covers 2048 encoder frames = 163.8 s)
//   "max_queue": 4096       queued requests before overloaded (429)
//   "coalesce_us": 0        wait up to this long for more requests when the queue is short (0 = never wait)
//   "algo_cache": ""        cuBLASLt algorithm cache prefix (fresh processes reuse the pinned GEMM algorithms)
//   "fixed_rows": 0         > 0: batch-invariant GEMMs (one algorithm per shape for every batch, tuned at this many rows)
//   "gemm_search": "heuristic" (time cuBLASLt's top 16) | "exhaustive" (also every algo id x tile x split-K x reduction)
//   "pretune_rows": 4096    tune every GEMM shape bucket up to this many rows at load (no tuning inside a request)
//   "rnnt_frame_scan": 16   RNNT joint frames evaluated per launch while the predictor state is fixed (exact)
//   "warmup": true          one CTC and one RNNT batch at load
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "../../../core/src/registry/json_lite.h"
#include "../backend.h"
#include "audio_in.h"
#include "indic_cuda.h"
#include "vc/registry.h"

namespace vc::indic {
namespace {

using cuda::kModelRate;

int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

EventRecord done_event(int32_t status, const std::string& message = {}) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    fill_error(Status::Error(status, message.empty() ? "request failed" : message), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

// Encoder frames of n samples: STFT frames n/160 + 1, then three stride-2 convolutions (k3, pad 1).
int encoder_frames(size_t n) {
  if (n <= 256) return 0;
  int L = int(n / 160 + 1);
  for (int i = 0; i < 3; ++i) L = (L - 1) / 2 + 1;
  return L;
}

std::string language_key(const std::string& s) {
  std::string k;
  for (char c : s) {
    if (c == '-' || c == '_') break;
    k.push_back(char(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
  }
  return k;
}

struct Job {
  uint64_t id = 0;
  uint32_t flags = 0;
  std::vector<float> pcm;
  std::string lang;
  int decoder = 0;  // 0 ctc, 1 rnnt
  int frames = 0;
  int64_t submit_ns = 0;
  int64_t deadline_ns = 0;
  bool resampled = false;
  std::atomic<bool> cancelled{false};
};

class CudaInstance final : public ModelInstance {
 public:
  CudaInstance(EventSink* sink, void* eng, std::string lane, std::string mode, std::string backend, std::string tier,
               std::string evidence)
      : sink_(sink), eng_(eng), lane_(std::move(lane)), mode_(std::move(mode)), backend_(std::move(backend)),
        tier_(std::move(tier)), evidence_(std::move(evidence)) {}

  ~CudaInstance() override {
    shutdown();
    if (eng_) vci_destroy(eng_);
  }

  Status init(const json::Value& opt, int device) {
    device_ = device;
    max_batch_ = int(opt.number_or("max_batch", 32));
    max_rows_ = int(opt.number_or("max_rows", 8192));
    chunk_rows_ = int(opt.number_or("chunk_rows", 0));
    max_queue_ = int(opt.number_or("max_queue", 4096));
    coalesce_us_ = int(opt.number_or("coalesce_us", 0));
    max_frames_ = encoder_frames(size_t(opt.number_or("max_audio_s", 163.0) * kModelRate));
    fixed_rows_ = int(opt.number_or("fixed_rows", 0));
    const std::string dec = opt.string_or("decoder", "ctc");
    if (dec != "ctc" && dec != "rnnt")
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "decoder must be ctc or rnnt", "options_json");
    default_decoder_ = dec == "rnnt" ? 1 : 0;
    default_lang_ = language_key(opt.string_or("default_language", ""));
    if (max_batch_ < 1 || max_batch_ > 1024 || max_rows_ < 256 || max_rows_ > 65536 || chunk_rows_ < 0 ||
        max_frames_ < 1 || max_frames_ > 2048 || max_queue_ < 1 || coalesce_us_ < 0)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "max_batch/max_rows/chunk_rows/max_audio_s/max_queue out of range",
                           "options_json");
    // vocabularies
    const char* langs = vci_meta(eng_, "langs");
    if (!langs) return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack metadata has no langs", "pack");
    std::string all(langs), cur;
    for (size_t i = 0; i <= all.size(); ++i) {
      if (i == all.size() || all[i] == ',') {
        if (!cur.empty()) {
          const char* d = nullptr;
          size_t n = 0;
          if (vci_vocab(eng_, cur.c_str(), &d, &n) != 0 || !vci_has_lang(eng_, cur.c_str()))
            return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack has no vocabulary / head for " + cur, "pack");
          std::vector<std::string> pieces;
          std::string piece;
          for (size_t k = 0; k <= n; ++k) {
            if (k == n || d[k] == '\n') {
              pieces.push_back(piece);
              piece.clear();
            } else {
              piece.push_back(d[k]);
            }
          }
          if (pieces.size() < 256) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vocabulary of " + cur + " too short", "pack");
          vocab_[cur] = std::move(pieces);
        }
        cur.clear();
      } else {
        cur.push_back(all[i]);
      }
    }
    if (!default_lang_.empty() && !vocab_.count(default_lang_))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_language not in the pack", "options_json");
    char err[512] = {0};
    const int pre = int(opt.number_or("pretune_rows", 4096));
    if (pre > 0 && vci_pretune(eng_, std::min(pre, max_rows_), err, sizeof err) != 0)
      return Status::Error(MM_ERR_INTERNAL, std::string("pretune: ") + err);
    if (opt.bool_or("warmup", true)) {
      std::vector<float> w(16000 * 4);
      uint32_t s = 12345;
      for (float& v : w) {
        s = s * 1664525u + 1013904223u;
        v = float(int32_t(s >> 16) - 32768) / 32768.f * 0.01f;
      }
      const float* ptr = w.data();
      const int n = int(w.size());
      const char* lang = vocab_.begin()->first.c_str();
      std::vector<int> out(1024), cnt(1), steps(1);
      for (int d = 0; d < 2; ++d)
        if (vci_transcribe(eng_, d, 1, &ptr, &n, &lang, out.data(), 1024, cnt.data(), steps.data(), err, sizeof err) != 0)
          return Status::Error(MM_ERR_INTERNAL, std::string("warmup: ") + err);
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) device_bytes_ = uint64_t(total_b - free_b);
    worker_ = std::thread([this] { loop(); });
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_CROSS_REQUEST_BATCHING |
                (fixed_rows_ > 0 ? MM_CAP_BATCH_INVARIANT : 0u);
    out->sample_rate = kModelRate;
    out->max_audio_s = max_frames_ * 8 / 100;
    out->precision_tier = tier_ == "P" ? MM_TIER_P : MM_TIER_X;
    std::snprintf(out->backend, sizeof(out->backend), "%s", backend_.c_str());
    std::snprintf(out->lane, sizeof(out->lane), "%s", lane_.c_str());
    std::snprintf(out->mode, sizeof(out->mode), "%s", mode_.c_str());
    std::snprintf(out->evidence, sizeof(out->evidence), "%s", evidence_.c_str());
    out->device_bytes = device_bytes_;
  }

  std::string stats_json() const override {
    char eng[1200] = {0};
    vci_stats(eng_, eng, sizeof eng);
    std::lock_guard<std::mutex> lk(mu_);
    char b[2000];
    std::snprintf(b, sizeof(b),
                  "{\"queued\":%zu,\"inflight\":%zu,\"batches\":%llu,\"calls\":%llu,\"requests\":%llu,\"frames\":%llu,"
                  "\"device_ms\":%.3f,\"rejected_queue\":%llu,\"cancelled\":%llu,\"failed\":%llu,"
                  "\"max_batch_requests\":%d,\"max_batch_frames\":%d,\"device_bytes\":%llu,\"engine\":%s}",
                  queue_.size(), jobs_.size(), (unsigned long long)batches_, (unsigned long long)calls_,
                  (unsigned long long)requests_, (unsigned long long)frames_, device_ns_ / 1e6,
                  (unsigned long long)rejected_, (unsigned long long)cancelled_, (unsigned long long)failed_,
                  max_b_seen_, max_f_seen_, (unsigned long long)device_bytes_, eng[0] ? eng : "{}");
    return b;
  }

  Status asr_submit(const RequestHandle& h, const mm_asr_params& p) override {
    if (broken_.load()) return Status::Error(MM_ERR_DEVICE_LOST, "device error; restart the engine");
    auto job = std::make_shared<Job>();
    job->id = h.id;
    job->flags = p.flags;
    job->submit_ns = mono_ns();
    job->deadline_ns = p.deadline_ns;
    job->decoder = default_decoder_;
    const std::string lang = p.language && *p.language ? language_key(p.language) : default_lang_;
    if (lang.empty())
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language is required (an IndicConformer language code)", "language");
    if (!vocab_.count(lang))
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + lang + "' is not served by this model", "language");
    job->lang = lang;
    if (p.task != MM_ASR_TRANSCRIBE) return Status::Error(MM_ERR_UNSUPPORTED, "only transcription is supported", "task");
    if (p.control_json && *p.control_json) {
      json::Value c;
      std::string err;
      if (!json::parse(p.control_json, &c, &err) || !c.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: " + (err.empty() ? std::string("not an object") : err),
                             "control_json");
      for (const auto& m : c.obj)
        if (m.first != "decoder")
          return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: unknown key " + m.first, "control_json");
      if (const json::Value* d = c.get("decoder")) {
        if (!d->is_string() || (d->str != "ctc" && d->str != "rnnt"))
          return Status::Error(MM_ERR_INVALID_REQUEST, "decoder must be ctc or rnnt", "control_json");
        job->decoder = d->str == "rnnt" ? 1 : 0;
      }
    }
    Status s = cuda::pcm_from_params(p, &job->pcm, &job->resampled);
    if (!s.ok()) return s;
    job->frames = encoder_frames(job->pcm.size());
    if (job->frames < 1)
      return Status::Error(MM_ERR_INVALID_AUDIO_DURATION, "audio shorter than 17 ms", "file");
    if (job->frames > max_frames_)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG,
                           "audio longer than the model limit (" + std::to_string(max_frames_ * 8 / 100) + " s)", "file");
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "shutting down");
      if (int(queue_.size()) >= max_queue_) {
        ++rejected_;
        return Status::Error(MM_ERR_OVERLOADED, "queue full");
      }
      queue_.push_back(job);
      jobs_[job->id] = job;
    }
    cv_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<Job> job;
    bool queued = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return Status::Ok();
      job = it->second;
      if (job->cancelled.exchange(true)) return Status::Ok();
      auto q = std::find(queue_.begin(), queue_.end(), job);
      if (q != queue_.end()) {
        queue_.erase(q);
        jobs_.erase(it);
        queued = true;
        ++cancelled_;
      }
    }
    // A queued request ends now; one already taken by the device thread ends after its sub-batch.
    if (queued) sink_->publish(id, done_event(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    const uint32_t sz = out->struct_size;
    *out = mm_batch_policy{};
    out->struct_size = sz;
    std::lock_guard<std::mutex> lk(mu_);
    out->max_rows = max_batch_;
    out->coalesce_us = coalesce_us_;
    out->max_queue = max_queue_;
    out->priority_class = MM_PRIORITY_STANDARD;
    return Status::Ok();
  }

  Status batch_policy_set(const mm_batch_policy& p) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (p.max_queue > 0) max_queue_ = p.max_queue;
    if (p.coalesce_us >= 0) coalesce_us_ = p.coalesce_us;
    if (p.max_rows > 0) max_batch_ = std::min(p.max_rows, 1024);
    return Status::Ok();
  }

  void shutdown() override {
    std::deque<std::shared_ptr<Job>> rest;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_ && !worker_.joinable()) return;
      stop_ = true;
      rest.swap(queue_);
      for (auto& j : rest) jobs_.erase(j->id);
    }
    cv_.notify_all();
    for (auto& j : rest) sink_->publish(j->id, done_event(MM_ERR_CANCELLED, "shutting down"));
    if (worker_.joinable()) worker_.join();
  }

 private:
  void loop() {
    cudaSetDevice(device_);
    std::vector<std::shared_ptr<Job>> batch;
    while (true) {
      batch.clear();
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        if (coalesce_us_ > 0 && int(queue_.size()) < max_batch_) {
          const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(coalesce_us_);
          cv_.wait_until(lk, until, [&] { return stop_ || int(queue_.size()) >= max_batch_; });
          if (stop_) return;
        }
        int rows = 0;
        while (!queue_.empty() && int(batch.size()) < max_batch_) {
          const auto& j = queue_.front();
          if (!batch.empty() && rows + j->frames > max_rows_) break;
          rows += j->frames;
          batch.push_back(j);
          queue_.pop_front();
        }
      }
      run_batch(batch);
    }
  }

  void finish(const std::shared_ptr<Job>& j, EventRecord&& transcript, int32_t status, const std::string& msg,
              const std::string& metrics) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_.erase(j->id);
      if (status == MM_ERR_CANCELLED) ++cancelled_;
      else if (status != MM_OK) ++failed_;
    }
    if (status == MM_OK) {
      sink_->publish(j->id, std::move(transcript));
      if ((j->flags & MM_REQ_METRICS) && !metrics.empty()) {
        EventRecord m;
        m.kind = MM_EVENT_METRICS;
        m.name = "indic";
        m.fields_json = metrics;
        sink_->publish(j->id, std::move(m));
      }
    }
    sink_->publish(j->id, done_event(status, msg));
  }

  void run_batch(std::vector<std::shared_ptr<Job>>& batch) {
    const int64_t now = mono_ns();
    std::vector<std::shared_ptr<Job>> live;
    for (auto& j : batch) {
      if (j->cancelled.load()) finish(j, {}, MM_ERR_CANCELLED, "cancelled", {});
      else if (j->deadline_ns > 0 && now > j->deadline_ns)
        finish(j, {}, MM_ERR_DEADLINE_EXCEEDED, "deadline exceeded", {});
      else live.push_back(j);
    }
    if (live.empty()) return;
    // Shortest first; within the sort, one decoder and one language stay adjacent so a sub-batch has one decoder and
    // its languages form runs (one CTC head GEMM per run).
    std::stable_sort(live.begin(), live.end(), [](const std::shared_ptr<Job>& a, const std::shared_ptr<Job>& b) {
      if (a->decoder != b->decoder) return a->decoder < b->decoder;
      return a->frames < b->frames;
    });
    const int B = int(live.size());
    int total = 0;
    for (auto& j : live) total += j->frames;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++batches_;
      max_b_seen_ = std::max(max_b_seen_, B);
      max_f_seen_ = std::max(max_f_seen_, total);
    }
    for (int i0 = 0; i0 < B;) {
      int i1 = i0, rows = 0;
      while (i1 < B && live[size_t(i1)]->decoder == live[size_t(i0)]->decoder &&
             (i1 == i0 || chunk_rows_ <= 0 || rows + live[size_t(i1)]->frames <= chunk_rows_)) {
        rows += live[size_t(i1)]->frames;
        ++i1;
      }
      std::vector<std::shared_ptr<Job>> sub(live.begin() + i0, live.begin() + i1);
      // languages adjacent inside the sub-batch (stable: keeps the length order within a language)
      std::stable_sort(sub.begin(), sub.end(),
                       [](const std::shared_ptr<Job>& a, const std::shared_ptr<Job>& b) { return a->lang < b->lang; });
      run_call(sub, B, total);
      i0 = i1;
    }
  }

  void run_call(std::vector<std::shared_ptr<Job>>& sub, int batch_requests, int batch_frames) {
    const int n = int(sub.size());
    const int dec = sub[0]->decoder;
    const size_t nn = static_cast<size_t>(n);
    std::vector<const float*> ptrs(nn);
    std::vector<int> ns(nn), counts(nn), steps(1);
    std::vector<const char*> langs(nn);
    int rows = 0, cap = 1;
    for (int i = 0; i < n; ++i) {
      ptrs[size_t(i)] = sub[size_t(i)]->pcm.data();
      ns[size_t(i)] = int(sub[size_t(i)]->pcm.size());
      langs[size_t(i)] = sub[size_t(i)]->lang.c_str();
      rows += sub[size_t(i)]->frames;
      cap = std::max(cap, dec == 1 ? sub[size_t(i)]->frames * 10 + 1 : sub[size_t(i)]->frames + 1);
    }
    if (tok_.size() < size_t(n) * size_t(cap)) tok_.resize(size_t(n) * size_t(cap));
    char err[512] = {0};
    const int64_t t0 = mono_ns();
    const int rc = vci_transcribe(eng_, dec, n, ptrs.data(), ns.data(), langs.data(), tok_.data(), cap, counts.data(),
                                  steps.data(), err, sizeof err);
    const int64_t t1 = mono_ns();
    if (rc != 0) {
      const std::string e = err;
      // A CUDA error inside the engine is sticky for this context: stop admitting (the supervisor restarts us).
      const bool sticky = e.find("CUDA") != std::string::npos || e.find("cuda") != std::string::npos;
      if (sticky) broken_ = true;
      for (auto& j : sub) finish(j, {}, sticky ? MM_ERR_DEVICE_LOST : MM_ERR_TRANSCRIPTION_FAILED, e, {});
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++calls_;
      requests_ += uint64_t(n);
      frames_ += uint64_t(rows);
      device_ns_ += double(t1 - t0);
    }
    for (int i = 0; i < n; ++i) {
      auto& j = sub[size_t(i)];
      if (j->cancelled.load()) {
        finish(j, {}, MM_ERR_CANCELLED, "cancelled", {});
        continue;
      }
      if (counts[size_t(i)] > cap) {
        finish(j, {}, MM_ERR_TRANSCRIPTION_FAILED, "token buffer overflow", {});
        continue;
      }
      EventRecord ev;
      ev.kind = MM_EVENT_TRANSCRIPT;
      ev.is_final = 1;
      ev.segment_index = 0;
      ev.text = cuda::detok(tok_.data() + size_t(i) * size_t(cap), counts[size_t(i)], vocab_.at(j->lang));
      ev.t0_ms = 0;
      ev.t1_ms = int64_t(j->pcm.size()) * 1000 / kModelRate;
      char fj[320];
      std::snprintf(fj, sizeof(fj),
                    "{\"language\":\"%s\",\"decoder\":\"%s\",\"encoder_frames\":%d,\"effective_batch_requests\":%d,"
                    "\"call_requests\":%d,\"call_frames\":%d,\"batch_frames\":%d,\"resampled\":%s}",
                    j->lang.c_str(), dec ? "rnnt" : "ctc", j->frames, batch_requests, n, rows, batch_frames,
                    j->resampled ? "true" : "false");
      ev.fields_json = fj;
      char mj[240];
      std::snprintf(mj, sizeof(mj),
                    "{\"queue_ms\":%.3f,\"device_ms\":%.3f,\"call_requests\":%d,\"call_frames\":%d,\"rnnt_steps\":%d}",
                    double(t0 - j->submit_ns) / 1e6, double(t1 - t0) / 1e6, n, rows, dec ? steps[0] : 0);
      finish(j, std::move(ev), MM_OK, {}, mj);
    }
  }

  EventSink* sink_;
  void* eng_;
  std::string lane_, mode_, backend_, tier_, evidence_;
  int device_ = 0, max_batch_ = 32, max_rows_ = 8192, chunk_rows_ = 0, max_queue_ = 4096, coalesce_us_ = 0;
  int max_frames_ = 2048, fixed_rows_ = 0, default_decoder_ = 0;
  std::string default_lang_;
  std::map<std::string, std::vector<std::string>> vocab_;
  uint64_t device_bytes_ = 0;
  std::vector<int> tok_;  // device-thread scratch

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  bool stop_ = false;
  std::atomic<bool> broken_{false};
  std::thread worker_;
  uint64_t batches_ = 0, calls_ = 0, requests_ = 0, frames_ = 0, rejected_ = 0, cancelled_ = 0, failed_ = 0;
  double device_ns_ = 0;
  int max_b_seen_ = 0, max_f_seen_ = 0;
};

}  // namespace

Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CUDA)
    return Status::Error(MM_ERR_NO_BACKEND, "vck-cuda needs an engine on a CUDA device", "device_kind");
  json::Value opt;
  std::string err;
  if (!json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &opt, &err) || !opt.is_object())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + err, "options_json");
  static const char* kKeys[] = {"math",       "decoder",    "default_language", "max_batch",    "max_rows",
                                "chunk_rows", "max_audio_s", "max_queue",        "coalesce_us",  "algo_cache",
                                "fixed_rows", "pretune_rows", "rnnt_frame_scan", "warmup", "gemm_search"};
  for (const auto& m : opt.obj)
    if (std::find_if(std::begin(kKeys), std::end(kKeys), [&](const char* k) { return m.first == k; }) == std::end(kKeys))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: unknown key " + m.first, "options_json");
  const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
  if (pack.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack (the .safetensors file) is required", "pack");
  const std::string math = opt.string_or("math", "f32");
  if (math != "f32" && math != "tf32")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "math must be f32 or tf32", "options_json");
  if (cudaSetDevice(ctx.device) != cudaSuccess)
    return Status::Error(MM_ERR_NO_BACKEND, "cudaSetDevice failed", "device");
  const std::string cache = opt.string_or("algo_cache", "");
  char e[512] = {0};
  void* eng = vci_open(pack.c_str(), math == "tf32" ? 1 : 0, cache.c_str(), int(opt.number_or("fixed_rows", 0)),
                       int(opt.number_or("rnnt_frame_scan", 16)), opt.string_or("gemm_search", "heuristic") == "exhaustive",
                       e, sizeof e);
  if (!eng) return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("vck-cuda: ") + e, "pack");
  const LaneEntry* le = ctx.lane_entry;
  std::string tier = le ? le->tier : "X";
  if (math == "tf32") tier = "P";  // T32 is not the reference precision (FP32): always a labelled row
  auto inst = std::make_unique<CudaInstance>(ctx.sink, eng, ctx.lane, ctx.mode, le ? le->backend : "vck-cuda", tier,
                                             le ? le->evidence : "");
  Status s = inst->init(opt, ctx.device);  // owns `eng` from here on
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace vc::indic
