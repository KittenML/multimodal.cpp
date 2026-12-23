// IndicConformer 600M on AMD GPUs (HIP): backend "vck-hip" of the shared Multimodal.cpp "indic-conformer" plugin
// (models/indic/plugin.cc and backend.h). Production form of the
// initial prototype: no Python on the request path.
//
// Request path: mm_asr_submit -> asr_submit (validate, decode WAV/PCM, 16 kHz, language, decoder; admission by queue
// length) -> FIFO queue -> one device thread that forms varlen-packed batches (continuous batching: whenever the
// device is free it takes every queued request up to `bmax` requests and `n3max` encoder frames; no waiting unless
// `coalesce_us` > 0) -> HIP engine (models/indic/hip/indic_engine.cpp: GPU log-mel, subsampling, 24 FastConformer
// layers, per-request language CTC head + argmax) -> detokenise -> TRANSCRIPT (one final segment) + DONE.
//
// Options (mm_model_desc.options_json; every key optional):
//   "n3max": 4096       encoder frames per device batch (capacity; ~3.8 GB of activations + weights at 4096)
//   "bmax": 64          requests per device batch
//   "tmax": 2048        longest request in encoder frames (2048 = 163.8 s); longer -> audio_too_long 413
//   "blas_table": path  frozen rocBLAS solution table ("M N K solution" lines, built offline for this GPU SKU);
//                       default <pack>.blas.tsv when that file exists, else the rocBLAS default heuristic
//   "blas_mode": "table" (default) | "pinned" (one solution per GEMM shape for every M: batch-invariant bits; rows
//                       "0 N K solution" from vci_blas_pin_tune) | "default" (rocBLAS heuristic only) | "lazy" (lab only)
//   "gemm": "rocblas" (default) | "invariant" (own fixed-order FP32 GEMM: bitwise batch-invariant, slower)
//   "attention": "v2" (default, float4) | "v1"
//   "default_language": none (language is required) | e.g. "hi"
//   "max_queue": 4096   queued requests before rate_limit_exceeded (429)
//   "coalesce_us": 0    wait up to this long for more requests when the queue is short (0 = never wait)
//   "warmup": true      run one batch per decoder at load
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
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../backend.h"
#include "common/audio_in.h"
#include "common/indic_text.h"
#include "indic_engine.h"
#include "vc/registry.h"

namespace vc::indic {
namespace {

int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool file_exists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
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

enum class Decoder { Ctc = 0, Rnnt = 1 };

struct Job {
  uint64_t id = 0;
  uint32_t flags = 0;
  std::vector<float> pcm;
  int lang = 0;
  Decoder decoder = Decoder::Ctc;
  int frames = 0;           // encoder frames
  int64_t submit_ns = 0;
  int64_t deadline_ns = 0;
  bool resampled = false;
  std::atomic<bool> cancelled{false};
};

class HipInstance final : public ModelInstance {
 public:
  HipInstance(EventSink* sink, void* eng, std::string lane, std::string mode, std::string backend, std::string tier,
              std::string evidence)
      : sink_(sink), eng_(eng), lane_(std::move(lane)), mode_(std::move(mode)), backend_(std::move(backend)),
        tier_(std::move(tier)), evidence_(std::move(evidence)) {}

  ~HipInstance() override {
    shutdown();
    if (eng_) vci_destroy(eng_);
  }

  void set_pinned(bool p) { pinned_ = p; }

  // Called by load() once the engine and vocabularies are ready.
  Status init(const json::Value& opt, const json::Value& header, int device) {
    device_ = device;
    n3max_ = int(opt.number_or("n3max", 4096));
    bmax_ = int(opt.number_or("bmax", 64));
    tmax_ = int(opt.number_or("tmax", 2048));
    max_queue_ = int(opt.number_or("max_queue", 4096));
    coalesce_us_ = int(opt.number_or("coalesce_us", 0));
    default_lang_ = language_key(opt.string_or("default_language", ""));
    invariant_ = opt.string_or("gemm", "rocblas") == "invariant";
    const json::Value* meta = header.get("meta");
    const json::Value* voc = meta ? meta->get("vocab") : nullptr;
    if (!voc || !voc->is_object()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack has no meta.vocab (rebuild it with make_pack.py)", "pack");
    const int nl = vci_num_langs(eng_);
    for (int l = 0; l < nl; ++l) {
      const std::string name = vci_lang_name(eng_, l);
      const json::Value* v = voc->get(name);
      if (!v || !v->is_array() || v->arr.size() != 257) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vocab for " + name + " missing", "pack");
      std::vector<std::string> pieces;
      for (const auto& x : v->arr) pieces.push_back(x.str);
      lang_index_[name] = l;
      vocab_.push_back(std::move(pieces));
      lang_names_.push_back(name);
    }
    if (!default_lang_.empty() && !lang_index_.count(default_lang_))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_language not in the pack", "options_json");
    vram_ = uint64_t(vci_vram_bytes(eng_));
    bmax_init_ = bmax_;
    if (opt.bool_or("warmup", true)) {
      std::vector<float> w(16000 * 4);
      uint32_t s = 12345;
      for (float& v : w) { s = s * 1664525u + 1013904223u; v = float(int32_t(s >> 16) - 32768) / 32768.f * 0.01f; }
      const float* ptr = w.data();
      const int n = int(w.size()), lang = 0;
      std::vector<int> ids(size_t(vci_frames_for(n))), t(1);
      if (vci_run_lang(eng_, 1, &ptr, &n, &lang, ids.data(), t.data()) < 0)
        return Status::Error(MM_ERR_INTERNAL, std::string("warmup: ") + vci_error());
    }
    worker_ = std::thread([this] { loop(); });
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_CROSS_REQUEST_BATCHING |
                ((invariant_ || (pinned_ && vci_blas_pin_misses(eng_) == 0)) ? MM_CAP_BATCH_INVARIANT : 0u);
    out->sample_rate = kModelRate;
    out->max_audio_s = tmax_ * 8 / 100;
    out->precision_tier = tier_ == "P" ? MM_TIER_P : MM_TIER_X;
    std::snprintf(out->backend, sizeof(out->backend), "%s", backend_.c_str());
    std::snprintf(out->lane, sizeof(out->lane), "%s", lane_.c_str());
    std::snprintf(out->mode, sizeof(out->mode), "%s", mode_.c_str());
    std::snprintf(out->evidence, sizeof(out->evidence), "%s", evidence_.c_str());
    out->device_bytes = vram_;
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    char b[512];
    std::snprintf(b, sizeof(b),
                  "{\"queued\":%zu,\"batches\":%llu,\"requests\":%llu,\"frames\":%llu,\"device_ms\":%.3f,"
                  "\"rejected_queue\":%llu,\"cancelled\":%llu,\"failed\":%llu,\"max_batch_requests\":%d,"
                  "\"max_batch_frames\":%d,\"device_bytes\":%llu,\"blas_pinned\":%s,\"pin_misses\":%ld}",
                  queue_.size(), (unsigned long long)batches_, (unsigned long long)requests_, (unsigned long long)frames_,
                  device_ns_ / 1e6, (unsigned long long)rejected_, (unsigned long long)cancelled_,
                  (unsigned long long)failed_, max_b_seen_, max_f_seen_, (unsigned long long)vram_, pinned_ ? "true" : "false",
                  vci_blas_pin_misses(eng_));
    return b;
  }

  Status asr_submit(const RequestHandle& h, const mm_asr_params& p) override {
    if (broken_.load()) return Status::Error(MM_ERR_DEVICE_LOST, "device error; restart the engine");
    auto job = std::make_shared<Job>();
    job->id = h.id;
    job->flags = p.flags;
    job->submit_ns = mono_ns();
    job->deadline_ns = p.deadline_ns;
    // language (required unless a default is configured)
    std::string lang = p.language && *p.language ? language_key(p.language) : default_lang_;
    if (lang.empty()) return Status::Error(MM_ERR_INVALID_LANGUAGE, "language is required (one of the 22 IndicConformer languages)", "language");
    auto it = lang_index_.find(lang);
    if (it == lang_index_.end()) return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + lang + "' is not served by this model", "language");
    job->lang = it->second;
    if (p.task != MM_ASR_TRANSCRIBE) return Status::Error(MM_ERR_UNSUPPORTED, "only transcription is supported", "task");
    // decoder: control_json {"decoder": "ctc" | "rnnt"}; unknown keys fail closed
    if (p.control_json && *p.control_json) {
      json::Value c;
      std::string err;
      if (!json::parse(p.control_json, &c, &err) || !c.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: " + (err.empty() ? std::string("not an object") : err), "control_json");
      for (const auto& m : c.obj)
        if (m.first != "decoder") return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: unknown key " + m.first, "control_json");
      const std::string d = c.string_or("decoder", "ctc");
      if (d == "rnnt") job->decoder = Decoder::Rnnt;
      else if (d != "ctc") return Status::Error(MM_ERR_INVALID_REQUEST, "decoder must be ctc or rnnt", "control_json");
    }
    if (job->decoder == Decoder::Rnnt && !rnnt_available())
      return Status::Error(MM_ERR_UNSUPPORTED, "the rnnt decoder is not available in this build", "control_json");
    Pcm pcm;
    Status s = pcm_from_params(p, &pcm, &job->resampled);
    if (!s.ok()) return s;
    job->frames = vci_frames_for(int(std::min<size_t>(pcm.x.size(), size_t(1) << 30)));
    if (job->frames == 0) return Status::Error(MM_ERR_INVALID_AUDIO_DURATION, "audio shorter than 32 ms", "file");
    if (job->frames > tmax_ || pcm.x.size() > (size_t(1) << 30))
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than the model limit (" + std::to_string(tmax_ * 8 / 100) + " s)", "file");
    job->pcm = std::move(pcm.x);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "shutting down");
      if (int(queue_.size()) >= max_queue_) {
        ++rejected_;
        return Status::Error(MM_ERR_OVERLOADED, "queue full", "");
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
      if (it == jobs_.end()) return Status::Ok();  // finished or unknown: idempotent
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
    // A queued request ends now; one already on the device ends after its batch (<= one batch of device work).
    if (queued) sink_->publish(id, done_event(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    const uint32_t sz = out->struct_size;
    *out = mm_batch_policy{};
    out->struct_size = sz;
    out->max_rows = bmax_;
    out->coalesce_us = coalesce_us_;
    out->max_queue = max_queue_;
    out->priority_class = MM_PRIORITY_STANDARD;
    return Status::Ok();
  }

  Status batch_policy_set(const mm_batch_policy& p) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (p.max_queue > 0) max_queue_ = p.max_queue;
    if (p.coalesce_us >= 0) coalesce_us_ = p.coalesce_us;
    if (p.max_rows > 0) bmax_ = std::min(p.max_rows, bmax_cap_());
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
  int bmax_cap_() const { return bmax_init_ ? bmax_init_ : bmax_; }
  bool rnnt_available() const { return vci_has_rnnt(eng_) == 1; }

  void loop() {
    vci_set_device(device_);
    std::vector<std::shared_ptr<Job>> batch;
    std::vector<const float*> ptrs;
    std::vector<int> ns, langs, tout;
    std::vector<int> ids(static_cast<size_t>(n3max_));
    tok_cap_ = vci_rnnt_cap(eng_);
    while (true) {
      batch.clear();
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        if (coalesce_us_ > 0 && int(queue_.size()) < bmax_) {
          const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(coalesce_us_);
          cv_.wait_until(lk, until, [&] { return stop_ || int(queue_.size()) >= bmax_; });
          if (stop_) return;
        }
        int frames = 0;
        while (!queue_.empty() && int(batch.size()) < bmax_) {
          const auto& j = queue_.front();
          if (!batch.empty() && frames + j->frames > n3max_) break;
          frames += j->frames;
          batch.push_back(j);
          queue_.pop_front();
        }
      }
      run_batch(batch, ptrs, ns, langs, tout, ids);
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

  void run_batch(std::vector<std::shared_ptr<Job>>& batch, std::vector<const float*>& ptrs, std::vector<int>& ns,
                 std::vector<int>& langs, std::vector<int>& tout, std::vector<int>& ids) {
    const int64_t now = mono_ns();
    std::vector<std::shared_ptr<Job>> live;
    for (auto& j : batch) {
      if (j->cancelled.load()) finish(j, {}, MM_ERR_CANCELLED, "cancelled", {});
      else if (j->deadline_ns > 0 && now > j->deadline_ns) finish(j, {}, MM_ERR_DEADLINE_EXCEEDED, "deadline exceeded", {});
      else live.push_back(j);
    }
    if (live.empty()) return;
    const int B = int(live.size());
    ptrs.resize(size_t(B)); ns.resize(size_t(B)); langs.resize(size_t(B)); tout.resize(size_t(B));
    decs_.resize(size_t(B)); tokn_.resize(size_t(B));
    int frames = 0;
    bool any_rnnt = false;
    for (int r = 0; r < B; ++r) {
      ptrs[size_t(r)] = live[size_t(r)]->pcm.data();
      ns[size_t(r)] = int(live[size_t(r)]->pcm.size());
      langs[size_t(r)] = live[size_t(r)]->lang;
      decs_[size_t(r)] = live[size_t(r)]->decoder == Decoder::Rnnt ? 1 : 0;
      any_rnnt |= decs_[size_t(r)] == 1;
      frames += live[size_t(r)]->frames;
    }
    if (any_rnnt && tok_.size() < size_t(B) * size_t(tok_cap_)) tok_.resize(size_t(B) * size_t(tok_cap_));
    const int64_t t0 = mono_ns();
    const int n = any_rnnt ? vci_run_dec(eng_, B, ptrs.data(), ns.data(), langs.data(), decs_.data(), ids.data(), tout.data(),
                                         tok_.data(), tok_cap_, tokn_.data())
                           : vci_run_lang(eng_, B, ptrs.data(), ns.data(), langs.data(), ids.data(), tout.data());
    const int64_t t1 = mono_ns();
    if (n < 0) {
      const std::string err = vci_error();
      // HIP errors other than a bad request are sticky for this process: stop admitting (the supervisor restarts)
      const bool sticky = err.find("hip") != std::string::npos || err.find("HIP") != std::string::npos;
      if (sticky) broken_ = true;
      for (auto& j : live) finish(j, {}, sticky ? MM_ERR_DEVICE_LOST : MM_ERR_TRANSCRIPTION_FAILED, err, {});
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++batches_;
      requests_ += uint64_t(B);
      frames_ += uint64_t(frames);
      device_ns_ += double(t1 - t0);
      max_b_seen_ = std::max(max_b_seen_, B);
      max_f_seen_ = std::max(max_f_seen_, frames);
    }
    int off = 0;
    for (int r = 0; r < B; ++r) {
      auto& j = live[size_t(r)];
      const int t = tout[size_t(r)];
      if (j->cancelled.load()) {
        finish(j, {}, MM_ERR_CANCELLED, "cancelled", {});
        off += t;
        continue;
      }
      EventRecord ev;
      ev.kind = MM_EVENT_TRANSCRIPT;
      ev.is_final = 1;
      ev.segment_index = 0;
      const bool rn = j->decoder == Decoder::Rnnt;
      if (rn && tokn_[size_t(r)] > tok_cap_) {
        finish(j, {}, MM_ERR_TRANSCRIPTION_FAILED, "rnnt token buffer overflow", {});
        off += t;
        continue;
      }
      ev.text = rn ? token_text(tok_.data() + size_t(r) * size_t(tok_cap_), tokn_[size_t(r)], vocab_[size_t(j->lang)])
                   : ctc_text(ids.data() + off, t, vocab_[size_t(j->lang)]);
      ev.t0_ms = 0;
      ev.t1_ms = int64_t(j->pcm.size()) * 1000 / kModelRate;
      char fj[256];
      std::snprintf(fj, sizeof(fj),
                    "{\"language\":\"%s\",\"decoder\":\"%s\",\"encoder_frames\":%d,\"effective_batch_requests\":%d,"
                    "\"batch_frames\":%d,\"resampled\":%s}",
                    lang_names_[size_t(j->lang)].c_str(), rn ? "rnnt" : "ctc", t, B, frames, j->resampled ? "true" : "false");
      ev.fields_json = fj;
      char mj[200];
      std::snprintf(mj, sizeof(mj), "{\"queue_ms\":%.3f,\"device_ms\":%.3f,\"batch_requests\":%d,\"batch_frames\":%d}",
                    double(t0 - j->submit_ns) / 1e6, double(t1 - t0) / 1e6, B, frames);
      finish(j, std::move(ev), MM_OK, {}, mj);
      off += t;
    }
  }

  EventSink* sink_;
  void* eng_;
  std::string lane_, mode_, backend_, tier_, evidence_;
  int device_ = 0, n3max_ = 4096, bmax_ = 64, bmax_init_ = 0, tmax_ = 2048, max_queue_ = 4096, coalesce_us_ = 0;
  bool invariant_ = false, pinned_ = false;
  std::string default_lang_;
  std::map<std::string, int> lang_index_;
  std::vector<std::string> lang_names_;
  std::vector<std::vector<std::string>> vocab_;
  uint64_t vram_ = 0;
  int tok_cap_ = 0;
  std::vector<int> decs_, tokn_, tok_;  // device-thread scratch

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  bool stop_ = false;
  std::atomic<bool> broken_{false};
  std::thread worker_;
  uint64_t batches_ = 0, requests_ = 0, frames_ = 0, rejected_ = 0, cancelled_ = 0, failed_ = 0;
  double device_ns_ = 0;
  int max_b_seen_ = 0, max_f_seen_ = 0;
};

}  // namespace

Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_HIP) return Status::Error(MM_ERR_NO_BACKEND, "vck-hip needs an engine on a HIP device", "device_kind");
  json::Value opt;
  std::string err;
  if (!json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &opt, &err) || !opt.is_object())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + err, "options_json");
  static const char* kKeys[] = {"n3max", "bmax", "tmax", "blas_table", "blas_mode", "gemm", "attention", "default_language",
                                "max_queue", "coalesce_us", "warmup"};
  for (const auto& m : opt.obj)
    if (std::find_if(std::begin(kKeys), std::end(kKeys), [&](const char* k) { return m.first == k; }) == std::end(kKeys))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: unknown key " + m.first, "options_json");
  const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
  if (pack.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack (the .vcpk file) is required", "pack");
  const int n3max = int(opt.number_or("n3max", 4096)), bmax = int(opt.number_or("bmax", 64)), tmax = int(opt.number_or("tmax", 2048));
  if (n3max < 256 || n3max > 65536 || bmax < 1 || bmax > 1024 || tmax < 64 || tmax > 5000 || tmax > n3max)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "n3max/bmax/tmax out of range", "options_json");
  if (vci_set_device(ctx.device) != 0) return Status::Error(MM_ERR_NO_BACKEND, vci_error(), "device");
  void* eng = vci_create_all(pack.c_str(), n3max, bmax, tmax);
  if (!eng) return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("vck-hip: ") + vci_error(), "pack");
  auto fail = [&](Status s) { vci_destroy(eng); return s; };
  const std::string gemm = opt.string_or("gemm", "rocblas");
  if (gemm != "rocblas" && gemm != "invariant") return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, "gemm must be rocblas or invariant", "options_json"));
  if (gemm == "invariant" && vci_set_gemm(eng, 1, 0, 0, 0) < 0) return fail(Status::Error(MM_ERR_INTERNAL, vci_error()));
  const std::string attn = opt.string_or("attention", "v2");
  if (attn != "v1" && attn != "v2") return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, "attention must be v1 or v2", "options_json"));
  vci_set_attn(eng, attn == "v2");
  const std::string mode = opt.string_or("blas_mode", "table");
  std::string table = opt.string_or("blas_table", "");
  if (table.empty() && file_exists(pack + ".blas.tsv")) table = pack + ".blas.tsv";
  bool pinned = false;
  if (gemm == "rocblas") {
    if (mode == "pinned") {   // one solution per (N, K) at every M: batch-invariant (table rows "0 N K solution")
      if (table.empty()) return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, "blas_mode pinned needs blas_table or <pack>.blas.tsv", "blas_table"));
      if (vci_set_blas_table(eng, table.c_str(), 1) < 0 || vci_set_blas_pinned(eng, 1) < 0)
        return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("blas_table: ") + vci_error(), "blas_table"));
      pinned = true;
    } else if (mode == "table") {
      if (!table.empty() && vci_set_blas_table(eng, table.c_str(), 1) < 0) return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, vci_error(), "blas_table"));
    } else if (mode == "lazy") {
      if (vci_set_blas_table(eng, table.empty() ? nullptr : table.c_str(), 0) < 0) return fail(Status::Error(MM_ERR_INTERNAL, vci_error()));
    } else if (mode != "default") {
      return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, "blas_mode must be pinned, table, default or lazy", "options_json"));
    }
  }
  json::Value header;
  if (!json::parse(vci_header(eng), &header, &err)) return fail(Status::Error(MM_ERR_INVALID_ARGUMENT, "pack header: " + err, "pack"));
  const LaneEntry* le = ctx.lane_entry;
  auto inst = std::make_unique<HipInstance>(ctx.sink, eng, ctx.lane, ctx.mode, le ? le->backend : "vck-hip",
                                            le ? le->tier : "X", le ? le->evidence : "");
  inst->set_pinned(pinned);
  Status s = inst->init(opt, header, ctx.device);  // owns `eng` from here on
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace vc::indic
