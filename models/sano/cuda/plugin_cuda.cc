// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin, CUDA backend)
//
// models/sano/cuda/plugin_cuda.cc: the "sano" plugin's CUDA backend (lanes.json backend "cuda-sano"), served through
// the Multimodal.cpp C ABI (multimodal.h). SanoTTS piper-lite voice amy (ampixa/sanoTTS @ 4a8194aa), 22.05 kHz mono.
//
// One process, one CUDA context, one GPU thread that drains every queued unit into ONE ragged batch per step
// (engine.cu: requests concatenated along time with zero gaps, so each output sample's arithmetic does not depend
// on its batch mates: MM_CAP_BATCH_INVARIANT). Host threads run the eSpeak-ng front end concurrently with the GPU.
// No sampling: any seed gives the same bytes (MM_CAP_SEEDED_DETERMINISM). Numerics: X tier (fp32 storage and math).
// Default "fast" = numpy tap order with FMA chains (99.65% of PCM16 samples identical to the numpy reference, max
// 1 LSB; the same arithmetic class as TensorRT/cuDNN FP32); "exact" = numpy's separate multiply-add order (99.85%).
//
// desc.pack: the weight pack directory (tools/convert_pack.py: weights.fp16.bin, index.tsv, config.tsv); desc.sha256
// (optional) is checked against the pack's weights_sha256. desc.options_json (all optional):
//   "espeak_library": the pack's, else the package's, else the system's   "espeak_data": "<pack>/espeak-ng-data"
//   "arith": "fast" | "exact"     "max_batch": 64     "max_frames": 16384
//   "spin_us": 1000              GPU thread polls this long before sleeping (0 = plain condition-variable waits)
//   "gpu_workers": 1             GPU threads, each with its own engine (CUDA stream + buffers): with 2, one batch's
//                                host work (duration rounding, frame maps, syncs, D2H) overlaps another's kernels
//   "g2p_helpers": 0             > 0: eSpeak-ng runs in that many sano_g2p_helper child processes (parallel G2P; the
//                                GPL library stays out of the server process); "g2p_helper": path (default: next
//                                to the server executable)
//   "coalesce_us": 2000          with < coalesce_min (8) units ready and requests still in the front end, wait up to
//                                this long for them (0 = run whatever is ready at once)
//   "text_mode": "reference" | "production"   (reference = the numpy reference: one pass, up to 4096 token
//                                             ids, longer text is split as in production;
//                                             production = audio.cpp's sentence chunking with pauses)
//   "stream_first_frames": 32    first streamed unit (frames of 256 samples); the rest follows as one unit
//   "host_threads": 2            front-end workers (eSpeak itself is serialised by a process-wide mutex)
//   "max_queue": 0               queued requests before MM_ERR_OVERLOADED (0 = unlimited)
//   "warmup": true
// Request control_json: {"text_mode": "reference" | "production"} only; other keys fail with MM_ERR_UNSUPPORTED.
// Formats: MM_FORMAT_PCM (s16le), MM_FORMAT_WAV (one complete file), MM_FORMAT_F32 (int16 output / 32768).
// Output: COMPLETE / STREAM_FILE = one AUDIO event; STREAM (pcm, f32) = a small urgent first unit (exact halo
// window, byte-identical to the same samples of a whole render), then the rest (or one chunk per production piece).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>
#include <unistd.h>

#include "backend.h"
#include "engine.h"
#include "frontend.h"
#include "g2p_helper.h"
#include "json_lite.h"
#include "pack.h"
#include "text_modes.h"
#include "vc/data_archive.h"
#include "vc/registry.h"

#ifndef SANO_ENGINE_REVISION
#define SANO_ENGINE_REVISION "unknown"
#endif

namespace vc::sano {
namespace {

using ::sano::Arith;
using ::sano::Engine;
using ::sano::EngineOptions;
using ::sano::Frontend;
using ::sano::Pack;
using ::sano::Result;
using ::sano::Window;

constexpr const char* kRevision = "4a8194aa1dd958033ee449b3ad30c37e536b216e";

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string wav_header(uint32_t data_bytes, int sr) {
  std::string out(44, '\0');
  char* p = out.data();
  auto u32 = [&](size_t at, uint32_t v) { std::memcpy(p + at, &v, 4); };
  auto u16 = [&](size_t at, uint16_t v) { std::memcpy(p + at, &v, 2); };
  std::memcpy(p, "RIFF", 4);
  u32(4, 36 + data_bytes);
  std::memcpy(p + 8, "WAVEfmt ", 8);
  u32(16, 16);
  u16(20, 1);
  u16(22, 1);
  u32(24, static_cast<uint32_t>(sr));
  u32(28, static_cast<uint32_t>(sr) * 2);
  u16(32, 2);
  u16(34, 16);
  std::memcpy(p + 36, "data", 4);
  u32(40, data_bytes);
  return out;
}

// One request. Pieces: reference mode = 1 piece; production mode = the audio.cpp chunks (each followed by a pause).
struct Req {
  uint64_t id = 0;
  std::string text;
  int32_t format = MM_FORMAT_PCM;
  int32_t output = MM_OUTPUT_COMPLETE;
  bool production = false;
  bool metrics = false;
  int64_t deadline_ns = 0;
  int64_t t_submit = 0, t_frontend = 0, t_first_audio = 0;
  // filled by the front end
  std::vector<std::vector<int32_t>> ids;   // per piece
  std::vector<int64_t> pause_samples;      // per piece (after it)
  // results, per piece, in order; `next_publish` = first piece not yet published (streaming)
  std::vector<std::vector<int16_t>> pcm;
  std::vector<uint8_t> piece_done;
  size_t pieces_left = 0;
  size_t next_publish = 0;
  int64_t samples_published = 0;
  int32_t chunk_index = 0;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> finished{false};  // the terminal DONE was published (exactly once)
  std::recursive_mutex pub_mu;        // orders this request's AUDIO events before its DONE (cancel vs GPU thread)
  bool deadline_cancel = false;
};

// One GPU unit: a piece of a request, optionally a frame window of it (streaming).
struct Unit {
  std::shared_ptr<Req> req;
  size_t piece = 0;
  Window window;
  bool first = false;  // urgent first unit of a stream (served before every other unit)
};

class SanoCuda final : public ModelInstance {
 public:
  SanoCuda(EventSink* sink, std::unique_ptr<Pack> pack, std::vector<std::unique_ptr<Engine>> engines, std::unique_ptr<Frontend> fe,
           std::unique_ptr<::sano::G2PPool> g2p,
           std::string options_desc, int host_threads, int max_batch, int64_t first_frames, bool production_default,
           int64_t max_queue, std::string arith, uint64_t device_bytes, int spin_us, int coalesce_us, int coalesce_min)
      : sink_(sink),
        pack_(std::move(pack)),
        engines_(std::move(engines)),
        fe_(std::move(fe)),
        g2p_(std::move(g2p)),
        options_desc_(std::move(options_desc)),
        max_batch_(max_batch),
        first_frames_(first_frames),
        production_default_(production_default),
        max_queue_(max_queue),
        arith_(std::move(arith)),
        device_bytes_(device_bytes) {
    spin_us_ = spin_us;
    coalesce_us_ = coalesce_us;
    coalesce_min_ = coalesce_min;
    sr_ = static_cast<int>(pack_->cfg_i("sample_rate"));
    if (sr_ <= 0) sr_ = 22050;
    for (size_t w = 0; w < engines_.size(); ++w) gpu_.emplace_back([this, w] { gpu_loop(w); });
    for (int i = 0; i < std::max(1, host_threads); ++i) host_.emplace_back([this] { host_loop(); });
  }
  ~SanoCuda() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT |
                MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = sr_;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->revision, sizeof out->revision, "%s", kRevision);
    std::snprintf(out->sha256, sizeof out->sha256, "%s", pack_->config.at("weights_sha256").c_str());
    out->device_bytes = device_bytes_;
  }

  std::string stats_json() const override {
    std::string s = "{\"engine\":\"multimodal-sano-cuda\",\"engine_version\":\"" SANO_ENGINE_REVISION "\",\"arith\":\"" +
                    arith_ + "\",\"submitted\":" + std::to_string(submitted_.load()) +
                    ",\"completed\":" + std::to_string(completed_.load()) +
                    ",\"failed\":" + std::to_string(failed_.load()) +
                    ",\"cancelled\":" + std::to_string(cancelled_.load()) +
                    ",\"rejected\":" + std::to_string(rejected_.load()) +
                    ",\"batches\":" + std::to_string(batches_.load()) +
                    ",\"units\":" + std::to_string(units_.load()) +
                    ",\"isolated_retries\":" + std::to_string(isolated_.load()) +
                    ",\"cancelled_on_gpu\":" + std::to_string(cancelled_on_gpu_.load()) +
                    ",\"frontend_on_gpu_thread\":" + std::to_string(stolen_.load()) + ",\"batch_hist_log2\":[";
    for (int i = 0; i < 8; ++i) s += (i ? "," : "") + std::to_string(batch_hist_[i].load());
    {
      std::lock_guard<std::mutex> lk(mu_);
      s += "],\"host_queue\":" + std::to_string(host_q_.size()) + ",\"gpu_queue\":" +
           std::to_string(urgent_q_.size() + gpu_q_.size()) + ",\"inflight\":" + std::to_string(live_.size());
    }
    s += ",\"options\":" + options_desc_ + "}";
    return s;
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.sampler.present) return Status::Error(MM_ERR_UNSUPPORTED, "sano has no sampler (deterministic model)", "sampler");
    if (p.marking == MM_MARKING_WATERMARK)
      return Status::Error(MM_ERR_UNSUPPORTED, "sano has no watermark", "marking");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_WAV && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "sano (cuda) encodes pcm, wav or f32", "response_format");
    if (p.voice > 1) return Status::Error(MM_ERR_INVALID_VOICE, "sano has one voice (amy)", "voice");
    if (p.language && *p.language && std::strncmp(p.language, "en", 2) != 0)
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "sano amy speaks English (en-us)", "language");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be empty", "input");
    if (!(p.speed == 0.0 || p.speed == 1.0))
      return Status::Error(MM_ERR_UNSUPPORTED, "sano (cuda) renders at speed 1.0 only", "speed");
    bool production = production_default_;
    if (p.control_json && *p.control_json) {
      const std::string c(p.control_json);
      for (const auto& key : ::sano::json::keys(c)) {
        if (key != "text_mode")
          return Status::Error(MM_ERR_UNSUPPORTED, "sano control_json has no key '" + key + "'", "control_json");
      }
      if (auto m = ::sano::json::get_string(c, "text_mode")) {
        if (*m == "production") production = true;
        else if (*m == "reference") production = false;
        else return Status::Error(MM_ERR_INVALID_REQUEST, "text_mode must be reference or production", "control_json");
      }
    }
    auto r = std::make_shared<Req>();
    r->id = h.id;
    r->text.assign(p.text, p.text_len);
    r->format = p.format;
    r->output = p.output;
    r->production = production;
    r->metrics = (p.flags & MM_REQ_METRICS) != 0;
    r->deadline_ns = p.deadline_ns;
    r->t_submit = now_ns();
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (max_queue_ > 0 && static_cast<int64_t>(host_q_.size() + gpu_q_.size()) >= max_queue_) {
        ++rejected_;
        return Status::Error(MM_ERR_OVERLOADED, "sano queue is full", "");
      }
      live_[r->id] = r;
      host_q_.push_back(r);
      host_n_.store(host_q_.size(), std::memory_order_release);
    }
    ++submitted_;
    host_cv_.notify_one();
    gpu_cv_.notify_one();  // an idle GPU thread takes the front end itself (work stealing)
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (!name || !*name || !std::strcmp(name, "amy") || !std::strcmp(name, "default")) {
      *out = 1;
      return Status::Ok();
    }
    return Status::Error(MM_ERR_VOICE_NOT_FOUND, std::string("sano has one voice (amy), not '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v != 1) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "amy");
    std::snprintf(out->language, sizeof out->language, "en-us");
    out->refs = 0;
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = "[{\"name\":\"amy\",\"language\":\"en-us\",\"kind\":0,\"aliases\":[\"default\"]}]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::shared_ptr<Req> r;
    bool queued_only = true;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(id);
      if (it == live_.end()) return Status::Ok();  // finished (idempotent)
      r = it->second;
      r->cancelled = true;
      r->deadline_cancel = reason == MM_CANCEL_DEADLINE;
      // Units of this request that are still queued are dropped now. A unit already on the GPU finishes its step
      // and its result is discarded (finish_unit); the terminal DONE is published now either way, so the in-flight
      // gauge drops at once (production gate: back to 0 within 100 ms) instead of after the GPU step.
      auto drop = [&](std::deque<Unit>& q) {
        q.erase(std::remove_if(q.begin(), q.end(), [&](const Unit& u) { return u.req == r; }), q.end());
      };
      drop(urgent_q_);
      drop(gpu_q_);
      host_q_.erase(std::remove(host_q_.begin(), host_q_.end(), r), host_q_.end());
      host_n_.store(host_q_.size(), std::memory_order_release);
      gpu_n_.store(urgent_q_.size() + gpu_q_.size(), std::memory_order_release);
      queued_only = on_gpu_.count(id) == 0;
      live_.erase(id);
    }
    if (!queued_only) ++cancelled_on_gpu_;
    finish(r, r->deadline_cancel ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED, "cancelled");
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = max_batch_;
    out->n_buckets = 0;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->coalesce_us = 0;
    out->priority_class = MM_PRIORITY_STANDARD;
    out->max_queue = static_cast<int32_t>(max_queue_);
    return Status::Ok();
  }

  void shutdown() override {
    if (stopping_.exchange(true)) return;
    host_cv_.notify_all();
    gpu_cv_.notify_all();
    for (auto& t : host_) t.join();
    for (auto& t : gpu_)
      if (t.joinable()) t.join();
    std::vector<std::shared_ptr<Req>> rest;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : live_) rest.push_back(kv.second);
      live_.clear();
      host_q_.clear();
      urgent_q_.clear();
      gpu_q_.clear();
    }
    for (auto& r : rest) finish(r, MM_ERR_CANCELLED, "model unloaded");
  }

 private:
  // ---- front end (host threads) -------------------------------------------------------------------------------
  // Front end of one request (eSpeak G2P + unit creation). Runs on a host thread, or on the GPU thread when that
  // thread is idle (work stealing: at low concurrency the request then needs one thread hand-off, not two).
  void prepare(const std::shared_ptr<Req>& r) {
    struct Done {  // the request left the front end (ready, failed or cancelled): wake a coalescing GPU thread
      SanoCuda* self;
      ~Done() {
        self->fe_inflight_.fetch_sub(1, std::memory_order_acq_rel);
        self->gpu_cv_.notify_all();
      }
    } done{this};
    if (r->cancelled) return;  // cancel() already published DONE
    try {
      auto run = [&](const auto& enc) {
        if (!r->production) {
          auto ids = enc.encode(r->text, nullptr, false);
          if (static_cast<int64_t>(ids.size()) <= ::sano::kMaxPassTokens) {
            r->ids.push_back(std::move(ids));
            r->pause_samples.push_back(0);
            return;
          }
        }
        // production mode, or too long for one pass: split at sentences
        ::sano::encode_production_text(enc, r->text, sr_, &r->ids, &r->pause_samples);
      };
      if (g2p_) run(*g2p_);
      else run(*fe_);
    } catch (const std::exception& e) {
      fail(r, MM_ERR_INVALID_INPUT, std::string("front end: ") + e.what());
      return;
    }
    r->t_frontend = now_ns();
    const size_t n = r->ids.size();
    r->pcm.assign(n, {});
    r->piece_done.assign(n, 0);
    r->pieces_left = n;
    const bool stream = r->output == MM_OUTPUT_STREAM && r->format != MM_FORMAT_WAV;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (r->cancelled) return;
      for (size_t i = 0; i < n; ++i) {
        if (stream && i == 0 && n == 1 && first_frames_ > 0) {
          urgent_q_.push_back(Unit{r, 0, Window{0, first_frames_}, true});
        } else {
          gpu_q_.push_back(Unit{r, i, Window{}, false});
        }
      }
      gpu_n_.store(urgent_q_.size() + gpu_q_.size(), std::memory_order_release);
    }
    gpu_cv_.notify_one();
  }

  // Bounded spin before a blocking wait: a thread that just finished work polls `ready` for spin_us microseconds,
  // so a request arriving within that window skips the futex wake-up (tens to hundreds of microseconds on an idle
  // core). 0 disables it. Costs at most spin_us of CPU per idle transition.
  template <class Ready>
  void spin_for(Ready ready) const {
    if (spin_us_ <= 0) return;
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
    while (!ready() && !stopping_.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < until) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
  }

  // ---- front end (host threads) -------------------------------------------------------------------------------
  void host_loop() {
    for (;;) {
      std::shared_ptr<Req> r;
      {
        std::unique_lock<std::mutex> lk(mu_);
        host_cv_.wait(lk, [&] { return stopping_ || !host_q_.empty(); });
        if (stopping_) return;
        r = host_q_.front();
        host_q_.pop_front();
        host_n_.store(host_q_.size(), std::memory_order_release);
        fe_inflight_.fetch_add(1, std::memory_order_acq_rel);
      }
      prepare(r);
    }
  }

  // ---- GPU thread ---------------------------------------------------------------------------------------------
  void gpu_loop(size_t w) {
    Engine& engine = *engines_[w];
    for (;;) {
      std::vector<Unit> units;
      spin_for([&] { return gpu_n_.load(std::memory_order_acquire) > 0 || host_n_.load(std::memory_order_acquire) > 0; });
      std::shared_ptr<Req> steal;
      {
        std::unique_lock<std::mutex> lk(mu_);
        gpu_cv_.wait(lk, [&] { return stopping_ || !urgent_q_.empty() || !gpu_q_.empty() || !host_q_.empty(); });
        if (stopping_) return;
        if (urgent_q_.empty() && gpu_q_.empty()) {  // idle GPU: run the front end of the oldest request here
          steal = host_q_.front();
          host_q_.pop_front();
          host_n_.store(host_q_.size(), std::memory_order_release);
          fe_inflight_.fetch_add(1, std::memory_order_acq_rel);
        }
      }
      if (steal) {
        ++stolen_;
        prepare(steal);
      }
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (urgent_q_.empty() && gpu_q_.empty()) continue;
        // Front-end-aware coalescing: when only a few units are ready and other requests are still in eSpeak (or
        // queued for it), wait up to coalesce_us for them, so a closed loop of 4 clients runs batches of ~4
        // instead of 1-2 (the GPU is ~15% more efficient per request at batch 4 than at batch 1). Never for
        // urgent streaming units, never when nothing else is coming.
        if (coalesce_us_ > 0 && urgent_q_.empty()) {
          const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(coalesce_us_);
          while (!stopping_ && urgent_q_.empty() && static_cast<int>(gpu_q_.size()) < coalesce_min_ &&
                 (fe_inflight_.load(std::memory_order_acquire) > 0 || !host_q_.empty()) &&
                 std::chrono::steady_clock::now() < until) {
            gpu_cv_.wait_until(lk, until);
          }
          if (stopping_) return;
        }
        // The engine's token buffers hold 8192 from the start and must not grow: a full card has no room for larger ones.
        // One text has at most 4096; of several long ones the rest waits for the next batch.
        size_t tokens = 0;
        auto take = [&](std::deque<Unit>& q) {
          while (!q.empty() && static_cast<int>(units.size()) < max_batch_) {
            tokens += q.front().req->ids[q.front().piece].size() + 8;
            if (!units.empty() && tokens > 8000) return;
            units.push_back(std::move(q.front()));
            q.pop_front();
          }
        };
        take(urgent_q_);
        take(gpu_q_);
        gpu_n_.store(urgent_q_.size() + gpu_q_.size(), std::memory_order_release);
        for (auto& u : units) on_gpu_[u.req->id]++;
      }
      run_units(engine, units);
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& u : units)
          if (--on_gpu_[u.req->id] == 0) on_gpu_.erase(u.req->id);
      }
    }
  }

  void run_units(Engine& engine, std::vector<Unit>& units) {
    std::vector<const std::vector<int32_t>*> b;
    std::vector<Window> w;
    b.reserve(units.size());
    for (auto& u : units) {
      b.push_back(&u.req->ids[u.piece]);
      w.push_back(u.window);
    }
    ++batches_;
    units_ += static_cast<long long>(units.size());
    int bucket = 0;
    for (size_t n = units.size(); n > 1 && bucket < 7; n >>= 1) ++bucket;
    ++batch_hist_[bucket];
    try {
      auto res = engine.synthesize(b, w);
      for (size_t i = 0; i < units.size(); ++i) finish_unit(units[i], std::move(res[i]));
      return;
    } catch (const std::exception& e) {
      if (units.size() == 1) {
        fail(units[0].req, MM_ERR_REQUEST_TOO_LARGE, std::string("sano: ") + e.what());
        return;
      }
    }
    // One request made the batch fail (e.g. longer than max_frames): isolate it, so its batch mates still finish.
    ++isolated_;
    for (auto& u : units) {
      std::vector<const std::vector<int32_t>*> b1{&u.req->ids[u.piece]};
      std::vector<Window> w1{u.window};
      try {
        auto res = engine.synthesize(b1, w1);
        finish_unit(u, std::move(res[0]));
      } catch (const std::exception& e) {
        fail(u.req, MM_ERR_REQUEST_TOO_LARGE, std::string("sano: ") + e.what());
      }
    }
  }

  void finish_unit(const Unit& u, Result&& res) {
    const auto& r = u.req;
    std::lock_guard<std::recursive_mutex> pl(r->pub_mu);
    if (r->cancelled || r->finished) return;
    if (u.first) {
      // First streamed unit: publish it now, queue the remainder of the utterance behind the older units.
      if (r->t_first_audio == 0) r->t_first_audio = now_ns();
      publish_audio(r, res.pcm, res.frames <= first_frames_);
      if (res.frames > first_frames_) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (!r->cancelled) gpu_q_.push_back(Unit{r, 0, Window{first_frames_, -1}, false});
          gpu_n_.store(urgent_q_.size() + gpu_q_.size(), std::memory_order_release);
        }
        return;  // the GPU loop picks it up next round
      }
      complete(r);
      return;
    }
    const bool stream = r->output == MM_OUTPUT_STREAM && r->format != MM_FORMAT_WAV;
    if (stream && r->ids.size() == 1) {  // remainder of a single-piece stream
      publish_audio(r, res.pcm, true);
      complete(r);
      return;
    }
    r->pcm[u.piece] = std::move(res.pcm);
    r->piece_done[u.piece] = 1;
    --r->pieces_left;
    if (stream) {  // production pieces stream in order, each followed by its pause
      while (r->next_publish < r->pcm.size() && r->piece_done[r->next_publish]) {
        const size_t i = r->next_publish++;
        std::vector<int16_t> chunk = std::move(r->pcm[i]);
        if (i + 1 < r->pcm.size()) chunk.insert(chunk.end(), static_cast<size_t>(r->pause_samples[i]), 0);
        if (r->t_first_audio == 0) r->t_first_audio = now_ns();
        publish_audio(r, chunk, r->next_publish == r->pcm.size());
      }
      if (r->pieces_left == 0) complete(r);
      return;
    }
    if (r->pieces_left > 0) return;
    std::vector<int16_t> all;
    size_t total = 0;
    for (size_t i = 0; i < r->pcm.size(); ++i) total += r->pcm[i].size() + (i + 1 < r->pcm.size() ? r->pause_samples[i] : 0);
    all.reserve(total);
    for (size_t i = 0; i < r->pcm.size(); ++i) {
      all.insert(all.end(), r->pcm[i].begin(), r->pcm[i].end());
      if (i + 1 < r->pcm.size()) all.insert(all.end(), static_cast<size_t>(r->pause_samples[i]), 0);
    }
    r->t_first_audio = now_ns();
    publish_audio(r, all, true);
    complete(r);
  }

  void publish_audio(const std::shared_ptr<Req>& r, const std::vector<int16_t>& pcm, bool is_final) {
    EventRecord a;
    a.kind = MM_EVENT_AUDIO;
    const uint32_t n = static_cast<uint32_t>(pcm.size());
    if (r->format == MM_FORMAT_F32) {
      a.data.resize(size_t(n) * 4);
      float* f = reinterpret_cast<float*>(a.data.data());
      for (uint32_t i = 0; i < n; ++i) f[i] = float(pcm[i]) * (1.0F / 32768.0F);
    } else {
      const size_t hdr = r->format == MM_FORMAT_WAV ? 44 : 0;
      a.data.resize(hdr + size_t(n) * 2);
      if (hdr) {
        const std::string h = wav_header(n * 2, sr_);
        std::memcpy(a.data.data(), h.data(), hdr);
      }
      if (n) std::memcpy(a.data.data() + hdr, pcm.data(), size_t(n) * 2);
    }
    a.sample_begin = r->samples_published;
    a.samples = static_cast<int32_t>(n);
    a.chunk_index = r->chunk_index++;
    a.is_final = is_final ? 1 : 0;
    a.sample_rate = sr_;
    r->samples_published += n;
    sink_->publish(r->id, std::move(a));
  }

  void complete(const std::shared_ptr<Req>& r) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_.erase(r->id);
    }
    if (r->metrics && !r->finished) {
      EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "sano";
      char buf[320];
      std::snprintf(buf, sizeof buf,
                    "{\"frontend_ms\":%.3f,\"first_audio_ms\":%.3f,\"total_ms\":%.3f,\"pieces\":%zu,\"samples\":%lld,"
                    "\"sample_rate\":%d}",
                    (r->t_frontend - r->t_submit) / 1e6, (r->t_first_audio - r->t_submit) / 1e6,
                    (now_ns() - r->t_submit) / 1e6, r->ids.size(), static_cast<long long>(r->samples_published), sr_);
      m.fields_json = buf;
      sink_->publish(r->id, std::move(m));
    }
    ++completed_;
    finish(r, MM_OK, "");
  }

  void fail(const std::shared_ptr<Req>& r, int32_t status, const std::string& msg) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_.erase(r->id);
    }
    ++failed_;
    finish(r, status, msg);
  }

  void finish(const std::shared_ptr<Req>& r, int32_t status, const std::string& msg) {
    std::lock_guard<std::recursive_mutex> pl(r->pub_mu);
    if (r->finished.exchange(true)) return;
    if (status == MM_ERR_CANCELLED || status == MM_ERR_DEADLINE_EXCEEDED) ++cancelled_;
    EventRecord d;
    d.kind = MM_EVENT_DONE;
    d.status = status;
    if (status != MM_OK) {
      fill_error(Status::Error(status, msg.empty() ? "sano request failed" : msg), &d.error);
      d.has_error = true;
    }
    sink_->publish(r->id, std::move(d));
  }

  EventSink* sink_;
  std::unique_ptr<Pack> pack_;
  std::vector<std::unique_ptr<Engine>> engines_;  // one per GPU worker thread (own stream and buffers)
  std::unique_ptr<Frontend> fe_;            // in-process eSpeak-ng (g2p_helpers = 0)
  std::unique_ptr<::sano::G2PPool> g2p_;    // out-of-process eSpeak-ng helpers (g2p_helpers > 0)
  std::string options_desc_;
  int sr_ = 22050;
  int max_batch_;
  int64_t first_frames_;
  bool production_default_;
  int64_t max_queue_;
  std::string arith_;
  uint64_t device_bytes_;

  mutable std::mutex mu_;
  std::condition_variable host_cv_, gpu_cv_;
  std::deque<std::shared_ptr<Req>> host_q_;
  std::deque<Unit> urgent_q_, gpu_q_;
  std::unordered_map<uint64_t, std::shared_ptr<Req>> live_;
  std::unordered_map<uint64_t, int> on_gpu_;
  std::vector<std::thread> host_;
  std::vector<std::thread> gpu_;
  std::atomic<bool> stopping_{false};
  std::atomic<size_t> host_n_{0}, gpu_n_{0};  // queue sizes readable without the lock (spin checks)
  std::atomic<int> fe_inflight_{0};           // requests popped for the front end and not yet ready
  int coalesce_us_ = 0, coalesce_min_ = 8;
  int spin_us_ = 0;
  std::atomic<long long> submitted_{0}, completed_{0}, failed_{0}, cancelled_{0}, rejected_{0}, batches_{0},
      units_{0}, isolated_{0}, cancelled_on_gpu_{0}, stolen_{0};
  std::atomic<long long> batch_hist_[8] = {};
};

}  // namespace

Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CUDA)
    return Status::Error(MM_ERR_UNSUPPORTED, "the cuda-sano backend runs on CUDA devices", "device");
  const std::string opt = ctx.options_json.empty() ? std::string("{}") : ctx.options_json;
  const std::string pack_dir = ctx.desc && ctx.desc->pack && *ctx.desc->pack ? ctx.desc->pack : "";
  if (pack_dir.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano needs desc.pack (weight pack directory)", "pack");
  auto str = [&](const char* key, const std::string& dflt) { return ::sano::json::get_string(opt, key).value_or(dflt); };
  auto num = [&](const char* key, double dflt) { return ::sano::json::get_number(opt, key).value_or(dflt); };
  std::string espeak_lib = str("espeak_library", "");
  std::string espeak_data = vc::resolve_espeak_data(str("espeak_data", pack_dir + "/espeak-ng-data"));
  if (espeak_lib.empty()) espeak_lib = vc::default_espeak_library(pack_dir + "/libespeak-ng.so", espeak_data);
  if (espeak_lib.empty()) espeak_lib = "libespeak-ng.so.1";
  const std::string arith = str("arith", "fast");
  if (arith != "exact" && arith != "fast")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "arith must be exact or fast", "options_json");
  const std::string text_mode = str("text_mode", "reference");
  if (text_mode != "reference" && text_mode != "production")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "text_mode must be reference or production", "options_json");
  const int max_batch = static_cast<int>(num("max_batch", 64));
  const int64_t max_frames = static_cast<int64_t>(num("max_frames", 16384));
  const int64_t first_frames = static_cast<int64_t>(num("stream_first_frames", 32));
  const int g2p_helpers = static_cast<int>(num("g2p_helpers", 0));
  const int host_threads = static_cast<int>(num("host_threads", g2p_helpers > 2 ? g2p_helpers : 2));
  const int64_t max_queue = static_cast<int64_t>(num("max_queue", 0));
  const bool warmup = ::sano::json::get_bool(opt, "warmup").value_or(true);
  const int spin_us = static_cast<int>(num("spin_us", 1000));
  const int gpu_workers = static_cast<int>(num("gpu_workers", 1));
  const int coalesce_us = static_cast<int>(num("coalesce_us", 2000));
  const int coalesce_min = static_cast<int>(num("coalesce_min", 8));
  if (max_batch < 1 || max_frames < 1024 || first_frames < 0 || gpu_workers < 1 || gpu_workers > 4)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "max_batch >= 1, max_frames >= 1024, stream_first_frames >= 0, gpu_workers 1-4",
                         "options_json");
  try {
    if (cudaSetDevice(ctx.device) != cudaSuccess)
      return Status::Error(MM_ERR_NO_BACKEND, "cudaSetDevice(" + std::to_string(ctx.device) + ") failed", "device");
    size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    auto pack = std::make_unique<Pack>(::sano::load_pack(pack_dir));
    const std::string sha = pack->config.at("weights_sha256");
    if (ctx.desc->sha256 && *ctx.desc->sha256 && sha != ctx.desc->sha256)
      return Status::Error(MM_ERR_INTEGRITY, "sano pack weights_sha256 " + sha + " does not match desc.sha256", "sha256");
    EngineOptions eo;
    eo.device = ctx.device;
    eo.arith = arith == "fast" ? Arith::kFast : Arith::kExact;
    eo.max_frames = max_frames;
    std::vector<std::unique_ptr<Engine>> engines;
    for (int w = 0; w < gpu_workers; ++w) engines.push_back(std::make_unique<Engine>(*pack, eo));
    std::unique_ptr<Frontend> fe;
    std::unique_ptr<::sano::G2PPool> g2p;
    if (g2p_helpers > 0) {  // eSpeak-ng (GPL) never loads into the serving process
      std::string helper = str("g2p_helper", "");
      if (helper.empty()) {
        char exe[4096];
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
        std::string self = n > 0 ? std::string(exe, static_cast<size_t>(n)) : std::string();
        helper = self.substr(0, self.rfind('/') + 1) + "sano_g2p_helper";
      }
      g2p = std::make_unique<::sano::G2PPool>(
          helper, std::vector<std::string>{"--pack", pack_dir, "--espeak-lib", espeak_lib, "--espeak-data", espeak_data},
          g2p_helpers);
    } else {
      fe = std::make_unique<Frontend>(espeak_lib, espeak_data, pack->config.at("espeak_voice"), pack->phoneme_ids,
                                      pack->cfg_i("duration_max_tokens"));
    }
    if (warmup) {  // module load, kernel attributes, eSpeak voice
      auto ids = g2p ? g2p->encode("Warm up the engine.") : fe->encode("Warm up the engine.");
      std::vector<const std::vector<int32_t>*> b{&ids};
      for (auto& e : engines) (void)e->synthesize(b);
    }
    size_t free1 = 0;
    cudaMemGetInfo(&free1, &total);
    const uint64_t dev_bytes = free0 > free1 ? free0 - free1 : 0;
    const std::string desc = "{\"arith\":\"" + arith + "\",\"text_mode\":\"" + text_mode +
                             "\",\"max_batch\":" + std::to_string(max_batch) +
                             ",\"max_frames\":" + std::to_string(max_frames) +
                             ",\"stream_first_frames\":" + std::to_string(first_frames) +
                             ",\"host_threads\":" + std::to_string(host_threads) +
                             ",\"max_queue\":" + std::to_string(max_queue) + ",\"spin_us\":" + std::to_string(spin_us) +
                             ",\"gpu_workers\":" + std::to_string(gpu_workers) +
                             ",\"g2p_helpers\":" + std::to_string(g2p_helpers) +
                             ",\"coalesce_us\":" + std::to_string(coalesce_us) + ",\"coalesce_min\":" + std::to_string(coalesce_min) + "}";
    *out = std::make_unique<SanoCuda>(ctx.sink, std::move(pack), std::move(engines), std::move(fe), std::move(g2p), desc,
                                      host_threads,
                                      max_batch, first_frames, text_mode == "production", max_queue, arith, dev_bytes,
                                      spin_us, coalesce_us, coalesce_min);
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTERNAL, std::string("sano load: ") + e.what(), "pack");
  }
  return Status::Ok();
}

}  // namespace vc::sano
