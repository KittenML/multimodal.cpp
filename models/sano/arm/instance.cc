// SPDX-License-Identifier: Apache-2.0 (engine code); the Sano weights and eSpeak-ng are GPL-3.0 (MM_GPL=ON only).
// models/sano/arm/instance.cc: the ARM backend ("arm-sano", vc::sano::load_arm) of the shared "sano"
// plugin (models/sano/plugin.cc). SanoTTS piper-lite "amy" on Android arm64 phones (and Linux
// arm64), served through the Multimodal.cpp C ABI (multimodal.h). The engine is the Sano CPU engine (models/sano/src:
// direct NEON conv kernels with fused epilogues, polyphase ConvT, time-tiled fused residual banks, a cross-request
// tile scheduler) wrapped by models/sano/arm/phone_engine.cpp. eSpeak-ng is dlopen'ed in process and requires the GPL build.
// The Android build is for testing.
//
// Numerics: X tier (fp32 FMA in a fixed per-output order, the reference's precision). Output bytes do not depend on
// tiling, thread count, the tiled/units schedule or concurrent requests, and the model has no sampling, so the plugin
// declares BATCH_INVARIANT and SEEDED_DETERMINISM (any seed gives the same bytes).
//
// desc.pack: a directory holding config.json, espeak-ng-data/ and the weights: amy-f32-packed.gguf (pre-packed by
//   `sano-phone-cli --write-packed`, preferred: no load-time repack) or amy-f32.gguf (the board's file, packed at load). With desc.sha256 set, <pack>/manifest.json must exist and hash to it (the
//   manifest lists every file's SHA-256; apps verify files when they install the pack).
// desc.options_json (all optional):
//   "gguf", "config", "espeak_data" (the espeak-ng-data directory), "espeak_library" (path of libespeak-ng.so;
//     default "libespeak-ng.so", found through the app's native library directory)
//   "threads": 2              decoder worker threads (the registered phone configuration is 2)
//   "pin": "7,6"              CPUs for the workers (round robin); default: OS placement
//   "fuse_banks": 7           time-tiled fused residual banks per decoder stage (bitmask)
//   "units": false            buffered requests through the exact unit path (low-memory mode) instead of tiled stages
//   "unit_frames": "16,32,64" unit sizes in frames for streamed output (and units mode)
//   "text_chunk_size": 280    audio.cpp's sentence chunking (codepoints)
//   "request_threads": 2      requests in flight at once (they share the workers tile by tile)
//   "max_queue": 64           queued requests beyond the in-flight ones before MM_ERR_OVERLOADED
//   "warmup": false           run one short request inside load (off: load time stays comparable to audio.cpp's)
// Request control_json: {"text_chunk_size": N} only (other keys fail with MM_ERR_UNSUPPORTED).
// Formats: MM_FORMAT_PCM (s16le, lrint(clamp(x) * 32767), the CPU server's conversion), MM_FORMAT_WAV (PCM16 mono),
//   MM_FORMAT_F32 (the engine's float output clamped to [-1, 1], before any int16 rounding).
// Output modes: COMPLETE and STREAM_FILE give one AUDIO event with the whole file (tiled schedule unless "units");
//   STREAM publishes exact halo-tiled units in order as they finish (first audio after the first 16-frame unit),
//   with the same bytes as COMPLETE.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../backend.h"
#include "phone_engine.h"
#include "sha256_lite.h"
#include "vc/data_archive.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace {

using vc::EventRecord;
using vc::Status;

// ampixa/sanoTTS gguf/amy (the board's pinned amy-f32.gguf; same pin as the HIP backend).
constexpr const char* kRevision = "4a8194aa1dd958033ee449b3ad30c37e536b216e";

std::string wav_header(uint32_t data_bytes, int sr) {
  std::string out(44, '\0');
  char* p = out.data();
  auto u32 = [&](size_t at, uint32_t v) { std::memcpy(p + at, &v, 4); };
  auto u16 = [&](size_t at, uint16_t v) { std::memcpy(p + at, &v, 2); };
  std::memcpy(p, "RIFF", 4);
  u32(4, data_bytes == 0xFFFFFFFFu ? 0xFFFFFFFFu : 36 + data_bytes);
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

void append_samples(std::vector<uint8_t>* out, int32_t format, const float* a, size_t n) {
  const size_t at = out->size();
  if (format == MM_FORMAT_F32) {
    out->resize(at + n * 4);
    std::memcpy(out->data() + at, a, n * 4);
    return;
  }
  out->resize(at + n * 2);
  auto* d = reinterpret_cast<int16_t*>(out->data() + at);
  for (size_t k = 0; k < n; ++k) d[k] = static_cast<int16_t>(std::lrint(a[k] * 32767.0F));  // a is clamped
}

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ','))
    if (!tok.empty()) v.push_back(std::stoi(tok));
  return v;
}

std::string list_option(const vc::json::Value& opt, const char* key, const std::string& fallback) {
  const vc::json::Value* v = opt.get(key);
  if (!v) return fallback;
  if (v->is_string()) return v->str;
  if (v->is_array()) {
    std::string s;
    for (const auto& x : v->arr) s += (s.empty() ? "" : ",") + std::to_string(int(x.num));
    return s;
  }
  if (v->is_number()) return std::to_string(int(v->num));
  return fallback;
}

struct Req {
  uint64_t pub = 0;
  std::string text;
  double speed = 1.0;
  int64_t chunk = 0;
  int32_t format = MM_FORMAT_PCM;
  int32_t output = MM_OUTPUT_COMPLETE;
  bool metrics = false;
  int64_t deadline_ns = 0;
  std::shared_ptr<std::atomic<int32_t>> cancel = std::make_shared<std::atomic<int32_t>>(-1);  // -1 = live, else reason
  std::chrono::steady_clock::time_point submitted = std::chrono::steady_clock::now();
};

class SanoArm final : public vc::ModelInstance {
 public:
  SanoArm(vc::EventSink* sink, std::unique_ptr<sano::PhoneEngine> engine, int request_threads, int max_queue,
          std::string sha)
      : sink_(sink), engine_(std::move(engine)), max_queue_(max_queue), sha_(std::move(sha)) {
    for (int i = 0; i < std::max(1, request_threads); ++i) threads_.emplace_back([this] { loop(); });
  }
  ~SanoArm() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT |
                MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = engine_ ? engine_->sample_rate() : 22050;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->revision, sizeof out->revision, "%s", kRevision);
    std::snprintf(out->sha256, sizeof out->sha256, "%s", sha_.c_str());
  }

  std::string stats_json() const override {
    if (!engine_) return "{}";
    const auto& l = engine_->load_times();
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "{\"requests\":%llu,\"completed\":%llu,\"errors\":%llu,\"cancelled\":%llu,\"rejected\":%llu,"
                  "\"inflight\":%d,\"queued\":%zu,\"workers\":%d,\"units\":%s,\"load_ms\":{\"gguf\":%.3f,"
                  "\"pack\":%.3f,\"frontend\":%.3f,\"sched\":%.3f,\"total\":%.3f}}",
                  (unsigned long long)requests_.load(), (unsigned long long)completed_.load(),
                  (unsigned long long)errors_.load(), (unsigned long long)cancelled_.load(),
                  (unsigned long long)rejected_.load(), inflight_.load(), queued(), engine_->workers(),
                  engine_->options().units ? "true" : "false", l.gguf_ms, l.pack_ms, l.frontend_ms, l.sched_ms,
                  l.total_ms);
    return buf;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.sampler.present)
      return Status::Error(MM_ERR_INVALID_REQUEST, "sano has no sampler (deterministic model)", "sampler");
    if (p.marking == MM_MARKING_WATERMARK)
      return Status::Error(MM_ERR_UNSUPPORTED, "sano has no watermark", "marking");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_WAV && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_UNSUPPORTED, "sano (arm) outputs pcm, wav or f32", "response_format");
    if (p.voice > 1) return Status::Error(MM_ERR_INVALID_VOICE, "sano has one voice (amy)", "voice");
    if (p.language && *p.language && std::strncmp(p.language, "en", 2) != 0)
      return Status::Error(MM_ERR_INVALID_REQUEST, "sano amy speaks English (en-us)", "language");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_REQUEST, "input must not be empty", "input");
    const double speed = p.speed == 0.0 ? 1.0 : p.speed;
    if (!(speed >= 0.5 && speed <= 2.0)) return Status::Error(MM_ERR_INVALID_REQUEST, "speed must be in [0.5, 2]", "speed");
    auto r = std::make_shared<Req>();
    r->chunk = chunk_size_;
    if (p.control_json && *p.control_json) {
      vc::json::Value c;
      std::string perr;
      if (!vc::json::parse(p.control_json, &c, &perr) || !c.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: " + perr, "control_json");
      for (const auto& kv : c.obj)
        if (kv.first != "text_chunk_size")
          return Status::Error(MM_ERR_UNSUPPORTED, "sano control_json has no key '" + kv.first + "'", "control_json");
      r->chunk = int64_t(c.number_or("text_chunk_size", double(r->chunk)));
      if (r->chunk <= 0) return Status::Error(MM_ERR_INVALID_REQUEST, "text_chunk_size must be positive", "control_json");
    }
    r->pub = h.id;
    r->text.assign(p.text, p.text_len);
    r->speed = speed;
    r->format = p.format;
    r->output = p.output;
    r->metrics = (p.flags & MM_REQ_METRICS) != 0;
    r->deadline_ns = p.deadline_ns;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (max_queue_ > 0 && int(queue_.size()) >= max_queue_) {
        rejected_.fetch_add(1);
        return Status::Error(MM_ERR_OVERLOADED, "sano request queue is full", "input");
      }
      queue_.push_back(r);
      live_[r->pub] = r->cancel;
    }
    requests_.fetch_add(1);
    cv_.notify_one();
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (!name || !*name || !std::strcmp(name, "amy") || !std::strcmp(name, "default")) {
      *out = 1;
      return Status::Ok();
    }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("sano has one voice (amy), not '") + name + "'", "voice");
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

  // Idempotent. A queued request finishes at once; a running one stops its remaining units (streamed or units mode)
  // or completes its current text chunk (tiled mode), then publishes DONE(MM_ERR_CANCELLED / DEADLINE_EXCEEDED).
  Status cancel(uint64_t id, int32_t reason) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_.find(id);
    if (it == live_.end()) return Status::Ok();
    int32_t expect = -1;
    it->second->compare_exchange_strong(expect, reason);
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = 0;
    out->n_buckets = 0;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->coalesce_us = 0;
    out->priority_class = MM_PRIORITY_STANDARD;
    out->max_queue = max_queue_;
    return Status::Ok();
  }

  void shutdown() override {
    if (stopped_.exchange(true)) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : live_) {
        int32_t expect = -1;
        kv.second->compare_exchange_strong(expect, MM_CANCEL_SHUTDOWN);
      }
    }
    cv_.notify_all();
    for (auto& t : threads_)
      if (t.joinable()) t.join();
    threads_.clear();
    engine_.reset();
  }

 private:
  size_t queued() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
  }

  void finish(const Req& r, int32_t st, const std::string& msg) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_.erase(r.pub);
    }
    EventRecord d;
    d.kind = MM_EVENT_DONE;
    d.status = st;
    if (st != MM_OK) {
      vc::fill_error(Status::Error(st, msg.empty() ? "sano request failed" : msg), &d.error);
      d.has_error = true;
      (st == MM_ERR_CANCELLED || st == MM_ERR_DEADLINE_EXCEEDED ? cancelled_ : errors_).fetch_add(1);
    } else {
      completed_.fetch_add(1);
    }
    sink_->publish(r.pub, std::move(d));
  }

  static int32_t cancel_status(int32_t reason) {
    return reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
  }

  void loop() {
    while (true) {
      std::shared_ptr<Req> r;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopped_ || !queue_.empty(); });
        if (queue_.empty()) return;  // stopped and drained
        r = queue_.front();
        queue_.pop_front();
      }
      if (stopped_) {
        finish(*r, MM_ERR_CANCELLED, "model is unloading");
        continue;
      }
      inflight_.fetch_add(1);
      run(*r);
      inflight_.fetch_sub(1);
    }
  }

  void run(Req& r) {
    using clk = std::chrono::steady_clock;
    const int sr = engine_->sample_rate();
    if (r.cancel->load() >= 0) return finish(r, cancel_status(r.cancel->load()), "cancelled before start");
    if (r.deadline_ns > 0) {
      const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
      if (now >= r.deadline_ns) return finish(r, MM_ERR_DEADLINE_EXCEEDED, "deadline passed before start");
    }
    // The engine polls a bool; mirror the shared reason into it from the sink and between pieces.
    std::atomic<bool> stop{false};
    auto poll = [&] {
      if (r.cancel->load(std::memory_order_relaxed) >= 0) stop = true;
      if (r.deadline_ns > 0) {
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
        if (now >= r.deadline_ns) {
          int32_t expect = -1;
          r.cancel->compare_exchange_strong(expect, MM_CANCEL_DEADLINE);
          stop = true;
        }
      }
      return !stop.load();
    };
    const bool stream = r.output == MM_OUTPUT_STREAM;
    sano::PhoneResult res;
    int32_t chunk_index = 0;
    int64_t sample_begin = 0;
    try {
      if (stream) {
        bool header_sent = false;
        sano::PcmSink sink = [&](const float* a, size_t n) {
          EventRecord ev;
          ev.kind = MM_EVENT_AUDIO;
          if (r.format == MM_FORMAT_WAV && !header_sent) {
            const std::string hdr = wav_header(0xFFFFFFFFu, sr);  // streamed WAV: unknown length
            ev.data.assign(hdr.begin(), hdr.end());
            header_sent = true;
          }
          append_samples(&ev.data, r.format, a, n);
          ev.sample_begin = sample_begin;
          ev.samples = int32_t(n);
          ev.chunk_index = chunk_index++;
          ev.sample_rate = sr;
          sample_begin += int64_t(n);
          sink_->publish(r.pub, std::move(ev));
          return poll();
        };
        poll();
        res = engine_->synthesize(r.text, r.speed, &sink, &stop, r.chunk, 1);
      } else {
        poll();
        res = engine_->synthesize(r.text, r.speed, nullptr, &stop, r.chunk, -1);
      }
    } catch (const std::invalid_argument& e) {
      return finish(r, MM_ERR_INVALID_REQUEST, e.what());
    } catch (const std::exception& e) {
      return finish(r, MM_ERR_SPEECH_GENERATION_FAILED, e.what());
    }
    poll();
    const int32_t reason = r.cancel->load();
    if (reason >= 0) return finish(r, cancel_status(reason), "cancelled");
    if (stream) {
      EventRecord fin;  // empty final chunk marks the end of the stream
      fin.kind = MM_EVENT_AUDIO;
      fin.sample_begin = sample_begin;
      fin.samples = 0;
      fin.chunk_index = chunk_index++;
      fin.is_final = 1;
      fin.sample_rate = sr;
      sink_->publish(r.pub, std::move(fin));
    } else {
      EventRecord a;
      a.kind = MM_EVENT_AUDIO;
      const size_t n = res.pcm.size();
      if (r.format == MM_FORMAT_WAV) {
        const std::string hdr = wav_header(uint32_t(n * 2), sr);
        a.data.reserve(44 + n * 2);
        a.data.assign(hdr.begin(), hdr.end());
      } else {
        a.data.reserve(n * (r.format == MM_FORMAT_F32 ? 4 : 2));
      }
      append_samples(&a.data, r.format, res.pcm.data(), n);
      res.pcm = std::vector<float>();  // free the float copy before publishing
      a.sample_begin = 0;
      a.samples = int32_t(n);
      a.chunk_index = 0;
      a.is_final = 1;
      a.sample_rate = sr;
      sink_->publish(r.pub, std::move(a));
    }
    if (r.metrics) {
      EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "sano";
      char buf[320];
      std::snprintf(buf, sizeof buf,
                    "{\"g2p_ms\":%.3f,\"synth_ms\":%.3f,\"first_audio_ms\":%.3f,\"queue_ms\":%.3f,\"samples\":%zu,"
                    "\"tokens\":%zu,\"frames\":%lld,\"sample_rate\":%d,\"schedule\":\"%s\"}",
                    res.g2p_ms, res.synth_ms, res.first_ms,
                    std::chrono::duration<double, std::milli>(clk::now() - r.submitted).count() - res.g2p_ms -
                        res.synth_ms,
                    res.samples, res.tokens, (long long)res.frames, sr,
                    stream || engine_->options().units ? "units" : "tiled");
      m.fields_json = buf;
      sink_->publish(r.pub, std::move(m));
    }
    finish(r, MM_OK, "");
  }

  vc::EventSink* sink_;
  std::unique_ptr<sano::PhoneEngine> engine_;
  int64_t chunk_size_ = 280;
  int max_queue_ = 64;
  std::string sha_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Req>> queue_;
  std::unordered_map<uint64_t, std::shared_ptr<std::atomic<int32_t>>> live_;
  std::vector<std::thread> threads_;
  std::atomic<bool> stopped_{false};
  std::atomic<int> inflight_{0};
  std::atomic<uint64_t> requests_{0}, completed_{0}, errors_{0}, cancelled_{0}, rejected_{0};

 public:
  void set_chunk_size(int64_t c) { chunk_size_ = c; }
};

Status load_arm_impl(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CPU)
    return Status::Error(MM_ERR_UNSUPPORTED, "this sano backend runs on CPUs (ARM NEON / x86 AVX2)");
  vc::json::Value opt;
  std::string perr;
  if (!vc::json::parse(ctx.options_json, &opt, &perr) || !opt.is_object())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
  const std::string pack = ctx.desc->pack && *ctx.desc->pack ? ctx.desc->pack : "";
  auto in_pack = [&](const char* key, const char* file) {
    const std::string v = opt.string_or(key, "");
    if (!v.empty()) return v;
    return pack.empty() ? std::string() : pack + "/" + file;
  };
  sano::PhoneOptions o;
  // Weights: the pre-packed file when the pack has one (no load-time repack; same bytes), else the original GGUF.
  o.model = opt.string_or("gguf", "");
  if (o.model.empty() && !pack.empty()) {
    const std::string packed = pack + "/amy-f32-packed.gguf";
    o.model = std::ifstream(packed).good() ? packed : pack + "/amy-f32.gguf";
  }
  o.config = in_pack("config", "config.json");
  o.espeak_data = vc::resolve_espeak_data(in_pack("espeak_data", "espeak-ng-data"));
#if defined(__APPLE__)
  o.espeak_lib = in_pack("espeak_library", "libespeak-ng.dylib");
#else
  o.espeak_lib = opt.string_or("espeak_library", "libespeak-ng.so");
#endif
  if (o.model.empty() || o.config.empty())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano needs desc.pack (amy-f32.gguf + config.json)", "pack");
  o.threads = int(opt.number_or("threads", 2));
  if (o.threads < 1 || o.threads > 64) return Status::Error(MM_ERR_INVALID_ARGUMENT, "threads must be 1..64", "options_json");
  try {
    o.pin = parse_list(list_option(opt, "pin", ""));
    o.unit_frames = parse_list(list_option(opt, "unit_frames", "16,32,64"));
  } catch (const std::exception&) {
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "pin / unit_frames must be lists of integers", "options_json");
  }
  if (o.unit_frames.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "unit_frames is empty", "options_json");
  o.fuse_banks = int(opt.number_or("fuse_banks", 7));
  o.units = opt.bool_or("units", false);
  o.prefix_single = opt.bool_or("prefix_single", false);
  o.spin_us = int(opt.number_or("spin_us", 0));
  o.chunk_size = int64_t(opt.number_or("text_chunk_size", 280));
  const int request_threads = int(opt.number_or("request_threads", 2));
  const int max_queue = int(opt.number_or("max_queue", 64));
  std::string sha;
  if (ctx.desc->sha256 && *ctx.desc->sha256) {
    if (pack.empty()) return Status::Error(MM_ERR_INTEGRITY, "desc.sha256 needs a pack with manifest.json", "sha256");
    std::ifstream f(pack + "/manifest.json", std::ios::binary);
    if (!f) return Status::Error(MM_ERR_INTEGRITY, "pack has no manifest.json to check desc.sha256", "sha256");
    std::stringstream ss;
    ss << f.rdbuf();
    sha = sano_sha256_hex(ss.str());
    if (sha != ctx.desc->sha256)
      return Status::Error(MM_ERR_INTEGRITY, "manifest.json SHA-256 " + sha + " does not match desc.sha256", "sha256");
  }
  std::unique_ptr<sano::PhoneEngine> engine;
  try {
    engine = std::make_unique<sano::PhoneEngine>(o);
    if (opt.bool_or("warmup", false)) (void)engine->synthesize("Warm up.", 1.0);
  } catch (const std::invalid_argument& e) {
    return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("sano: ") + e.what(), "options_json");
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTERNAL, std::string("sano load: ") + e.what(), "pack");
  }
  auto inst = std::make_unique<SanoArm>(ctx.sink, std::move(engine), request_threads, max_queue, sha);
  inst->set_chunk_size(o.chunk_size);
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace

namespace vc::sano {
Status load_arm(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) { return load_arm_impl(ctx, out); }
}  // namespace vc::sano
