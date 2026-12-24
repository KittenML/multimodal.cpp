// models/sano/hip/instance.cc: the HIP backend of the shared "sano" plugin (lanes.json backend
// "hip-sano", loader vc::sano::load_hip in ../backend.h): SanoTTS piper-lite "amy" on
// AMD GPUs (RDNA3, gfx1100), served through the Multimodal.cpp C ABI (multimodal.h). GPL distribution only (MM_GPL=ON):
// the eSpeak-ng front end is loaded in-process with dlopen.
//
// Numerics: X tier (fp32 FFMA everywhere, the reference's precision). Output bytes do not depend on the batch, on
// the launch plan or on halo tiling (sano_bench --check, sano_cli --compare), and the model has no sampling, so the
// plugin declares BATCH_INVARIANT and SEEDED_DETERMINISM (any seed gives the same bytes).
//
// desc.pack: a directory with amy-f32.gguf and config.json (ampixa/sanoTTS @ 4a8194aa gguf/amy/).
// desc.options_json (all optional):
//   "gguf": "<pack>/amy-f32.gguf", "config": "<pack>/config.json"
//   "espeak_library": the pack's, else the package's, else the system's, "espeak_data": "<pack>/espeak-ng-data" (a compat dir
//   that also holds an espeak-ng-data -> . link works for both eSpeak path conventions)
//   "max_batch_frames": 8192   device arena = frames per GPU batch (~75 KiB/frame; 8192 -> ~600 MiB)
//   "tile_frames": 4096        longer segments are computed as exact halo tiles
//   "halo_frames": 40
//   "host_threads": 0          front end + host stages + joins (0 = hardware threads - 1)
//   "run_ahead": 2             GPU batches in flight (2 overlaps packing/completion with the next batch)
//   "run_ahead_frames": 0      run ahead only with >= this many frames queued (0 = max_batch_frames / 2)
//   "text_chunk_size": 280     audio.cpp's sentence chunking (codepoints)
//   "warmup": true
// Request control_json: {"text_chunk_size": N} only (other keys fail with MM_ERR_UNSUPPORTED).
// Formats: MM_FORMAT_PCM (s16le), MM_FORMAT_WAV (PCM16 mono), MM_FORMAT_F32 (the int16 output / 32768, labelled).
// Output modes: COMPLETE and STREAM_FILE give one AUDIO event with the whole file; STREAM gives the same bytes as
// one final chunk (this backend does not publish before completion yet: MM_CAP_STREAM_AUDIO_OUT is not claimed).
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../../../core/src/registry/json_lite.h"
#include "backend.h"
#include "engine.h"
#include "vc/data_archive.h"
#include "vc/model.h"

namespace {

using vc::EventRecord;
using vc::Status;
using vc::sano::SanoEngine;
using vc::sano::SynthResult;
using vc::sano::SynthStatus;

constexpr const char* kRevision = "4a8194aa1dd958033ee449b3ad30c37e536b216e";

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

int32_t to_vc_status(SynthStatus s) {
  switch (s) {
    case SynthStatus::kOk: return MM_OK;
    case SynthStatus::kInvalid: return MM_ERR_INVALID_REQUEST;
    case SynthStatus::kCancelled: return MM_ERR_CANCELLED;
    case SynthStatus::kDeadline: return MM_ERR_DEADLINE_EXCEEDED;
    default: return MM_ERR_INTERNAL;
  }
}

class SanoHip final : public vc::ModelInstance {
 public:
  SanoHip(vc::EventSink* sink, std::unique_ptr<SanoEngine> engine, int64_t chunk_size)
      : sink_(sink), engine_(std::move(engine)), chunk_size_(chunk_size) {}
  ~SanoHip() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT | MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = engine_ ? engine_->config().sample_rate : 22050;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->revision, sizeof out->revision, "%s", kRevision);
    if (engine_) {
      std::snprintf(out->sha256, sizeof out->sha256, "%s", engine_->model_sha256().c_str());
      out->device_bytes = engine_->device_bytes();
    }
  }

  std::string stats_json() const override {
    if (!engine_) return "{}";
    const auto& s = engine_->stats();
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"requests\":%llu,\"errors\":%llu,\"cancelled\":%llu,\"inflight\":%lld,\"segments\":%llu,"
                  "\"units\":%llu,\"tiled_segments\":%llu,\"batches\":%llu,\"frames\":%llu,\"max_batch_units\":%llu,"
                  "\"gpu_units_skipped\":%llu,\"frontend_ms\":%.3f,\"host_stage_ms\":%.3f,\"queue_ms\":%.3f,"
                  "\"gpu_ms\":%.3f,\"request_ms\":%.3f,\"max_batch_frames\":%lld}",
                  (unsigned long long)s.requests.load(), (unsigned long long)s.errors.load(),
                  (unsigned long long)s.cancelled.load(), (long long)s.inflight.load(),
                  (unsigned long long)s.segments.load(), (unsigned long long)s.units.load(),
                  (unsigned long long)s.tiled_segments.load(), (unsigned long long)s.batches.load(),
                  (unsigned long long)s.frames.load(), (unsigned long long)s.max_batch_units.load(),
                  (unsigned long long)s.gpu_units_skipped.load(), s.frontend_us.load() / 1e3,
                  s.host_stage_us.load() / 1e3, s.queue_us.load() / 1e3, s.gpu_us.load() / 1e3,
                  s.request_us.load() / 1e3, (long long)engine_->options().max_frames);
    return buf;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.sampler.present)
      return Status::Error(MM_ERR_INVALID_REQUEST, "sano has no sampler (deterministic model)", "sampler");
    if (p.marking == MM_MARKING_WATERMARK)
      return Status::Error(MM_ERR_UNSUPPORTED, "sano has no watermark", "marking");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_WAV && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_UNSUPPORTED, "sano (hip) outputs pcm, wav or f32", "response_format");
    if (p.voice > 1) return Status::Error(MM_ERR_INVALID_VOICE, "sano has one voice (amy)", "voice");
    if (p.language && *p.language && std::strncmp(p.language, "en", 2) != 0)
      return Status::Error(MM_ERR_INVALID_REQUEST, "sano amy speaks English (en-us)", "language");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_REQUEST, "input must not be empty", "input");
    const double speed = p.speed == 0.0 ? 1.0 : p.speed;
    if (!(speed >= 0.5 && speed <= 2.0))
      return Status::Error(MM_ERR_INVALID_REQUEST, "speed must be in [0.5, 2]", "speed");
    int64_t chunk = chunk_size_;
    if (p.control_json && *p.control_json) {
      vc::json::Value c;
      std::string perr;
      if (!vc::json::parse(p.control_json, &c, &perr) || !c.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: " + perr, "control_json");
      for (const auto& kv : c.obj) {
        if (kv.first != "text_chunk_size")
          return Status::Error(MM_ERR_UNSUPPORTED, "sano control_json has no key '" + kv.first + "'", "control_json");
      }
      chunk = int64_t(c.number_or("text_chunk_size", double(chunk)));
      if (chunk <= 0) return Status::Error(MM_ERR_INVALID_REQUEST, "text_chunk_size must be positive", "control_json");
    }
    vc::sano::SynthRequest r;
    r.text.assign(p.text, p.text_len);
    r.speed = float(speed);
    r.chunk_size = chunk;
    if (p.deadline_ns > 0) r.deadline_us = p.deadline_ns / 1000;  // both CLOCK_MONOTONIC (steady_clock on Linux)
    const uint64_t pub = h.id;
    const int32_t format = p.format;
    const bool metrics = (p.flags & MM_REQ_METRICS) != 0;
    const int sr = engine_->config().sample_rate;
    r.done = [this, pub, format, metrics, sr](SynthResult&& res) { publish(pub, format, metrics, sr, std::move(res)); };
    {
      std::lock_guard<std::mutex> lk(mu_);
      pending_.insert({pub, 0});
    }
    try {
      const uint64_t ticket = engine_->submit(std::move(r));
      std::lock_guard<std::mutex> lk(mu_);
      auto it = pending_.find(pub);
      if (it != pending_.end()) it->second = ticket;  // else: already finished
    } catch (const std::invalid_argument& e) {
      forget(pub);
      return Status::Error(MM_ERR_INVALID_REQUEST, e.what(), "input");
    } catch (const std::exception& e) {
      forget(pub);
      return Status::Error(MM_ERR_NOT_READY, e.what());
    }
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

  Status cancel(uint64_t id, int32_t reason) override {
    uint64_t ticket = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = pending_.find(id);
      if (it == pending_.end()) return Status::Ok();  // finished (idempotent)
      ticket = it->second;
      if (reason == MM_CANCEL_DEADLINE) deadline_.insert({id, true});
    }
    if (ticket) engine_->cancel(ticket);  // runs publish(..., kCancelled) synchronously when not finished
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = 0;  // frame-budgeted ragged batches, not rows
    out->n_buckets = 0;
    out->run_ahead = engine_ ? std::max(1, engine_->options().run_ahead) : 1;  // GPU batches in flight
    out->admission_run_ahead = 1;
    out->coalesce_us = 0;
    out->priority_class = MM_PRIORITY_STANDARD;
    out->max_queue = 0;
    return Status::Ok();
  }

  void shutdown() override {
    if (stopped_.exchange(true)) return;
    if (engine_) engine_->cancel_all();  // every pending request gets DONE(MM_ERR_CANCELLED)
    engine_.reset();
  }

 private:
  void forget(uint64_t pub) {
    std::lock_guard<std::mutex> lk(mu_);
    pending_.erase(pub);
    deadline_.erase(pub);
  }

  void publish(uint64_t pub, int32_t format, bool metrics, int sr, SynthResult&& res) {
    bool by_deadline = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      pending_.erase(pub);
      by_deadline = deadline_.erase(pub) > 0;
    }
    if (res.status == SynthStatus::kOk) {
      EventRecord a;
      a.kind = MM_EVENT_AUDIO;
      const uint32_t n = uint32_t(res.pcm.size());
      if (format == MM_FORMAT_F32) {
        a.data.resize(size_t(n) * 4);
        float* f = reinterpret_cast<float*>(a.data.data());
        for (uint32_t i = 0; i < n; ++i) f[i] = float(res.pcm[i]) * (1.0F / 32768.0F);
      } else {
        const size_t hdr = format == MM_FORMAT_WAV ? 44 : 0;
        a.data.resize(hdr + size_t(n) * 2);
        if (hdr) {
          const std::string h = wav_header(n * 2, sr);
          std::memcpy(a.data.data(), h.data(), hdr);
        }
        std::memcpy(a.data.data() + hdr, res.pcm.data(), size_t(n) * 2);
      }
      a.sample_begin = 0;
      a.samples = int32_t(n);
      a.chunk_index = 0;
      a.is_final = 1;
      a.sample_rate = sr;
      sink_->publish(pub, std::move(a));
      if (metrics) {
        EventRecord m;
        m.kind = MM_EVENT_METRICS;
        m.name = "sano";
        char buf[384];
        std::snprintf(buf, sizeof buf,
                      "{\"frontend_ms\":%.3f,\"host_stage_ms\":%.3f,\"queue_ms\":%.3f,\"total_ms\":%.3f,"
                      "\"segments\":%d,\"units\":%d,\"samples\":%u,\"sample_rate\":%d}",
                      res.frontend_us / 1e3, res.host_us / 1e3, res.queue_us / 1e3, res.total_us / 1e3, res.segments,
                      res.units, n, sr);
        m.fields_json = buf;
        sink_->publish(pub, std::move(m));
      }
    }
    EventRecord d;
    d.kind = MM_EVENT_DONE;
    int32_t st = to_vc_status(res.status);
    if (st == MM_ERR_CANCELLED && by_deadline) st = MM_ERR_DEADLINE_EXCEEDED;
    d.status = st;
    if (st != MM_OK) {
      vc::fill_error(Status::Error(st, res.error.empty() ? "sano request failed" : res.error), &d.error);
      d.has_error = true;
    }
    sink_->publish(pub, std::move(d));
  }

  vc::EventSink* sink_;
  std::unique_ptr<SanoEngine> engine_;
  int64_t chunk_size_;
  std::mutex mu_;
  std::unordered_map<uint64_t, uint64_t> pending_;  // public id -> engine ticket (0 while submitting)
  std::unordered_map<uint64_t, bool> deadline_;
  std::atomic<bool> stopped_{false};
};

}  // namespace

namespace vc::sano {

Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_HIP)
    return Status::Error(MM_ERR_UNSUPPORTED, "this sano backend runs on HIP devices (gfx1100)");
  vc::json::Value opt;
  std::string perr;
  if (!vc::json::parse(ctx.options_json, &opt, &perr))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
  const std::string pack = ctx.desc->pack && *ctx.desc->pack ? ctx.desc->pack : "";
  auto in_pack = [&](const char* key, const char* file) {
    const std::string v = opt.string_or(key, "");
    if (!v.empty()) return v;
    return pack.empty() ? std::string() : pack + "/" + file;
  };
  vc::sano::EngineOptions eo;
  eo.gguf_path = in_pack("gguf", "amy-f32.gguf");
  eo.config_path = in_pack("config", "config.json");
  eo.espeak_data = vc::resolve_espeak_data(in_pack("espeak_data", "espeak-ng-data"));
  eo.espeak_library = opt.string_or("espeak_library", "");
  if (eo.espeak_library.empty())  // left empty, the front end searches for the system's
    eo.espeak_library = vc::default_espeak_library(pack + "/libespeak-ng.so", eo.espeak_data);
  if (eo.gguf_path.empty() || eo.config_path.empty())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano needs desc.pack (amy-f32.gguf + config.json)", "pack");
  eo.device = ctx.device;
  eo.max_frames = int64_t(opt.number_or("max_batch_frames", double(eo.max_frames)));
  eo.tile_frames = int64_t(opt.number_or("tile_frames", double(eo.tile_frames)));
  eo.halo_frames = int64_t(opt.number_or("halo_frames", double(eo.halo_frames)));
  eo.host_threads = int(opt.number_or("host_threads", 0));
  eo.run_ahead = int(opt.number_or("run_ahead", double(eo.run_ahead)));
  eo.run_ahead_frames = int64_t(opt.number_or("run_ahead_frames", 0));
  eo.executor = opt.string_or("executor", "kernels");      // "migraphx": SANO-23 competitor arm, bench builds only
  eo.migx_dir = opt.string_or("migx_dir", "");
  eo.profile = opt.bool_or("profile", false);
  const int64_t chunk = int64_t(opt.number_or("text_chunk_size", 280));
  const bool warmup = opt.bool_or("warmup", true);
  std::unique_ptr<SanoEngine> engine;
  try {
    engine = std::make_unique<SanoEngine>(eo);
    if (ctx.desc->sha256 && *ctx.desc->sha256 && engine->model_sha256() != ctx.desc->sha256)
      return Status::Error(MM_ERR_INTEGRITY, "amy-f32.gguf SHA-256 " + engine->model_sha256() +
                                                 " does not match desc.sha256", "sha256");
    if (warmup) (void)engine->synthesize("Warm up.", 1.0F, chunk);  // kernels, eSpeak, host buffers
  } catch (const std::invalid_argument& e) {
    return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("sano: ") + e.what(), "options_json");
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTERNAL, std::string("sano load: ") + e.what(), "pack");
  }
  *out = std::make_unique<SanoHip>(ctx.sink, std::move(engine), chunk);
  return Status::Ok();
}

}  // namespace vc::sano
