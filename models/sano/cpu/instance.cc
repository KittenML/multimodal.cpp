// models/sano/cpu/instance.cc: the "sano" plugin's CPU backend: SanoTTS PiperLite on x86-64
// AVX2+FMA or AArch64 NEON (lanes.json backend "cpu-sano"), served through the Multimodal.cpp C ABI
// (multimodal.h). GPL distribution only (MM_GPL=ON): the eSpeak-ng front end is loaded in-process with dlopen.
//
// Numerics: X tier (fp32 FMA in a fixed per-output order, the reference's precision). Output bytes do not depend on
// tiling, thread count, concurrent requests or streaming vs complete output (identity suite), and the model has no
// sampling, so the backend declares BATCH_INVARIANT and SEEDED_DETERMINISM (any seed gives the same bytes).
//
// desc.pack: a directory with amy-f32.gguf and config.json (ampixa/sanoTTS @ 4a8194aa gguf/amy/).
// desc.options_json (all optional except the eSpeak paths when they are not in the pack):
//   "gguf", "config"                  default <pack>/amy-f32.gguf, <pack>/config.json
//   "raw_manifest", "raw_package", "raw_weights", "raw_phonemes" select a pinned publisher FP16 pack.
//   "espeak_library", "espeak_data"   default <pack>/libespeak-ng.so, <pack>/espeak-ng-data
//                                     ("espeak_data" may also be a .tar holding espeak-ng-data/, extracted once next to it)
//   "threads": 0                      scheduler workers (0 = CPUs in the process affinity mask)
//   "pin": [0,1,...]                  pin worker i to CPU pin[i % n] (empty = no pinning)
//   "max_active": 4                   jobs (text chunks) in the ready set at once (streaming rows use 64)
//   "fuse_banks": 7                   bitmask of decoder stages computed as time-tiled fused residual banks
//   "units": [16, 32]                 streaming unit sizes in frames (the last value repeats)
//   "unit_stages": 3, "prefix_tiled": false   streaming v2 (all decoder stages in units, single-task prefix)
//   "units_buffered": false           complete outputs through the unit path (oldest-first)
//   "lazy_prefix": 0                  streaming: frame prefix computed per tile on demand (first tile N frames;
//                                     0 = whole utterance before the first unit, the initial behaviour)
// Threads: one request driver per in-flight request, from a pool that grows to the peak in-flight count and is
// reused (a driver blocks on its request while the scheduler workers compute).
//   "spin_us": 0                      idle workers poll this long before sleeping (phones)
//   "text_chunk_size": 280            audio.cpp's sentence chunking (codepoints)
//   "max_inflight": 256               plugin admission cap (MM_ERR_OVERLOADED above it; the server queues first)
//   "warmup": true
// Request control_json: {"text_chunk_size": N} only (other keys fail with MM_ERR_UNSUPPORTED).
// Formats: MM_FORMAT_PCM (s16le), MM_FORMAT_WAV (complete outputs only), MM_FORMAT_F32 (the int16 output / 32768).
// Output modes: STREAM publishes exact halo-tiled units as they finish (bytes == the complete output), then an empty
// final chunk (is_final = 1); COMPLETE and STREAM_FILE publish one AUDIO event with the whole file.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "../../../core/src/registry/json_lite.h"
#include "backend.h"
#include "../src/engine.h"
#include "../src/pack_identity.h"
#include "vc/data_archive.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace vc::sano {
namespace {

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

void put_samples(std::vector<uint8_t>* out, const int16_t* pcm, size_t n, int32_t format) {
  const size_t at = out->size();
  if (format == MM_FORMAT_F32) {
    out->resize(at + n * 4);
    float* f = reinterpret_cast<float*>(out->data() + at);
    for (size_t i = 0; i < n; ++i) f[i] = float(pcm[i]) * (1.0F / 32768.0F);
  } else {
    out->resize(at + n * 2);
    std::memcpy(out->data() + at, pcm, n * 2);
  }
}

struct Req {
  std::atomic<bool> cancel{false};
  std::atomic<bool> by_deadline{false};
};

class SanoCpu final : public vc::ModelInstance {
 public:
  SanoCpu(vc::EventSink* sink, std::unique_ptr<::sano::Engine> engine, int64_t chunk_size, int max_inflight,
          std::string backend, std::string voice, std::string language, std::string revision)
      : sink_(sink), engine_(std::move(engine)), chunk_size_(chunk_size), max_inflight_(max_inflight),
        backend_(std::move(backend)), voice_(std::move(voice)), language_(std::move(language)), revision_(std::move(revision)) {}
  ~SanoCpu() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT |
                MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = int32_t(engine_ ? engine_->config().sample_rate : 22050);
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->revision, sizeof out->revision, "%s", revision_.c_str());
    std::snprintf(out->backend, sizeof out->backend, "%s", backend_.c_str());
    out->host_bytes = 0;
  }

  std::string stats_json() const override {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"requests\":%llu,\"completed\":%llu,\"errors\":%llu,\"cancelled\":%llu,\"rejected\":%llu,"
                  "\"inflight\":%d,\"workers\":%d,\"engine_version\":\"%s\"}",
                  (unsigned long long)requests_.load(), (unsigned long long)completed_.load(),
                  (unsigned long long)errors_.load(), (unsigned long long)cancelled_.load(),
                  (unsigned long long)rejected_.load(), inflight_.load(), engine_ ? engine_->workers() : 0, SANO_GIT);
    return buf;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.sampler.present)
      return Status::Error(MM_ERR_INVALID_REQUEST, "sano has no sampler (deterministic model)", "sampler");
    if (p.marking == MM_MARKING_WATERMARK)
      return Status::Error(MM_ERR_UNSUPPORTED, "sano has no watermark", "marking");
    const bool stream = p.output == MM_OUTPUT_STREAM;
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && !(p.format == MM_FORMAT_WAV && !stream))
      return Status::Error(MM_ERR_UNSUPPORTED, "sano (cpu) outputs pcm or f32 (and wav for complete files)",
                           "response_format");
    if (p.voice > 1) return Status::Error(MM_ERR_INVALID_VOICE, "sano has one selected voice", "voice");
    if (p.language && *p.language && ::sano::language_root(p.language) != ::sano::language_root(language_))
      return Status::Error(MM_ERR_INVALID_REQUEST, "language does not match the selected sano voice", "language");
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
    // admission (the server's own queue normally sits in front of this cap)
    int cur = inflight_.load();
    while (true) {
      if (max_inflight_ > 0 && cur >= max_inflight_) {
        rejected_.fetch_add(1);
        return Status::Error(MM_ERR_OVERLOADED, "sano (cpu) is at its in-flight limit");
      }
      if (inflight_.compare_exchange_weak(cur, cur + 1)) break;
    }
    auto req = std::make_shared<Req>();
    {
      std::lock_guard<std::mutex> lk(mu_);
      reqs_[h.id] = req;
    }
    requests_.fetch_add(1);
    Job job{h.id, std::string(p.text, p.text_len), speed, chunk, p.format, stream, (p.flags & MM_REQ_METRICS) != 0,
            p.deadline_ns, req};
    try {
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push_back(std::move(job));
      // a request driver blocks for its request's lifetime (compute runs on the scheduler workers), so the pool
      // grows to the peak in-flight count and its threads are reused (bounded threads, no per-request spawn)
      if (queue_.size() > size_t(idle_drivers_)) drivers_.emplace_back([this] { driver_loop(); });
      else work_cv_.notify_one();
    } catch (const std::exception& e) {
      finish_bookkeeping(h.id);
      return Status::Error(MM_ERR_INTERNAL, std::string("sano: cannot start a request driver: ") + e.what());
    }
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (!name || !*name || voice_ == name || !std::strcmp(name, "default")) {
      *out = 1;
      return Status::Ok();
    }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("sano has one selected voice, not '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v != 1) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "%s", voice_.c_str());
    std::snprintf(out->language, sizeof out->language, "%s", language_.c_str());
    out->refs = 0;
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = "[{\"name\":\"" + voice_ + "\",\"language\":\"" + language_ + "\",\"kind\":0,\"aliases\":[\"default\"]}]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::shared_ptr<Req> r;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = reqs_.find(id);
      if (it == reqs_.end()) return Status::Ok();  // finished (idempotent)
      r = it->second;
    }
    if (reason == MM_CANCEL_DEADLINE) r->by_deadline = true;
    r->cancel = true;  // the scheduler runs no further tiles; the request thread publishes DONE(CANCELLED)
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = 0;  // tile-level cross-request scheduling, not rows
    out->n_buckets = 0;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->coalesce_us = 0;
    out->priority_class = MM_PRIORITY_STANDARD;
    out->max_queue = 0;
    return Status::Ok();
  }

  void shutdown() override {
    if (stopped_.exchange(true)) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : reqs_) kv.second->cancel = true;
    }
    std::unique_lock<std::mutex> lk(mu_);
    idle_.wait(lk, [&] { return inflight_.load() == 0; });  // every request driver published its DONE
    stop_drivers_ = true;
    work_cv_.notify_all();
    lk.unlock();
    for (auto& t : drivers_) t.join();
    engine_.reset();
  }

 private:
  struct Job {
    uint64_t pub;
    std::string text;
    double speed;
    int64_t chunk;
    int32_t format;
    bool stream;
    bool metrics;
    int64_t deadline_ns;
    std::shared_ptr<Req> req;
  };

  void driver_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      if (queue_.empty()) {
        if (stop_drivers_) return;
        ++idle_drivers_;
        work_cv_.wait(lk, [&] { return stop_drivers_ || !queue_.empty(); });
        --idle_drivers_;
        continue;
      }
      Job j = std::move(queue_.front());
      queue_.pop_front();
      lk.unlock();
      run(std::move(j));
      lk.lock();
    }
  }

  void finish_bookkeeping(uint64_t pub) {
    std::lock_guard<std::mutex> lk(mu_);
    reqs_.erase(pub);
    if (inflight_.fetch_sub(1) == 1) idle_.notify_all();
  }

  void run(Job j) {
    const int sr = int(engine_->config().sample_rate);
    int32_t status = MM_OK;
    std::string err;
    ::sano::Result res;
    int32_t chunk_index = 0;
    int64_t sent = 0;
    try {
      if (j.stream) {
        ::sano::Engine::Sink sink = [&](const int16_t* pcm, size_t n) {
          if (j.req->cancel.load(std::memory_order_relaxed)) return false;
          if (n == 0) return true;
          EventRecord a;
          a.kind = MM_EVENT_AUDIO;
          put_samples(&a.data, pcm, n, j.format);
          a.sample_begin = sent;
          a.samples = int32_t(n);
          a.chunk_index = chunk_index++;
          a.is_final = 0;
          a.sample_rate = sr;
          sink_->publish(j.pub, std::move(a));
          sent += int64_t(n);
          return true;
        };
        res = engine_->synthesize(j.text, j.speed, j.chunk, &sink, &j.req->cancel);
        if (j.req->cancel.load()) throw ::sano::Cancelled();
        EventRecord a;  // terminal chunk: the request's audio is complete
        a.kind = MM_EVENT_AUDIO;
        a.sample_begin = sent;
        a.samples = 0;
        a.chunk_index = chunk_index++;
        a.is_final = 1;
        a.sample_rate = sr;
        sink_->publish(j.pub, std::move(a));
      } else {
        res = engine_->synthesize(j.text, j.speed, j.chunk, nullptr, &j.req->cancel);
        if (j.req->cancel.load()) throw ::sano::Cancelled();
        EventRecord a;
        a.kind = MM_EVENT_AUDIO;
        const uint32_t n = uint32_t(res.pcm.size());
        if (j.format == MM_FORMAT_WAV) {
          const std::string hdr = wav_header(n * 2, sr);
          a.data.assign(hdr.begin(), hdr.end());
        }
        put_samples(&a.data, res.pcm.data(), n, j.format);
        a.sample_begin = 0;
        a.samples = int32_t(n);
        a.chunk_index = 0;
        a.is_final = 1;
        a.sample_rate = sr;
        sink_->publish(j.pub, std::move(a));
        sent = n;
      }
    } catch (const ::sano::Cancelled&) {
      status = j.req->by_deadline ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    } catch (const ::sano::TooLongError& e) {
      status = MM_ERR_INVALID_REQUEST;
      err = e.what();
    } catch (const std::exception& e) {
      // front-end rejections ("no speakable text", "input must not be empty") are client errors
      const std::string w = e.what();
      status = (w.find("speakable") != std::string::npos || w.find("must") != std::string::npos ||
                w.find("phoneme") != std::string::npos)
                   ? MM_ERR_INVALID_REQUEST
                   : MM_ERR_INTERNAL;
      err = w;
    }
    if (status == MM_OK && j.metrics) {
      EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "sano";
      char buf[512];
      std::snprintf(buf, sizeof buf,
                    "{\"total_ms\":%.3f,\"first_ms\":%.3f,\"frames\":%lld,\"samples\":%lld,\"sample_rate\":%d,"
                    "\"cpu_ms\":{\"front\":%.3f,\"frame\":%.3f,\"pre\":%.3f,\"up\":%.3f,\"bank\":%.3f,\"post\":%.3f}}",
                    res.ms, res.first_ms, (long long)res.frames, (long long)sent, sr, res.times.ms[0],
                    res.times.ms[1], res.times.ms[2], res.times.ms[4] + res.times.ms[5] + res.times.ms[6],
                    res.times.ms[7] + res.times.ms[8] + res.times.ms[9], res.times.ms[10]);
      m.fields_json = buf;
      sink_->publish(j.pub, std::move(m));
    }
    if (status == MM_OK) completed_.fetch_add(1);
    else if (status == MM_ERR_CANCELLED || status == MM_ERR_DEADLINE_EXCEEDED) cancelled_.fetch_add(1);
    else errors_.fetch_add(1);
    EventRecord d;
    d.kind = MM_EVENT_DONE;
    d.status = status;
    if (status != MM_OK) {
      vc::fill_error(Status::Error(status, err.empty() ? (status == MM_ERR_CANCELLED ? "cancelled" : "sano request failed")
                                                       : err,
                                   status == MM_ERR_INVALID_REQUEST ? "input" : ""),
                     &d.error);
      d.has_error = true;
    }
    sink_->publish(j.pub, std::move(d));
    finish_bookkeeping(j.pub);
  }

  vc::EventSink* sink_;
  std::unique_ptr<::sano::Engine> engine_;
  int64_t chunk_size_;
  int max_inflight_;
  std::string backend_, voice_, language_, revision_;
  std::mutex mu_;
  std::condition_variable idle_;
  std::condition_variable work_cv_;
  std::deque<Job> queue_;
  std::vector<std::thread> drivers_;
  int idle_drivers_ = 0;
  bool stop_drivers_ = false;
  std::unordered_map<uint64_t, std::shared_ptr<Req>> reqs_;
  std::atomic<int> inflight_{0};
  std::atomic<bool> stopped_{false};
  std::atomic<uint64_t> requests_{0}, completed_{0}, errors_{0}, cancelled_{0}, rejected_{0};
};

}  // namespace

Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CPU)
    return Status::Error(MM_ERR_UNSUPPORTED, "the sano cpu backend runs on CPU devices", "device");
  vc::json::Value opt;
  std::string perr;
  if (!vc::json::parse(ctx.options_json, &opt, &perr))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
  const std::string pack = ctx.desc && ctx.desc->pack && *ctx.desc->pack ? ctx.desc->pack : "";
  auto in_pack = [&](const char* key, const char* file) {
    const std::string v = opt.string_or(key, "");
    if (!v.empty()) return v;
    return pack.empty() ? std::string() : pack + "/" + file;
  };
  const std::string voice = opt.string_or("voice", "amy");
  const std::string language = opt.string_or("language", "en-us");
  if (!::sano::safe_pack_id(voice) || !::sano::safe_pack_id(language))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "invalid sano voice or language", "options_json");
  ::sano::Options o;
  o.raw_voice.manifest = opt.string_or("raw_manifest", "");
  if (o.raw_voice.manifest.empty()) {
    o.model = in_pack("gguf", (voice + "-f32.gguf").c_str());
    o.config = in_pack("config", "config.json");
  } else {
    o.raw_voice.package = opt.string_or("raw_package", "");
    o.raw_voice.voice = voice;
    o.model = opt.string_or("raw_weights", "");
    o.config = opt.string_or("raw_phonemes", "");
    if (o.raw_voice.package.empty() || o.model.empty() || o.config.empty())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano raw packs need raw_package, raw_weights and raw_phonemes", "pack");
  }
#if defined(__APPLE__)
  o.espeak_lib = in_pack("espeak_library", "libespeak-ng.dylib");
#elif defined(_WIN32)
  o.espeak_lib = in_pack("espeak_library", "libespeak-ng.dll");
#else
  o.espeak_lib = in_pack("espeak_library", "libespeak-ng.so");
#endif
  o.espeak_data = vc::resolve_espeak_data(in_pack("espeak_data", "espeak-ng-data"));
  if (o.model.empty() || o.config.empty())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano needs desc.pack (amy-f32.gguf + config.json)", "pack");
  o.threads = int(opt.number_or("threads", 0));
  o.max_active = int(opt.number_or("max_active", 4));
  o.fuse_banks = int(opt.number_or("fuse_banks", 7));
  o.unit_stages = int(opt.number_or("unit_stages", 3));
  o.prefix_tiled = opt.bool_or("prefix_tiled", false);
  o.units_buffered = opt.bool_or("units_buffered", false);
  o.lazy_prefix = int(opt.number_or("lazy_prefix", 0));
  o.default_chunk = int64_t(opt.number_or("text_chunk_size", 280));
  o.max_inflight = 0;  // the instance does admission
  if (const vc::json::Value* u = opt.get("units"); u && u->is_array()) {
    o.unit_frames.clear();
    for (const auto& v : u->arr) o.unit_frames.push_back(int(v.num));
  } else {
    o.unit_frames = {16, 32};
  }
  if (const vc::json::Value* pv = opt.get("pin"); pv && pv->is_array())
    for (const auto& v : pv->arr) o.pin.push_back(int(v.num));
  if (o.max_active < 1 || o.default_chunk <= 0 || o.unit_frames.empty())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano: bad max_active / text_chunk_size / units", "options_json");
  const int max_inflight = int(opt.number_or("max_inflight", 256));
  const bool warmup = opt.bool_or("warmup", true);
#if defined(__aarch64__)
  const std::string backend = "cpu-sano";  // AArch64 NEON kernels
#else
  const std::string backend = "cpu-sano";  // x86-64 AVX2+FMA kernels
#endif
  std::unique_ptr<::sano::Engine> engine;
  try {
    engine = std::make_unique<::sano::Engine>(o);
    if (!::sano::matches_pack(voice, language, engine->config().voice, engine->config().language,
                              engine->config().sample_rate))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "sano voice, language or sample rate does not match pack config", "pack");
    if (warmup) {
      (void)engine->synthesize("Warm up.", 1.0, o.default_chunk);  // kernels, eSpeak, arenas
      std::vector<int16_t> sink_pcm;
      ::sano::Engine::Sink s = [&](const int16_t* p, size_t n) { sink_pcm.insert(sink_pcm.end(), p, p + n); return true; };
      (void)engine->synthesize("Warm up.", 1.0, o.default_chunk, &s);
    }
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTERNAL, std::string("sano load: ") + e.what(), "pack");
  }
  const auto* gguf_revision = voice == "amy" ? kRevision : (ctx.desc && ctx.desc->revision ? ctx.desc->revision : "");
  const auto revision = o.raw_voice.manifest.empty() ? gguf_revision : opt.string_or("publisher_revision", "");
  *out = std::make_unique<SanoCpu>(ctx.sink, std::move(engine), o.default_chunk, max_inflight, backend, voice, language, revision);
  return Status::Ok();
}

}  // namespace vc::sano
