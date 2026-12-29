// The kitten2 plugin: Kitten TTS 2 served by the production kt2n engine (engines/tts2) through its C ABI, unchanged.
// It is the Multimodal.cpp bit-exact oracle: a seeded complete-mode request through mm_tts_submit gives the same bytes
// as kitten-tts-native from the same build (tests/golden/kitten2).
//
// Mapping: mm_tts_params -> kt2n_request_params field by field (same enum values, pinned by static_asserts below).
// Every kt2n request carries user_data = the public Multimodal.cpp id, so the event pump routes events without a lookup
// race. The pump thread polls kt2n and republishes through the engine sink (audio bytes are copied once).
//
// Options (mm_model_desc.options_json), each optional; the defaults are kitten-tts-native's:
//   "max_streams": 1            kt2n max_streams (concurrent requests)
//   "burst_streams": 0          more requests at once while GPU memory is free (kt2n burst_streams; CUDA)
//   "memory_profile": "auto"    auto | default | low
//   "voice_cache": "lru"        all | lru | none   (lru keeps max(max_streams, voice_cache_voices) voices)
//   "voice_cache_voices": 0
//   "inference_only": true      KT2N_CFG_INFERENCE_ONLY (no clone builds)
//   "threads_text": 0
//   "threads": 0                CPU and Metal builds: threads for the models (0 = half of the logical CPUs)
//   "verify_sha256": true       check every bundle file's SHA-256 against config.json before create
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../../core/src/registry/json_lite.h"
#include "cli_core.h"
#include "kt2n/engine.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace {

using vc::EventRecord;
using vc::Status;

// The ABI values the mapping relies on.
static_assert(sizeof(mm_error) == sizeof(kt2n_error), "mm_error mirrors kt2n_error");
static_assert(offsetof(mm_error, message) == offsetof(kt2n_error, message), "mm_error mirrors kt2n_error");
static_assert(int(MM_FORMAT_PCM) == int(KT2N_FORMAT_PCM) && int(MM_FORMAT_WAV) == int(KT2N_FORMAT_WAV) &&
                  int(MM_FORMAT_MP3) == int(KT2N_FORMAT_MP3) && int(MM_FORMAT_OPUS) == int(KT2N_FORMAT_OPUS) &&
                  int(MM_FORMAT_AAC) == int(KT2N_FORMAT_AAC) && int(MM_FORMAT_FLAC) == int(KT2N_FORMAT_FLAC) &&
                  int(MM_FORMAT_F32) == int(KT2N_FORMAT_F32),
              "audio formats");
static_assert(int(MM_OUTPUT_STREAM) == int(KT2N_OUTPUT_STREAM) &&
                  int(MM_OUTPUT_STREAM_FILE) == int(KT2N_OUTPUT_STREAM_FILE) &&
                  int(MM_OUTPUT_COMPLETE) == int(KT2N_OUTPUT_COMPLETE),
              "output modes");
static_assert(unsigned(MM_REQ_TIMELINE) == unsigned(KT2N_REQ_TIMELINE) && unsigned(MM_REQ_SEED) == unsigned(KT2N_REQ_SEED) &&
                  unsigned(MM_REQ_NORMALIZE_OFF) == unsigned(KT2N_REQ_NORMALIZE_OFF),
              "request flags");
static_assert(unsigned(MM_SAMPLER_HAS_PRESET) == unsigned(KT2N_SAMPLER_HAS_MODE) &&
                  unsigned(MM_SAMPLER_HAS_TEMPERATURE) == unsigned(KT2N_SAMPLER_HAS_TEMPERATURE) &&
                  unsigned(MM_SAMPLER_HAS_TOP_P) == unsigned(KT2N_SAMPLER_HAS_TOP_P) &&
                  unsigned(MM_SAMPLER_HAS_TOP_K) == unsigned(KT2N_SAMPLER_HAS_TOP_K) &&
                  unsigned(MM_SAMPLER_HAS_MIN_P) == unsigned(KT2N_SAMPLER_HAS_MIN_P) &&
                  unsigned(MM_SAMPLER_HAS_MAX_NEW_TOKENS) == unsigned(KT2N_SAMPLER_HAS_MAX_NEW_TOKENS),
              "sampler bits");
static_assert(int(MM_CANCEL_REQUEST) == int(KT2N_CANCEL_REQUEST) && int(MM_CANCEL_DEADLINE) == int(KT2N_CANCEL_DEADLINE) &&
                  int(MM_CANCEL_SHUTDOWN) == int(KT2N_CANCEL_SHUTDOWN),
              "cancel reasons");
static_assert(int(MM_ERR_GPU_MEMORY_LIMIT) == int(KT2N_ERR_GPU_MEMORY_LIMIT) &&
                  int(MM_ERR_INVALID_CONSENT_TRANSCRIPT) == int(KT2N_ERR_INVALID_CONSENT_TRANSCRIPT) &&
                  int(MM_ERR_INTERNAL) == int(KT2N_ERR_INTERNAL),
              "status codes");

constexpr int32_t kRate = 24000;
// kt2n LM batching (engines/tts2/include/kt2n/lm.h:45,85,90 @ 9624ffa).
constexpr int32_t kBuckets[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 40, 48, 64};

Status from_kt2n(int32_t rc, const kt2n_error& e, const char* what) {
  if (rc == KT2N_OK) return Status::Ok();
  Status s;
  s.code = rc;
  s.param = e.param;
  s.message = e.message[0] ? std::string(e.message) : std::string(what) + " failed (kt2n status " + std::to_string(rc) + ")";
  return s;
}

class Kitten2 final : public vc::ModelInstance {
 public:
  Kitten2(vc::EventSink* sink, kt2n_engine* engine, kt2n::cli::Bundle bundle, int32_t max_streams)
      : sink_(sink), engine_(engine), bundle_(std::move(bundle)), max_streams_(max_streams) {
    kt2n_error err{};
    kt2n_voice_id v = 0;
    if (kt2n_voice_lookup(engine_, bundle_.default_voice.c_str(), &v, &err) == KT2N_OK) default_voice_ = v;
    pump_ = std::thread([this] { pump(); });
  }
  ~Kitten2() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_TEXT_SESSIONS | MM_CAP_CROSS_REQUEST_BATCHING |
                MM_CAP_SEEDED_DETERMINISM;
    if (!bundle_.voice_build_dir.empty() && std::strstr(kt2n_build_info(), KT2N_CAP_VOICE_CLONING))
      out->caps |= MM_CAP_VOICE_CLONING;
    out->sample_rate = kRate;
    if (stopped_) return;
    kt2n_stats st{};
    st.struct_size = sizeof(st);
    if (kt2n_stats_get(engine_, &st) == KT2N_OK) out->device_bytes = st.device_arena_bytes;
  }

  std::string stats_json() const override {
    if (stopped_) return "{}";
    size_t len = 0;
    if (kt2n_stats_json(engine_, nullptr, 0, &len) != KT2N_ERR_TOO_SMALL || len == 0) return "{}";
    std::string s(len, '\0');
    if (kt2n_stats_json(engine_, s.data(), s.size(), &len) != KT2N_OK) return "{}";
    s.resize(std::strlen(s.c_str()));
    return s;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.sampler.present & (MM_SAMPLER_HAS_REPETITION_PENALTY | MM_SAMPLER_HAS_CFG_SCALE))
      return Status::Error(MM_ERR_INVALID_REQUEST, "kitten2 has no repetition_penalty or cfg_scale",
                           (p.sampler.present & MM_SAMPLER_HAS_CFG_SCALE) ? "cfg_scale" : "repetition_penalty");
    if (p.marking == MM_MARKING_WATERMARK)
      return Status::Error(MM_ERR_UNSUPPORTED, "kitten2 has no watermark yet (CORE-43)", "marking");
    kt2n_request_params r{};
    r.struct_size = sizeof(r);
    r.flags = p.flags & uint32_t(KT2N_REQ_TIMELINE | KT2N_REQ_SEED | KT2N_REQ_NORMALIZE_OFF);
    r.text = p.text;
    r.text_len = p.text_len;
    r.voice = p.voice ? p.voice : default_voice_;
    r.request_id = p.request_id;
    r.seed = p.seed;
    r.sampler.present = p.sampler.present;
    r.sampler.mode = p.sampler.preset;
    r.sampler.temperature = p.sampler.temperature;
    r.sampler.top_p = p.sampler.top_p;
    r.sampler.min_p = p.sampler.min_p;
    r.sampler.top_k = p.sampler.top_k;
    r.sampler.max_new_tokens = p.sampler.max_new_tokens;
    r.speed = p.speed == 0.0 ? 1.0 : p.speed;
    r.format = p.format;
    r.output = p.output;
    r.speech_mode = p.speech_mode;
    r.deadline_ns = p.deadline_ns;
    r.user_data = h.id;
    r.control_json = p.control_json;
    kt2n_error err{};
    kt2n_request_id kid = 0;
    const int32_t rc = kt2n_submit(engine_, &r, &kid, &err);
    if (rc != KT2N_OK) return from_kt2n(rc, err, "kt2n_submit");
    remember(h.id, kid);
    return Status::Ok();
  }

  Status tts_session_open(const vc::RequestHandle& h, const mm_tts_session_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_session_params s{};
    s.struct_size = sizeof(s);
    s.flags = p.flags & uint32_t(KT2N_REQ_TIMELINE | KT2N_REQ_SEED | KT2N_REQ_NORMALIZE_OFF);
    s.voice = p.voice ? p.voice : default_voice_;
    s.request_id = p.request_id;
    s.seed = p.seed;
    s.sampler.present = p.sampler.present & 0x3Fu;
    s.sampler.mode = p.sampler.preset;
    s.sampler.temperature = p.sampler.temperature;
    s.sampler.top_p = p.sampler.top_p;
    s.sampler.min_p = p.sampler.min_p;
    s.sampler.top_k = p.sampler.top_k;
    s.sampler.max_new_tokens = p.sampler.max_new_tokens;
    s.speed = p.speed == 0.0 ? 1.0 : p.speed;
    s.format = p.format;
    s.speech_mode = p.speech_mode;
    s.deadline_ns = p.deadline_ns;
    s.user_data = h.id;
    kt2n_error err{};
    kt2n_session_id sid = 0;
    const int32_t rc = kt2n_session_open(engine_, &s, &sid, &err);
    if (rc != KT2N_OK) return from_kt2n(rc, err, "kt2n_session_open");
    remember(h.id, sid);
    return Status::Ok();
  }
  Status tts_session_append(uint64_t id, const char* text, size_t len) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_error err{};
    const int32_t rc = kt2n_session_text_append(engine_, kt2n_id(id), text, len, &err);
    return from_kt2n(rc, err, "kt2n_session_text_append");
  }
  Status tts_session_commit(uint64_t id) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_error err{};
    return from_kt2n(kt2n_session_commit(engine_, kt2n_id(id), &err), err, "kt2n_session_commit");
  }
  Status tts_session_done(uint64_t id) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_error err{};
    return from_kt2n(kt2n_session_done(engine_, kt2n_id(id), &err), err, "kt2n_session_done");
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_error err{};
    kt2n_voice_id v = 0;
    const int32_t rc = kt2n_voice_lookup(engine_, name, &v, &err);
    if (rc != KT2N_OK) return from_kt2n(rc, err, "kt2n_voice_lookup");
    *out = v;
    return Status::Ok();
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_voice_info info{};
    info.struct_size = sizeof(info);
    const int32_t rc = kt2n_voice_info_get(engine_, v, &info);
    if (rc != KT2N_OK) return Status::Error(rc, "kt2n_voice_info_get failed");
    out->kind = info.kind;
    std::snprintf(out->name, sizeof out->name, "%s", info.name);
    std::snprintf(out->language, sizeof out->language, "%s", info.language);
    out->refs = info.refs;
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    try {
      const auto voices = kt2n::cli::list_voices(bundle_.voices);
      std::string o = "[";
      for (size_t k = 0; k < voices.size(); ++k) {
        o += k ? "," : "";
        o += "{\"name\":" + vc::json::quote(voices[k].name) + ",\"language\":" + vc::json::quote(voices[k].language) +
             ",\"kind\":0,\"aliases\":[";
        for (size_t a = 0; a < voices[k].aliases.size(); ++a)
          o += (a ? "," : "") + vc::json::quote(voices[k].aliases[a]);
        o += "]}";
      }
      o += "]";
      *out = o;
      return Status::Ok();
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_INTERNAL, e.what());
    }
  }
  Status voice_prepare(uint64_t v) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_error err{};
    return from_kt2n(kt2n_voice_prepare(engine_, v, &err), err, "kt2n_voice_prepare");
  }
  Status voice_load(const void* artifact, size_t len, uint64_t* out) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_error err{};
    kt2n_voice_id v = 0;
    const int32_t rc = kt2n_voice_load(engine_, artifact, len, &v, &err);
    if (rc != KT2N_OK) return from_kt2n(rc, err, "kt2n_voice_load");
    *out = v;
    return Status::Ok();
  }
  Status voice_export(uint64_t v, void* buf, size_t cap, size_t* len) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    const int32_t rc = kt2n_voice_export(engine_, v, buf, cap, len);
    return rc == KT2N_OK ? Status::Ok() : Status::Error(rc, "kt2n_voice_export failed");
  }
  Status voice_evict(uint64_t v) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    const int32_t rc = kt2n_voice_evict(engine_, v);
    return rc == KT2N_OK ? Status::Ok() : Status::Error(rc, "kt2n_voice_evict failed");
  }
  Status voice_build(const vc::RequestHandle& h, const mm_voice_build_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    kt2n_voice_build_params b{};
    b.struct_size = sizeof(b);
    b.flags = p.flags;
    b.audio = p.audio;
    b.audio_len = p.audio_len;
    b.audio_format = p.audio_format;
    b.pcm = p.pcm;
    b.pcm_samples = p.pcm_samples;
    b.pcm_rate = p.pcm_rate;
    b.consent_speaker_dim = p.consent_speaker_dim;
    b.consent_speaker = p.consent_speaker;
    b.reference_transcript = p.reference_transcript;
    b.language = p.language;
    b.identity_key = p.identity_key;
    b.deadline_ns = p.deadline_ns;
    b.user_data = h.id;
    kt2n_error err{};
    kt2n_job_id job = 0;
    const int32_t rc = kt2n_voice_build(engine_, &b, &job, &err);
    if (rc != KT2N_OK) return from_kt2n(rc, err, "kt2n_voice_build");
    remember(h.id, job);
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    if (stopped_) return Status::Ok();  // shutdown delivers the terminal events
    const uint64_t kid = kt2n_id(id);
    if (!kid) return Status::Ok();
    const int32_t rc = kt2n_cancel(engine_, kid, reason);
    return (rc == KT2N_OK || rc == KT2N_ERR_INVALID_HANDLE) ? Status::Ok() : Status::Error(rc, "kt2n_cancel failed");
  }
  void release(uint64_t id) override {
    std::lock_guard<std::mutex> lk(mu_);
    ids_.erase(id);
  }

  void share_device(bool shared) override {
    std::lock_guard<std::mutex> lk(share_mu_);
    if (engine_) kt2n_engine_share_device(engine_, shared);
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = 64;
    out->n_buckets = int32_t(sizeof(kBuckets) / sizeof(kBuckets[0]));
    for (int32_t k = 0; k < out->n_buckets; ++k) out->buckets[k] = kBuckets[k];
    out->run_ahead = 2;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
    out->max_queue = 0;
    (void)max_streams_;
    return Status::Ok();
  }

  void shutdown() override {
    if (stopped_.exchange(true)) return;
    // Cancel what is live, let the pump forward the terminal events (bounded), then stop it and destroy kt2n.
    std::vector<uint64_t> live;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : ids_) live.push_back(kv.second);
    }
    for (uint64_t kid : live) (void)kt2n_cancel(engine_, kid, KT2N_CANCEL_SHUTDOWN);
    for (int i = 0; i < 500 && open_count_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    stop_pump_ = true;
    if (pump_.joinable()) pump_.join();
    if (engine_) kt2n_engine_share_device(engine_, 0);  // ends a share_device call that still waits
    {
      std::lock_guard<std::mutex> lk(share_mu_);
      kt2n_engine_destroy(engine_);
      engine_ = nullptr;
    }
    // Every request ends with exactly one DONE (vc/model.h): anything kt2n did not finish in time ends here.
    std::vector<uint64_t> orphans;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : ids_) orphans.push_back(kv.first);
      ids_.clear();
      open_count_ = 0;
    }
    for (uint64_t pub : orphans) {
      EventRecord r;
      r.kind = MM_EVENT_DONE;
      r.status = MM_ERR_CANCELLED;
      vc::fill_error(Status::Error(MM_ERR_CANCELLED, "model unloaded"), &r.error);
      r.has_error = true;
      sink_->publish(pub, std::move(r));
    }
  }

 private:
  std::mutex share_mu_;  // share_device against shutdown
  void remember(uint64_t pub, uint64_t kid) {
    std::lock_guard<std::mutex> lk(mu_);
    if (finished_.erase(pub)) return;  // already finished before submit returned
    ids_[pub] = kid;
    open_count_++;
  }
  uint64_t kt2n_id(uint64_t pub) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ids_.find(pub);
    return it == ids_.end() ? 0 : it->second;
  }
  void forget(uint64_t pub) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ids_.erase(pub)) open_count_--;
    else finished_.insert({pub, true});
  }

  void pump() {
    kt2n_event evs[64];
    while (!stop_pump_.load()) {
      int32_t n = 0;
      if (kt2n_poll(engine_, evs, 64, 20, &n) != KT2N_OK) n = 0;
      for (int32_t i = 0; i < n; ++i) forward(evs[i]);
      if (n > 0) kt2n_events_release(engine_, evs, n);
      for (int32_t i = 0; i < n; ++i)
        if (evs[i].kind == KT2N_EVENT_DONE || evs[i].kind == KT2N_EVENT_VOICE_BUILT) {
          (void)kt2n_release(engine_, evs[i].id);
          forget(evs[i].user_data);
        }
    }
  }

  void forward(const kt2n_event& e) {
    EventRecord r;
    r.kind = e.kind;
    r.status = e.status;
    r.at_ns = e.at_ns;
    r.segment_index = e.segment_index;
    r.phrase_index = e.phrase_index;
    switch (e.kind) {
      case KT2N_EVENT_AUDIO:
        if (e.data && e.data_len) r.data.assign(e.data, e.data + e.data_len);
        r.sample_begin = e.sample_begin;
        r.samples = e.samples;
        r.chunk_index = e.engine_chunk_index;
        r.is_final = e.is_final_chunk;
        r.sample_rate = kRate;
        break;
      case KT2N_EVENT_TIMELINE:
      case KT2N_EVENT_METRICS:
      case KT2N_EVENT_HEADERS:
        if (e.name) r.owned_name = e.name;
        if (e.fields_json) r.fields_json = e.fields_json;
        break;
      case KT2N_EVENT_VOICE_BUILT:
        r.voice = e.voice;
        break;
      default:
        break;
    }
    if (e.error) {
      std::memcpy(&r.error, e.error, sizeof(mm_error));
      r.has_error = true;
    }
    sink_->publish(e.user_data, std::move(r));
  }

  vc::EventSink* sink_;
  kt2n_engine* engine_;
  kt2n::cli::Bundle bundle_;
  int32_t max_streams_;
  kt2n_voice_id default_voice_ = 0;
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, uint64_t> ids_;  // public id -> kt2n id
  std::map<uint64_t, bool> finished_;           // finished before remember() ran
  std::atomic<int64_t> open_count_{0};
  std::atomic<bool> stop_pump_{false}, stopped_{false};
  std::thread pump_;
};

class Kitten2Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "kitten2"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_TEXT_SESSIONS; }
#if defined(MM_KITTEN2_GGML)
  bool supports_metal() const override { return true; }
#endif

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
#if defined(MM_KITTEN2_GGML)
    const bool cpu = ctx.device_kind == MM_DEVICE_CPU;
    if (!cpu && ctx.device_kind != MM_DEVICE_METAL)
      return Status::Error(MM_ERR_UNSUPPORTED, "this kitten2 build runs on the CPU or Metal");
#else
    const bool cpu = false;
    if (ctx.device_kind != MM_DEVICE_CUDA && ctx.device_kind != MM_DEVICE_HIP)
      return Status::Error(MM_ERR_UNSUPPORTED, "this kitten2 build runs on CUDA or HIP devices");
#endif
    if (!ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "kitten2 needs desc.pack = a prepared bundle directory", "pack");
    vc::json::Value opt;
    std::string perr;
    if (!vc::json::parse(ctx.options_json, &opt, &perr))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
    const int32_t max_streams = int32_t(opt.number_or("max_streams", 1));
    const std::string profile = opt.string_or("memory_profile", "auto");
    const std::string cache = opt.string_or("voice_cache", "lru");
    const int32_t cache_voices = int32_t(opt.number_or("voice_cache_voices", 0));
    const bool inference_only = opt.bool_or("inference_only", true);
    const bool verify = opt.bool_or("verify_sha256", true);

    kt2n::cli::Bundle bundle;
    try {
      kt2n::cli::BundleCheck needs;
      needs.cloning = inference_only ? kt2n::cli::CloningCheck::kSkip : kt2n::cli::CloningCheck::kIfPresent;
      needs.verify_sha256 = verify;
      needs.defer_sha256 = verify;  // sizes now; hashes in background threads while the engine starts (as the CLI)
      bundle = kt2n::cli::load_bundle(ctx.desc->pack, needs);
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_INTEGRITY, std::string("kitten2 bundle: ") + e.what(), "pack");
    }

    kt2n_engine_config c{};
    c.struct_size = sizeof(c);
    c.abi_version = KT2N_ABI_VERSION;
    c.flags = inference_only ? KT2N_CFG_INFERENCE_ONLY : 0;
    if (ctx.engine_flags & MM_CFG_TIMELINE_ALLOWED) c.flags |= KT2N_CFG_TIMELINE_ALLOWED;
    if (ctx.engine_flags & MM_CFG_NO_GRAPHS) c.flags |= KT2N_CFG_NO_GRAPHS;
    if (ctx.engine_flags & MM_CFG_SPIN_KEEPWARM) c.flags |= KT2N_CFG_SPIN_KEEPWARM;
    c.device = cpu ? -1 : ctx.device;
    c.max_streams = max_streams;
    c.burst_streams = int32_t(opt.number_or("burst_streams", 0));
    c.lm_file = bundle.model.c_str();
    c.s3gen_file = bundle.decoder.c_str();
    c.voices_file = bundle.voices.c_str();
    c.tokenizer_json = bundle.tokenizer.c_str();
    c.text_data_dir = bundle.text_data.c_str();
    if (!inference_only && !bundle.voice_build_dir.empty()) c.voice_build_dir = bundle.voice_build_dir.c_str();
    c.threads_text = int32_t(opt.number_or("threads_text", 0));
    c.threads_compute = int32_t(opt.number_or("threads", 0));
    c.voice_cache_mode = cache == "all" ? KT2N_VOICE_CACHE_ALL : cache == "none" ? KT2N_VOICE_CACHE_NONE
                                                                                 : KT2N_VOICE_CACHE_LRU;
    c.voice_cache_max_voices = cache == "lru" && cache_voices == 0 ? std::max(1, max_streams) : cache_voices;
    c.memory_profile = profile == "low" ? KT2N_MEMORY_PROFILE_LOW
                       : profile == "default" ? KT2N_MEMORY_PROFILE_DEFAULT
                                              : KT2N_MEMORY_PROFILE_AUTO;
    std::string hash_error;
    std::thread hasher([&bundle, &hash_error] {
      try {
        kt2n::cli::verify_bundle_hashes(bundle, 2);
      } catch (const std::exception& e) {
        hash_error = e.what();
      } catch (...) {
        hash_error = "bundle hash check failed";
      }
    });
    kt2n_engine* engine = nullptr;
    kt2n_error err{};
    const int32_t rc = kt2n_engine_create(&c, &engine, &err);
    hasher.join();
    if (!hash_error.empty()) {  // a damaged file wins over an engine error it may have caused
      if (engine) kt2n_engine_destroy(engine);
      return Status::Error(MM_ERR_INTEGRITY, "kitten2 bundle: " + hash_error, "pack");
    }
    if (rc != KT2N_OK) return from_kt2n(rc, err, "kt2n_engine_create");
    *out = std::make_unique<Kitten2>(ctx.sink, engine, std::move(bundle), max_streams);
    return Status::Ok();
  }
};

}  // namespace

MM_DECLARE_PLUGINS(kitten2) {
  static Kitten2Plugin plugin;
  registry.add(&plugin);
}
