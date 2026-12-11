// chatterbox-turbo, vc-cuda backend (models/turbo/cuda; X tier fp32): Chatterbox Turbo on the
// native Turbo CUDA engine (engine.h). Buffered model: one AUDIO event with the whole utterance, then DONE.
// Loaded through the shared models/turbo/plugin.cc (vc::turbo::load_cuda).
//
// Load: desc.pack = the prepared pack directory (turbo-x-f32.safetensors + tokenizer/). options_json keys
// (all optional): max_slots, max_rows, kv_gib, render_batch, max_queue, watermark (bool), graphs (bool),
// t3_q8 (bool, GGUF packs: keep the T3 layer weights in Q8_0 on the device; same output bits, default on).
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <unordered_map>

#include "backend.h"
#include "engine.h"
#include "vc/model.h"

namespace {

using vc::EventRecord;
using vc::Status;

constexpr int kRate = 24000;

std::string wav_header(uint32_t samples) {
  std::string h(44, '\0');
  auto put32 = [&](int off, uint32_t v) { std::memcpy(&h[off], &v, 4); };
  auto put16 = [&](int off, uint16_t v) { std::memcpy(&h[off], &v, 2); };
  std::memcpy(&h[0], "RIFF", 4);
  put32(4, 36 + samples * 2);
  std::memcpy(&h[8], "WAVE", 4);
  std::memcpy(&h[12], "fmt ", 4);
  put32(16, 16);
  put16(20, 1);
  put16(22, 1);
  put32(24, kRate);
  put32(28, kRate * 2);
  put16(32, 2);
  put16(34, 16);
  std::memcpy(&h[36], "data", 4);
  put32(40, samples * 2);
  return h;
}

class TurboInstance final : public vc::ModelInstance {
 public:
  TurboInstance(vc::EventSink* sink, std::unique_ptr<turbo::Engine> eng, bool watermark, bool lab, bool invariant)
      : sink_(sink), eng_(std::move(eng)), watermark_(watermark), lab_(lab), invariant_(invariant) {}
  ~TurboInstance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    // render_batch 1: every request renders alone (fixed GEMM shapes per request), T3 rows are batch-invariant by
    // construction (fixed split-K per weight shape) -> the same seed gives the same bytes at any concurrency.
    out->caps = MM_CAP_TTS | MM_CAP_CROSS_REQUEST_BATCHING | (watermark_ ? MM_CAP_MARKING : 0u) |
                (invariant_ ? (MM_CAP_BATCH_INVARIANT | MM_CAP_SEEDED_DETERMINISM) : 0u);
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->backend, sizeof out->backend, "vck-cuda");
    out->device_bytes = eng_ ? eng_->device_bytes() : 0;
  }
  std::string stats_json() const override { return eng_ ? eng_->stats_json() : "{}"; }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_ || !eng_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.voice > 1) return Status::Error(MM_ERR_INVALID_VOICE, "chatterbox-turbo serves its built-in voice only", "voice");
    if (p.language && *p.language && std::strncmp(p.language, "en", 2) != 0)
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "chatterbox-turbo speaks English", "language");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_WAV && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "chatterbox-turbo encodes pcm, wav and f32",
                           "response_format");
    if (p.speed != 0.0 && p.speed != 1.0)
      return Status::Error(MM_ERR_UNSUPPORTED, "speed is not supported by chatterbox-turbo", "speed");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "chatterbox-turbo has no request controls", "control");
    const mm_sampler& sp = p.sampler;
    if (sp.present & (MM_SAMPLER_HAS_PRESET | MM_SAMPLER_HAS_CFG_SCALE))
      return Status::Error(MM_ERR_INVALID_REQUEST, "chatterbox-turbo has no preset or cfg_scale", "sampler");
    if ((sp.present & MM_SAMPLER_HAS_MIN_P) && sp.min_p != 0.0)
      return Status::Error(MM_ERR_INVALID_REQUEST, "chatterbox-turbo ignores min_p upstream; send 0", "min_p");
    if ((sp.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) && sp.max_new_tokens != 1001)
      return Status::Error(MM_ERR_INVALID_REQUEST, "the T3 cap is the fixed upstream 1001 tokens", "max_tokens");
    turbo::Sampling s;
    if (sp.present & MM_SAMPLER_HAS_TEMPERATURE) s.temperature = (float)sp.temperature;
    if (sp.present & MM_SAMPLER_HAS_TOP_P) s.top_p = (float)sp.top_p;
    if (sp.present & MM_SAMPLER_HAS_TOP_K) s.top_k = (int)sp.top_k;
    if (sp.present & MM_SAMPLER_HAS_REPETITION_PENALTY) s.repetition_penalty = (float)sp.repetition_penalty;
    if (p.flags & MM_REQ_SEED) s.seed = p.seed;
    else s.seed = rng_seed();
    s.watermark = watermark_ && p.marking != MM_MARKING_NONE;
    const std::string text(p.text ? p.text : "", p.text_len);
    const uint64_t pub = h.id;
    const int32_t fmt = p.format;
    const bool metrics = (p.flags & MM_REQ_METRICS) != 0;
    std::string err;
    const int rc = eng_->submit(pub, text, s,
                                [this, fmt, metrics](uint64_t id, turbo::Result&& r) { complete(id, fmt, metrics, r); },
                                &err);
    if (rc != 0) return Status::Error(rc, err, rc == MM_ERR_REQUEST_TOO_LARGE ? "input" : "");
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (!name || !*name || std::strcmp(name, "default") == 0) {
      *out = 1;
      return Status::Ok();
    }
    return Status::Error(MM_ERR_VOICE_NOT_FOUND, "chatterbox-turbo has one built-in voice: default", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v > 1) return Status::Error(MM_ERR_VOICE_NOT_FOUND, "unknown voice", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "default");
    std::snprintf(out->language, sizeof out->language, "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = R"([{"name":"default","language":"en","kind":0}])";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    if (eng_) eng_->cancel(id);
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    const uint32_t sz = out->struct_size;
    *out = mm_batch_policy{};
    out->struct_size = sz;
    out->max_rows = 32;
    out->run_ahead = 1;
    out->priority_class = MM_PRIORITY_STANDARD;
    return Status::Ok();
  }

  void shutdown() override {
    if (stopped_.exchange(true)) return;
    eng_.reset();  // cancels everything still queued (each request gets its DONE)
  }

 private:
  uint64_t rng_seed() {
    std::lock_guard<std::mutex> lk(rmu_);
    return rng_();
  }

  void complete(uint64_t id, int32_t fmt, bool metrics, turbo::Result& r) {
    if (r.status == 0) {
      EventRecord a;
      a.kind = MM_EVENT_AUDIO;
      a.sample_begin = 0;
      a.samples = (int32_t)r.pcm.size();
      a.chunk_index = 0;
      a.is_final = 1;
      a.sample_rate = kRate;
      if (fmt == MM_FORMAT_F32) {
        a.data.resize(r.wav.size() * 4);
        std::memcpy(a.data.data(), r.wav.data(), a.data.size());
      } else {
        std::string head = fmt == MM_FORMAT_WAV ? wav_header((uint32_t)r.pcm.size()) : std::string();
        a.data.resize(head.size() + r.pcm.size() * 2);
        std::memcpy(a.data.data(), head.data(), head.size());
        std::memcpy(a.data.data() + head.size(), r.pcm.data(), r.pcm.size() * 2);
      }
      sink_->publish(id, std::move(a));
      if (metrics) {
        EventRecord m;
        m.kind = MM_EVENT_METRICS;
        m.name = "turbo";
        nlohmann::json j{{"text_tokens", r.n_text_tokens},       {"speech_tokens", r.n_speech_tokens},
                         {"admit_ms", r.t_admit_ms},             {"t3_done_ms", r.t_decode_done_ms},
                         {"render_done_ms", r.t_render_done_ms}, {"post_done_ms", r.t_post_done_ms}};
        m.fields_json = j.dump();
        sink_->publish(id, std::move(m));
      }
    }
    EventRecord d;
    d.kind = MM_EVENT_DONE;
    d.status = r.status;
    if (r.status != 0) {
      vc::fill_error(Status::Error(r.status, r.error), &d.error);
      d.has_error = true;
    }
    sink_->publish(id, std::move(d));
  }

  vc::EventSink* sink_;
  std::unique_ptr<turbo::Engine> eng_;
  bool watermark_, lab_, invariant_;
  std::atomic<bool> stopped_{false};
  std::mutex rmu_;
  std::mt19937_64 rng_{(uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()};
};

Status load_cuda_impl(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
    if (ctx.device_kind != MM_DEVICE_CUDA)
      return Status::Error(MM_ERR_UNSUPPORTED, "the chatterbox-turbo vck-cuda backend runs on CUDA devices only");
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "chatterbox-turbo needs desc.pack = the prepared pack directory",
                           "pack");
    turbo::EngineConfig cfg;
    cfg.pack_dir = ctx.desc->pack;
    cfg.device = ctx.device;
    try {
      auto j = nlohmann::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json);
      for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string& k = it.key();
        if (k == "max_slots") cfg.max_slots = it.value().get<int>();
        else if (k == "max_rows") cfg.max_rows = it.value().get<int>();
        else if (k == "kv_gib") cfg.kv_gib = it.value().get<double>();
        else if (k == "render_batch") cfg.render_batch = it.value().get<int>();
        else if (k == "render_min") cfg.render_min = it.value().get<int>();
        else if (k == "render_wait_ms") cfg.render_wait_ms = it.value().get<int>();
        else if (k == "max_queue") cfg.max_queue = it.value().get<int>();
        else if (k == "watermark") cfg.watermark = it.value().get<bool>();
        else if (k == "graphs") cfg.graphs = it.value().get<bool>();
        else if (k == "t3_cublas") cfg.t3_cublas = it.value().get<int>();
        else if (k == "t3_q8") cfg.t3_q8 = it.value().get<bool>();
        else return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown option " + k, "options_json");
      }
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("options_json: ") + e.what(), "options_json");
    }
    if (!cfg.watermark && !(ctx.engine_flags & MM_CFG_LAB))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "watermark off is a lab-only setting", "options_json");
    try {
      auto eng = std::make_unique<turbo::Engine>(cfg);
      *out = std::make_unique<TurboInstance>(ctx.sink, std::move(eng), cfg.watermark,
                                             (ctx.engine_flags & MM_CFG_LAB) != 0,
                                             cfg.render_batch == 1 && cfg.t3_cublas == 0);
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_INTEGRITY, std::string("chatterbox-turbo load: ") + e.what(), "pack");
    }
    return Status::Ok();
  }

}  // namespace

namespace vc::turbo {
Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) { return load_cuda_impl(ctx, out); }
}  // namespace vc::turbo
