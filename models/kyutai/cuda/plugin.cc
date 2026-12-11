// kyutai: Kyutai TTS 1.6B (kyutai/tts-1.6b-en_fr) on the native CUDA engine (models/kyutai/cuda), bf16 X tier.
// Self-driven plugin (implementation ArStage is a design): the engine thread batches every request of this model across
// row buckets with CUDA graphs and publishes one AUDIO event per Mimi frame (80 ms, s16le) and a terminal DONE.
//
// desc.pack = a pack directory written by models/kyutai/tools/make_pack.py.
// options_json: {"max_rows": 64, "buckets": [1,2,4,8,16,32,64], "lead_policy": true, "lead_max_k": 4,
//                "lead_rtf_cap": 0.7, "lead_slack_s": 0.4, "overlap_mimi": true, "max_queue": 1024,
//                "kv_pages": 0 (dense) | N (paged K/V pool; 128 = the production config for 64 rows), "kv_admit_pages": 2,
//                "gemv": true, "cross_splitk": true}
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../../../core/src/registry/json_lite.h"
#include "engine.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace {

using vc::EventRecord;
using vc::Status;

EventRecord done_event(int32_t status, const std::string& message) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    vc::fill_error(Status::Error(status, message), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

class KyutaiInstance;

struct Req : kyutai::RequestSink {
  uint64_t id = 0;
  int32_t format = MM_FORMAT_PCM;
  int32_t rate = 24000;
  bool metrics = false;
  std::atomic<bool> cancelled{false};
  vc::EventSink* sink = nullptr;
  KyutaiInstance* owner = nullptr;
  int32_t chunk = 0;
  bool on_audio(const int16_t* pcm, int samples, int64_t begin) override {
    if (cancelled.load()) return false;
    EventRecord r;
    r.kind = MM_EVENT_AUDIO;
    if (format == MM_FORMAT_F32) {
      r.data.resize((size_t)samples * 4);
      float* f = (float*)r.data.data();
      for (int i = 0; i < samples; ++i) f[i] = pcm[i] / 32768.f;
    } else {
      r.data.assign((const uint8_t*)pcm, (const uint8_t*)pcm + (size_t)samples * 2);
    }
    r.sample_begin = begin;
    r.samples = samples;
    r.chunk_index = chunk++;
    r.is_final = 0;
    r.sample_rate = rate;
    sink->publish(id, std::move(r));
    return true;
  }
  void on_done(int status, const std::string& message, int64_t samples, const std::string& stats) override;
};

class KyutaiInstance final : public vc::ModelInstance {
 public:
  KyutaiInstance(vc::EventSink* sink, std::unique_ptr<kyutai::Engine> eng) : sink_(sink), eng_(std::move(eng)) {
    eng_->start();
  }
  ~KyutaiInstance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING;
    out->sample_rate = eng_->info().sample_rate;
    out->device_bytes = eng_->info().device_bytes;
  }
  std::string stats_json() const override { return eng_->stats_json(); }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "kyutai emits pcm or f32 (the server encodes)",
                           "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
    if (p.text_len > 100000) return Status::Error(MM_ERR_INVALID_INPUT, "input is longer than 100000 bytes", "input");
    if (p.marking) return Status::Error(MM_ERR_UNSUPPORTED, "kyutai has no watermark", "marking");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai has no request controls", "control_json");
    if (p.speed != 0 && p.speed != 1.0) return Status::Error(MM_ERR_UNSUPPORTED, "kyutai has no speed control", "speed");
    const mm_sampler& sp = p.sampler;
    if (sp.present && ((sp.temperature != 0 && sp.temperature != 0.6) || sp.top_k != 0 ||
                       (sp.top_p != 0 && sp.top_p != 1.0) || sp.min_p != 0 ||
                       (sp.repetition_penalty != 0 && sp.repetition_penalty != 1.0) ||
                       (sp.cfg_scale != 0 && sp.cfg_scale != 2.0)))
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai serves the fixed recipe (temp 0.6, top-k 25/250, cfg 2.0)",
                           "sampler");
    int voice = -1;
    if (p.voice != MM_INVALID_ID) {
      if (p.voice > eng_->info().voices.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
      voice = (int)p.voice - 1;
    }
    auto req = std::make_shared<Req>();
    req->id = h.id;
    req->format = p.format;
    req->rate = eng_->info().sample_rate;
    req->metrics = (p.flags & MM_REQ_METRICS) != 0;
    req->sink = sink_;
    req->owner = this;
    kyutai::SubmitParams sp2;
    sp2.text.assign(p.text, p.text_len);
    sp2.voice = voice;
    sp2.has_seed = (p.flags & MM_REQ_SEED) != 0;
    sp2.seed = p.seed;
    {
      std::lock_guard<std::mutex> lk(mu_);
      reqs_[h.id] = req;
    }
    std::string err;
    int code = 0;
    const uint64_t rid = eng_->submit(sp2, req, &err, &code);
    if (!rid) {
      std::lock_guard<std::mutex> lk(mu_);
      reqs_.erase(h.id);
      if (code == 429) return Status::Error(MM_ERR_OVERLOADED, err);
      if (code == 503) return Status::Error(MM_ERR_NOT_READY, err);
      if (code == 505) return Status::Error(MM_ERR_DEVICE_LOST, err);
      return Status::Error(MM_ERR_INVALID_INPUT, err, "input");
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      rid_[h.id] = rid;
    }
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    const auto& v = eng_->info().voices;
    for (size_t i = 0; i < v.size(); ++i) {
      // full id, or the file name without the directory and extension
      std::string short_name = v[i];
      if (auto s = short_name.rfind('/'); s != std::string::npos) short_name = short_name.substr(s + 1);
      if (auto d = short_name.find('.'); d != std::string::npos) short_name = short_name.substr(0, d);
      if (v[i] == name || short_name == name || (std::strcmp(name, "default") == 0 && (int)i == eng_->info().default_voice)) {
        *out = i + 1;
        return Status::Ok();
      }
    }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    const auto& vs = eng_->info().voices;
    if (v < 1 || v > vs.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", vs[v - 1].c_str());
    std::snprintf(out->language, sizeof out->language, "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string s = "[";
    const auto& vs = eng_->info().voices;
    for (size_t i = 0; i < vs.size(); ++i)
      s += (i ? "," : "") + std::string("{\"name\":") + vc::json::quote(vs[i]) + ",\"language\":\"en\",\"kind\":0}";
    *out = s + "]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<Req> r;
    uint64_t rid = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = reqs_.find(id);
      if (it == reqs_.end()) return Status::Ok();
      r = it->second;
      auto jt = rid_.find(id);
      if (jt != rid_.end()) rid = jt->second;
    }
    r->cancelled = true;
    if (rid) eng_->cancel(rid);
    return Status::Ok();
  }

  void shutdown() override {
    if (stopped_.exchange(true)) return;
    eng_->stop();  // every active / queued request gets its DONE
  }

  void forget(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    reqs_.erase(id);
    rid_.erase(id);
  }

 private:
  vc::EventSink* sink_;
  std::unique_ptr<kyutai::Engine> eng_;
  std::atomic<bool> stopped_{false};
  std::mutex mu_;
  std::unordered_map<uint64_t, std::shared_ptr<Req>> reqs_;
  std::unordered_map<uint64_t, uint64_t> rid_;
};

void Req::on_done(int status, const std::string& message, int64_t, const std::string& stats) {
  int32_t vs = MM_OK;
  if (status == 499 || cancelled.load()) vs = MM_ERR_CANCELLED;
  else if (status == 503) vs = MM_ERR_NOT_READY;
  else if (status == 505) vs = MM_ERR_DEVICE_LOST;
  else if (status != 0) vs = MM_ERR_INTERNAL;
  if (metrics) {
    EventRecord m;
    m.kind = MM_EVENT_METRICS;
    m.name = "kyutai";
    m.fields_json = stats;
    sink->publish(id, std::move(m));
  }
  sink->publish(id, done_event(vs, message.empty() ? "failed" : message));
  if (owner) owner->forget(id);
}

class KyutaiPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "kyutai"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING; }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (ctx.device_kind != MM_DEVICE_CUDA) return Status::Error(MM_ERR_UNSUPPORTED, "kyutai runs on CUDA devices");
    if (!ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "kyutai needs desc.pack = a pack directory", "pack");
    vc::json::Value opt;
    std::string perr;
    if (!vc::json::parse(ctx.options_json, &opt, &perr))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
    kyutai::EngineOptions o;
    o.pack_dir = ctx.desc->pack;
    o.device = ctx.device;
    o.max_rows = int(opt.number_or("max_rows", 64));
    o.lead_policy = opt.bool_or("lead_policy", true);
    o.overlap_mimi = opt.bool_or("overlap_mimi", true);
    o.max_queue = int(opt.number_or("max_queue", 1024));
    o.graphs = opt.bool_or("graphs", true);
    o.gemv = opt.bool_or("gemv", true);
    o.max_steps = int(opt.number_or("max_steps", o.max_steps));
    o.kv_pages = int(opt.number_or("kv_pages", 0));
    o.kv_admit_pages = int(opt.number_or("kv_admit_pages", 2));
    o.cross_splitk = opt.bool_or("cross_splitk", true);
    o.lead_max_k = int(opt.number_or("lead_max_k", o.lead_max_k));
    o.lead_rtf_cap = opt.number_or("lead_rtf_cap", o.lead_rtf_cap);
    o.lead_slack_s = opt.number_or("lead_slack_s", o.lead_slack_s);
    o.lead_rowmap = opt.bool_or("lead_rowmap", o.lead_rowmap);
    o.lead_latency = opt.bool_or("lead_latency", o.lead_latency);
    o.lead_latency_max_k = int(opt.number_or("lead_latency_max_k", o.lead_latency_max_k));
    o.lead_latency_max_rows = int(opt.number_or("lead_latency_max_rows", o.lead_latency_max_rows));
    if (const vc::json::Value* b = opt.get("buckets"); b && b->is_array()) {
      o.buckets.clear();
      for (auto& x : b->arr) o.buckets.push_back(int(x.num));
    }
    std::string err;
    auto eng = kyutai::Engine::create(o, &err);
    if (!eng) return Status::Error(MM_ERR_INTEGRITY, "kyutai pack: " + err, "pack");
    *out = std::make_unique<KyutaiInstance>(ctx.sink, std::move(eng));
    return Status::Ok();
  }
};

}  // namespace

MM_DECLARE_PLUGINS(kyutai) {
  static KyutaiPlugin plugin;
  registry.add(&plugin);
}
