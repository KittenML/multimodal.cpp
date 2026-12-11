// models/kyutai/hip/kyutai_hip_plugin.cc: the HIP backend of the "kyutai-tts" plugin (lanes.json backend "vck-hip",
// lane amd-rx7900xtx). A self-driven model: the native engine (kyutai_engine.hip) owns its step loop; this file maps
// multimodal.h requests and events onto it. No Python anywhere in the serving path.
//
// Options (mm_model_desc.options_json, each optional): {"max_rows": 64, "use_graphs": true, "max_steps": 3000,
// "voices": "*"}; mm_model_desc.pack = the pack directory written by tools/export_pack.py.
// Request contract (fail closed, never served under a different policy): formats pcm / f32; the fixed sampling
// recipe of the registered reference (temperature 0.6, top-k 250 audio / 25 text, cfg 2.0 distilled), so any sampler
// override that differs is MM_ERR_UNSUPPORTED; control_json must be empty or "{}".
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "backend.h"
#include "hip/kjson.h"
#include "hip/kyutai_engine.h"
#include "vc/registry.h"

namespace vc::kyutai {
namespace {

constexpr int kRate = 24000;
constexpr int kFrame = 1920;

struct Job {
  uint64_t pub = 0;   // public request id
  uint64_t rid = 0;   // engine request id
  int32_t format = MM_FORMAT_PCM;
  int32_t output = MM_OUTPUT_STREAM;
  int64_t samples = 0;
  int32_t chunk = 0;
  bool cancel_requested = false;
  std::vector<uint8_t> complete;  // MM_OUTPUT_COMPLETE: the whole file, published once
};

class KyutaiHip;

struct CbCtx {
  KyutaiHip* self;
  std::shared_ptr<Job> job;
};

class KyutaiHip final : public ModelInstance {
 public:
  KyutaiHip(EventSink* sink) : sink_(sink) {}
  ~KyutaiHip() override { shutdown(); }

  Status init(const LoadContext& ctx) {
    kjson::Value o;
    try {
      o = kjson::parse(ctx.options_json.empty() ? std::string("{}") : ctx.options_json);
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("options_json: ") + e.what(), "options_json");
    }
    if (o.type != kjson::Value::OBJ) return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json must be an object");
    kyh_options opt{};
    opt.use_graphs = 1;
    std::string voices = "*";
    for (const auto& kv : o.obj) {
      if (kv.first == "max_rows") opt.max_rows = (int)kv.second.as_int();
      else if (kv.first == "use_graphs") opt.use_graphs = kv.second.as_bool() ? 1 : 0;
      else if (kv.first == "max_steps") opt.max_steps = (int)kv.second.as_int();
      else if (kv.first == "voices") voices = kv.second.as_str();
      else return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts: unknown option '" + kv.first + "'", "options_json");
    }
    opt.device = ctx.device;
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "kyutai-tts needs the pack directory (mm_model_desc.pack)", "pack");
    char err[512] = {0};
    if (!kyh_check_device(opt.device, err, sizeof err)) return Status::Error(MM_ERR_UNSUPPORTED, err, "device");
    eng_ = kyh_create(ctx.desc->pack, voices.c_str(), &opt, err, sizeof err);
    if (!eng_) return Status::Error(MM_ERR_INTEGRITY, std::string("kyutai-tts load failed: ") + err, "pack");
    char info[4096];
    kyh_info(eng_, info, sizeof info);
    try {
      const kjson::Value j = kjson::parse(info);
      for (const auto& v : j.at("voices").arr) voices_.push_back(v.as_str());
      revision_ = j.at("revision").as_str();
      max_rows_ = (int)j.at("max_rows").as_int();
      device_bytes_ = (uint64_t)j.at("device_bytes").as_num();
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_INTEGRITY, std::string("kyutai-tts info: ") + e.what());
    }
    lane_ = ctx.lane;
    mode_ = ctx.mode;
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT |
                MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->revision, sizeof out->revision, "%s", revision_.c_str());
    std::snprintf(out->backend, sizeof out->backend, "vck-hip");
    out->device_bytes = device_bytes_;
  }

  std::string stats_json() const override {
    if (!eng_) return "{}";
    char buf[4096];
    kyh_stats(eng_, buf, sizeof buf);
    return buf;
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (!eng_) return Status::Error(MM_ERR_NOT_READY, "kyutai-tts is not loaded");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "kyutai-tts emits pcm or f32", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
    if (p.speed != 0.0 && std::fabs(p.speed - 1.0) > 1e-9)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts does not support speed", "speed");
    const mm_sampler& s = p.sampler;
    if ((s.present & MM_SAMPLER_HAS_TEMPERATURE) && std::fabs(s.temperature - 0.6) > 1e-9)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts serves the registered recipe (temperature 0.6)",
                           "temperature");
    if ((s.present & MM_SAMPLER_HAS_TOP_K) && s.top_k != 250)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts serves the registered recipe (top_k 250)", "top_k");
    if ((s.present & MM_SAMPLER_HAS_CFG_SCALE) && std::fabs(s.cfg_scale - 2.0) > 1e-9)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts serves the registered recipe (cfg 2.0)", "cfg_scale");
    if (s.present & ~(MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_K | MM_SAMPLER_HAS_CFG_SCALE))
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts: unsupported sampler field", "sampler");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai-tts has no request controls", "control");
    const char* voice = nullptr;
    if (p.voice != MM_INVALID_ID) {
      if (p.voice < 1 || p.voice > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
      voice = voices_[p.voice - 1].c_str();
    }
    auto job = std::make_shared<Job>();
    job->pub = h.id;
    job->format = p.format;
    job->output = p.output;
    auto* ctx = new CbCtx{this, job};
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_[h.id] = job;
    }
    char err[256] = {0};
    const uint64_t rid = kyh_submit_voice(eng_, p.text, p.text_len, voice, (p.flags & MM_REQ_SEED) ? 1 : 0, p.seed,
                                          &KyutaiHip::on_event, ctx, err, sizeof err);
    if (rid == 0) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_.erase(h.id);
      }
      delete ctx;
      return Status::Error(MM_ERR_INVALID_INPUT, std::string("kyutai-tts: ") + err, "input");
    }
    bool cancel_now = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      job->rid = rid;
      cancel_now = job->cancel_requested;
    }
    if (cancel_now) kyh_cancel(eng_, rid);
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    for (size_t i = 0; i < voices_.size(); i++)
      if (voices_[i] == name) {
        *out = i + 1;
        return Status::Ok();
      }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > voices_.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", voices_[v - 1].c_str());
    std::snprintf(out->language, sizeof out->language, "en");
    out->kind = 0;
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string s = "[";
    for (size_t i = 0; i < voices_.size(); i++) {
      if (i) s += ",";
      s += "{\"name\":\"" + voices_[i] + "\",\"language\":\"en\",\"kind\":0}";
    }
    *out = s + "]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    uint64_t rid = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return Status::Ok();
      it->second->cancel_requested = true;
      rid = it->second->rid;
    }
    if (rid && eng_) kyh_cancel(eng_, rid);
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = max_rows_;
    const int b[] = {1, 2, 4, 8, 16, 32, 64};
    int n = 0;
    for (int x : b)
      if (x <= max_rows_) out->buckets[n++] = x;
    out->n_buckets = n;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
    return Status::Ok();
  }

  void shutdown() override {
    if (eng_) {
      kyh_destroy(eng_);  // fails every open request with "cancelled" -> DONE(MM_ERR_CANCELLED) below
      eng_ = nullptr;
    }
  }

 private:
  static void on_event(void* user, int kind, const void* data, size_t n) {
    auto* ctx = static_cast<CbCtx*>(user);
    ctx->self->handle(ctx->job, kind, data, n);
    if (kind != KYH_AUDIO) delete ctx;
  }

  void handle(const std::shared_ptr<Job>& job, int kind, const void* data, size_t n) {
    if (kind == KYH_AUDIO) {
      const int16_t* pcm = static_cast<const int16_t*>(data);
      std::vector<uint8_t> bytes;
      if (job->format == MM_FORMAT_F32) {
        bytes.resize(n * 4);
        float* f = reinterpret_cast<float*>(bytes.data());
        for (size_t i = 0; i < n; i++) f[i] = pcm[i] / 32768.f;
      } else {
        bytes.assign(reinterpret_cast<const uint8_t*>(pcm), reinterpret_cast<const uint8_t*>(pcm) + n * 2);
      }
      if (job->output == MM_OUTPUT_COMPLETE) {
        job->complete.insert(job->complete.end(), bytes.begin(), bytes.end());
        job->samples += (int64_t)n;
        return;
      }
      EventRecord ev;
      ev.kind = MM_EVENT_AUDIO;
      ev.sample_rate = kRate;
      ev.sample_begin = job->samples;
      ev.samples = (int32_t)n;
      ev.chunk_index = job->chunk++;
      ev.data = std::move(bytes);
      job->samples += (int64_t)n;
      sink_->publish(job->pub, std::move(ev));
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (jobs_.erase(job->pub) == 0) return;
    }
    if (kind == KYH_DONE && job->output == MM_OUTPUT_COMPLETE && !job->complete.empty()) {
      EventRecord ev;
      ev.kind = MM_EVENT_AUDIO;
      ev.sample_rate = kRate;
      ev.sample_begin = 0;
      ev.samples = (int32_t)job->samples;
      ev.chunk_index = 0;
      ev.is_final = 1;
      ev.data = std::move(job->complete);
      sink_->publish(job->pub, std::move(ev));
    }
    EventRecord done;
    done.kind = MM_EVENT_DONE;
    if (kind == KYH_DONE) {
      done.status = MM_OK;
    } else {
      const std::string msg(static_cast<const char*>(data), n);
      const int32_t code = (msg == "cancelled" || job->cancel_requested) ? MM_ERR_CANCELLED : MM_ERR_INTERNAL;
      done.status = code;
      done.has_error = true;
      fill_error(Status::Error(code, "kyutai-tts: " + msg), &done.error);
    }
    sink_->publish(job->pub, std::move(done));
  }

  EventSink* sink_;
  kyh_engine* eng_ = nullptr;
  std::vector<std::string> voices_;
  std::string revision_, lane_, mode_;
  int max_rows_ = 64;
  uint64_t device_bytes_ = 0;
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
};

}  // namespace

Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  auto m = std::make_unique<KyutaiHip>(ctx.sink);
  Status s = m->init(ctx);
  if (!s.ok()) return s;
  *out = std::move(m);
  return Status::Ok();
}

}  // namespace vc::kyutai
