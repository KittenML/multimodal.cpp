// models/kyutai/cpu/plugin_cpu.cc: the "kyutai" plugin for CPU builds (lanes.json backend "kyutai-cpu")
// behind multimodal.h; the models/kyutai dispatcher picks this directory when MM_GPU is OFF.
// The engine (src/engine.h) is pure C++: bf16 checkpoint weights memory-mapped and widened to fp32 in registers
// (X tier), continuous batching with per-request torch-exact CPU generators (seeded determinism, batch invariance),
// C++ Mimi decoder, C++ text front end + DSM state machine (sentencepiece). No Python in the serving path.
//
// Options (lanes.json entry options merged under the model's options_json; MM_KYUTAI_* env vars override, for labs):
//   {"assets": "/path/to/kyutai",   // vendor checkpoint dir (pack "files" are relative to it); default: pack
//    "max_batch": 16, "lm_threads": 4, "lm_cpus": "1,2,3,4", "mimi_threads": 1, "mimi_cpus": "5",
//    "max_pending": 1024}
// The pack (mm_model_desc.pack) is the directory written by tools/export_pack.py: kyutai_pack.json,
// kyutai_aux.safetensors and voices/*.kvoice.safetensors.
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>

#include <nlohmann/json.hpp>

#include "src/engine.h"
#include "vc/model.h"
#include "../../../core/platform/include/vc/platform/usable_cpus.h"
#include "vc/registry.h"
#include "vc/status.h"

namespace vc::kyutai_cpu {
namespace {

using njson = nlohmann::json;

EventRecord done_event(int32_t status, const std::string& message) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    fill_error(Status::Error(status, message.empty() ? "failed" : message), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

class CpuInstance final : public ModelInstance {
 public:
  CpuInstance(EventSink* sink, const mm_kyutai::EngineConfig& cfg) : sink_(sink), eng_(cfg) {
    names_ = eng_.voices();
  }
  ~CpuInstance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_BATCH_INVARIANT | MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = 24000;
  }
  std::string stats_json() const override {
    const auto& s = eng_.stats();
    njson j = {{"steps", s.steps.load()}, {"rows_steps", s.rows_steps.load()}, {"done", s.done.load()},
               {"errors", s.errors.load()}, {"cancelled", s.cancelled.load()}, {"frames", s.frames.load()},
               {"in_flight", eng_.in_flight()}, {"identity", njson::parse(eng_.identity_json())}};
    return j.dump();
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "kyutai (cpu) emits pcm s16le; the server encodes",
                           "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
    if (p.control_json && std::strlen(p.control_json) > 0 && std::string(p.control_json) != "{}")
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai takes no request controls", "control");
    if (p.speed != 0.0 && p.speed != 1.0)
      return Status::Error(MM_ERR_UNSUPPORTED, "kyutai does not time-stretch (speed must be 1.0)", "speed");
    auto req = std::make_shared<mm_kyutai::Request>();
    req->id = h.id;
    req->text.assign(p.text, p.text_len);
    if (p.voice != MM_INVALID_ID) {
      if (p.voice < 1 || p.voice > names_.size())
        return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
      req->voice = names_[p.voice - 1];
    }
    if (p.flags & MM_REQ_SEED) {
      req->seed = p.seed;
    } else {
      std::lock_guard<std::mutex> lk(mu_);
      req->seed = rng_() & 0x7fffffffu;
    }
    auto cursor = std::make_shared<int64_t>(0);
    auto chunk = std::make_shared<int32_t>(0);
    const uint64_t id = h.id;
    req->on_audio = [this, id, cursor, chunk](const int16_t* pcm, size_t n) {
      EventRecord ev;
      ev.kind = MM_EVENT_AUDIO;
      ev.sample_rate = 24000;
      ev.sample_begin = *cursor;
      ev.samples = static_cast<int32_t>(n);
      ev.chunk_index = (*chunk)++;
      ev.is_final = 0;
      ev.data.resize(n * 2);
      std::memcpy(ev.data.data(), pcm, n * 2);
      *cursor += static_cast<int64_t>(n);
      sink_->publish(id, std::move(ev));
    };
    req->on_done = [this, id](int code, const std::string& msg) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        live_.erase(id);
      }
      const int32_t st = code == 0 ? MM_OK : code == 1 ? MM_ERR_CANCELLED : MM_ERR_SPEECH_GENERATION_FAILED;
      sink_->publish(id, done_event(st, msg));
    };
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_[id] = req;
    }
    std::string err;
    if (!eng_.submit(req, &err)) {
      std::lock_guard<std::mutex> lk(mu_);
      live_.erase(id);
      if (err == "queue full") return Status::Error(MM_ERR_OVERLOADED, "kyutai queue is full", "");
      return Status::Error(MM_ERR_INVALID_INPUT, err, "input");
    }
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    const std::string id = eng_.resolve_voice(name ? name : "");
    for (size_t i = 0; i < names_.size(); ++i)
      if (!id.empty() && names_[i] == id) { *out = i + 1; return Status::Ok(); }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + (name ? name : "") + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > names_.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", names_[v - 1].c_str());
    std::snprintf(out->language, sizeof out->language, "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    njson a = njson::array();
    for (const auto& n : names_) a.push_back({{"name", n}, {"language", "en"}, {"kind", 0}});
    *out = a.dump();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    eng_.cancel(id);
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = static_cast<int32_t>(max_batch_);
    out->n_buckets = 1;
    out->buckets[0] = static_cast<int32_t>(max_batch_);
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
    return Status::Ok();
  }

  void shutdown() override { eng_.shutdown(); }

  int64_t max_batch_ = 1;

 private:
  EventSink* sink_;
  mm_kyutai::Engine eng_;
  std::vector<std::string> names_;
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<mm_kyutai::Request>> live_;
  std::mt19937_64 rng_{std::random_device{}()};
};

Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  njson opt = njson::object();
  try {
    if (ctx.lane_entry && !ctx.lane_entry->options_json.empty()) opt.update(njson::parse(ctx.lane_entry->options_json));
    if (!ctx.options_json.empty()) opt.update(njson::parse(ctx.options_json));
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("kyutai options: ") + e.what(), "options_json");
  }
  if (!ctx.desc || !ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "kyutai needs a pack directory", "pack");
  mm_kyutai::EngineConfig cfg;
  cfg.pack_dir = ctx.desc->pack;
  cfg.assets_dir = opt.value("assets", cfg.pack_dir);
  cfg.max_batch = opt.value("max_batch", 16);
  cfg.lm_threads = opt.value("lm_threads", vc::platform::within_cpu_limit(4));
  cfg.lm_cpus = opt.value("lm_cpus", std::string());
  cfg.mimi_threads = opt.value("mimi_threads", 1);
  cfg.mimi_cpus = opt.value("mimi_cpus", std::string());
  cfg.max_pending = opt.value("max_pending", 1024);
  cfg.quant = opt.value("quant", std::string("none"));
  auto env = [](const char* k) -> const char* { const char* v = std::getenv(k); return v && *v ? v : nullptr; };
  if (const char* v = env("MM_KYUTAI_ASSETS")) cfg.assets_dir = v;
  if (const char* v = env("MM_KYUTAI_MAX_BATCH")) cfg.max_batch = std::atoll(v);
  if (const char* v = env("MM_KYUTAI_LM_THREADS")) cfg.lm_threads = std::atoi(v);
  if (const char* v = env("MM_KYUTAI_LM_CPUS")) cfg.lm_cpus = v;
  if (const char* v = env("MM_KYUTAI_MIMI_THREADS")) cfg.mimi_threads = std::atoi(v);
  if (const char* v = env("MM_KYUTAI_MIMI_CPUS")) cfg.mimi_cpus = v;
  if (const char* v = env("MM_KYUTAI_QUANT")) cfg.quant = v;
  try {
    auto inst = std::make_unique<CpuInstance>(ctx.sink, cfg);
    inst->max_batch_ = cfg.max_batch;
    *out = std::move(inst);
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTEGRITY, std::string("kyutai load failed: ") + e.what(), "pack");
  }
  return Status::Ok();
}

class KyutaiCpuPlugin final : public ModelPlugin {
 public:
  const char* name() const override { return "kyutai"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override {
    return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_BATCH_INVARIANT | MM_CAP_SEEDED_DETERMINISM;
  }
  Status load(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) override {
    if (ctx.device_kind != MM_DEVICE_CPU) return Status::Error(MM_ERR_UNSUPPORTED, "kyutai (cpu build) runs on CPU devices");
    return load_cpu(ctx, out);
  }
};

}  // namespace
}  // namespace vc::kyutai_cpu

MM_DECLARE_PLUGINS(kyutai) {
  static vc::kyutai_cpu::KyutaiCpuPlugin plugin;
  registry.add(&plugin);
}
