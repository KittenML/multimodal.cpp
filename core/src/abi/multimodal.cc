// The multimodal.h C ABI: engine, id tables (generation-checked: ids are never reused), routing of calls to model
// instances, events through the publisher. No exception leaves this file.
#include "multimodal.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "../registry/json_lite.h"
#include "vc/marking.h"
#include "vc/memory.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/publisher.h"
#include "vc/registry.h"
#include "vc/status.h"

#ifndef MM_GIT_SHA
#define MM_GIT_SHA "unknown"
#endif
#ifndef MM_GPU_RUNTIME
#define MM_GPU_RUNTIME "none"
#endif
#ifndef MM_GPU_ARCHS
#define MM_GPU_ARCHS ""
#endif
#ifndef MM_VERSION_STRING
#define MM_VERSION_STRING "0.0.0"
#endif
#ifndef MM_GPL_BUILD
#define MM_GPL_BUILD 0
#endif

namespace {

using vc::Status;

enum class Kind : uint64_t { Model = 1, Request = 2, Session = 3, Voice = 4, Job = 5 };
constexpr int kKindShift = 56;
constexpr uint64_t kCounterMask = (uint64_t(1) << kKindShift) - 1;

// Copies a caller struct into a zeroed full-size one (callers built against an older header pass a smaller
// struct_size; the library reads only the bytes they declared).
template <class T>
bool copy_in(const T* in, T* out) {
  if (!in || in->struct_size < sizeof(uint32_t)) return false;
  *out = T{};
  std::memcpy(out, in, std::min<size_t>(in->struct_size, sizeof(T)));
  out->struct_size = sizeof(T);
  return true;
}

int32_t write_out(const std::string& s, char* buf, size_t cap, size_t* len) {
  if (!len) return MM_ERR_INVALID_ARGUMENT;
  *len = s.size() + 1;
  if (!buf || cap < *len) return MM_ERR_TOO_SMALL;
  std::memcpy(buf, s.c_str(), s.size() + 1);
  return MM_OK;
}

int32_t fail(mm_error* err, int32_t code, std::string message, std::string param = {}) {
  vc::fill_error(Status::Error(code, std::move(message), std::move(param)), err);
  return code;
}

int32_t fail(mm_error* err, const Status& s) {
  vc::fill_error(s, err);
  return s.code;
}

void copy_str(char* dst, size_t cap, const std::string& s) { std::snprintf(dst, cap, "%s", s.c_str()); }

}  // namespace

struct mm_engine;

namespace {

struct LoadedModel {
  mm_model_id id = 0;
  std::string name;
  vc::ModelPlugin* plugin = nullptr;
  std::shared_ptr<vc::ModelInstance> inst;
  vc::LaneEntry entry;
  std::string lane, mode, revision, sha256;
};

struct Owned {
  Kind kind = Kind::Request;
  mm_model_id model = 0;
};

class EngineSink;

}  // namespace

struct mm_engine {
  uint32_t flags = 0;
  int32_t device_kind = MM_DEVICE_CPU;
  int32_t device = 0;
  int32_t max_inflight = 0;
  std::string lane;
  vc::LanesTable lanes;
  std::string lanes_source;  // where `lanes` came from, for errors
  std::unique_ptr<vc::MemoryPlanner> memory;
  std::unique_ptr<vc::Publisher> publisher;
  std::unique_ptr<EngineSink> sink;

  std::mutex mu;
  std::unordered_map<uint64_t, std::shared_ptr<LoadedModel>> models;
  std::unordered_map<uint64_t, Owned> owned;                          // request / session / job ids
  std::unordered_map<uint64_t, std::pair<mm_model_id, uint64_t>> voices;  // public -> (model, local)
  std::map<std::pair<mm_model_id, uint64_t>, uint64_t> voice_ids;      // (model, local) -> public
  std::atomic<uint64_t> counter{0};
  std::atomic<bool> destroying{false};
  mm_step_observer observer = nullptr;
  void* observer_user = nullptr;

  std::atomic<uint64_t> done{0}, failed{0}, cancelled{0}, rejected{0}, opened{0}, terminal{0};

  uint64_t new_id(Kind k) { return (uint64_t(k) << kKindShift) | ((++counter) & kCounterMask); }

  std::shared_ptr<LoadedModel> model(mm_model_id id) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = models.find(id);
    return it == models.end() ? nullptr : it->second;
  }

  // The model that owns a request / session / job id (and checks its kind).
  std::shared_ptr<LoadedModel> owner(uint64_t id, Kind k) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = owned.find(id);
    if (it == owned.end() || it->second.kind != k) return nullptr;
    auto m = models.find(it->second.model);
    return m == models.end() ? nullptr : m->second;
  }

  std::shared_ptr<LoadedModel> owner_any(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = owned.find(id);
    if (it == owned.end()) return nullptr;
    auto m = models.find(it->second.model);
    return m == models.end() ? nullptr : m->second;
  }

  uint64_t public_voice(mm_model_id m, uint64_t local) {
    if (!local) return MM_INVALID_ID;
    std::lock_guard<std::mutex> lk(mu);
    auto it = voice_ids.find({m, local});
    if (it != voice_ids.end()) return it->second;
    const uint64_t id = new_id(Kind::Voice);
    voice_ids[{m, local}] = id;
    voices[id] = {m, local};
    return id;
  }

  bool local_voice(uint64_t pub, mm_model_id m, uint64_t* local) {
    if (pub == MM_INVALID_ID) {
      *local = 0;
      return true;
    }
    std::lock_guard<std::mutex> lk(mu);
    auto it = voices.find(pub);
    if (it == voices.end() || it->second.first != m) return false;
    *local = it->second.second;
    return true;
  }

  int32_t inflight() const { return int32_t(opened.load() - terminal.load()); }
};

namespace {

// Sits between the models and the publisher: counts terminal outcomes and turns model-local voice ids into public
// ones.
class EngineSink final : public vc::EventSink {
 public:
  explicit EngineSink(mm_engine* e) : e_(e) {}
  void publish(uint64_t id, vc::EventRecord&& rec) override {
    if (rec.kind == MM_EVENT_DONE || rec.kind == MM_EVENT_VOICE_BUILT) {
      if (!e_->publisher->terminal_delivered(id)) {
        e_->terminal++;
        if (rec.status == MM_OK) e_->done++;
        else if (rec.status == MM_ERR_CANCELLED || rec.status == MM_ERR_DEADLINE_EXCEEDED) e_->cancelled++;
        else e_->failed++;
      }
    }
    if (rec.kind == MM_EVENT_VOICE_BUILT && rec.voice) {
      mm_model_id m = 0;
      {
        std::lock_guard<std::mutex> lk(e_->mu);
        auto it = e_->owned.find(id);
        if (it != e_->owned.end()) m = it->second.model;
      }
      rec.voice = m ? e_->public_voice(m, rec.voice) : MM_INVALID_ID;
    }
    e_->publisher->publish(id, std::move(rec));
  }

 private:
  mm_engine* e_;
};

void cancel_from_callback(void* user, uint64_t id) {
  auto* e = static_cast<mm_engine*>(user);
  if (auto m = e->owner_any(id)) (void)m->inst->cancel(id, MM_CANCEL_REQUEST);
}

const std::string& build_info_json() {
  static const std::string s = [] {
    std::string models = "[";
    bool first = true;
    for (auto* p : vc::ModelRegistry::instance().plugins()) {
      models += (first ? "" : ",") + vc::json::quote(p->name());
      first = false;
    }
    models += "]";
    std::string o = "{";
    o += "\"version\":" + vc::json::quote(MM_VERSION_STRING);
    o += ",\"git_sha\":" + vc::json::quote(MM_GIT_SHA);
    o += ",\"abi\":" + std::to_string(MM_ABI_VERSION);
    o += ",\"gpu_runtime\":" + vc::json::quote(MM_GPU_RUNTIME);
    o += ",\"archs\":" + vc::json::quote(MM_GPU_ARCHS);
    o += ",\"isa\":" + vc::json::quote(vc::compiled_cpu_isa());
    o += std::string(",\"gpl_build\":") + (MM_GPL_BUILD ? "true" : "false");
    o += ",\"models\":" + models;
    o += "}";
    return o;
  }();
  return s;
}

// Registers a new request / session / job id with the publisher and the owner table, before the model sees it (so
// the model's earliest events route correctly).
uint64_t open_id(mm_engine* e, Kind k, mm_model_id model, uint64_t user_data, mm_event_cb cb, void* cb_user) {
  const uint64_t id = e->new_id(k);
  e->publisher->open(id, model, user_data, cb, cb_user);
  {
    std::lock_guard<std::mutex> lk(e->mu);
    e->owned[id] = Owned{k, model};
  }
  e->opened++;
  return id;
}

void abandon_id(mm_engine* e, uint64_t id) {
  e->publisher->close(id);
  {
    std::lock_guard<std::mutex> lk(e->mu);
    e->owned.erase(id);
  }
  e->opened--;
}

int32_t admit(mm_engine* e, mm_error* err) {
  if (e->destroying.load()) return fail(err, MM_ERR_NOT_READY, "engine is shutting down");
  if (e->max_inflight > 0 && e->inflight() >= e->max_inflight) {
    e->rejected++;
    return fail(err, MM_ERR_OVERLOADED, "server is at capacity; retry later");
  }
  return MM_OK;
}

#define MM_GUARD_BEGIN try {
#define MM_GUARD_END(err)                                                         \
  }                                                                               \
  catch (const std::bad_alloc&) {                                                 \
    return fail(err, MM_ERR_INTERNAL, "out of host memory");                      \
  }                                                                               \
  catch (const std::exception& ex) {                                              \
    return fail(err, MM_ERR_INTERNAL, std::string("internal error: ") + ex.what()); \
  }                                                                               \
  catch (...) {                                                                   \
    return fail(err, MM_ERR_INTERNAL, "internal error");                          \
  }

}  // namespace

extern "C" {

MM_API uint32_t mm_abi_version(void) { return MM_ABI_VERSION; }

MM_API const char* mm_build_info(void) {
  try {
    return build_info_json().c_str();
  } catch (...) {
    return "{}";
  }
}

MM_API int32_t mm_engine_create(const mm_engine_config* config, mm_engine** out, mm_error* err) {
  MM_GUARD_BEGIN
  if (!config || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "config and out are required");
  *out = nullptr;
  mm_engine_config c{};
  if (!copy_in(config, &c) || config->struct_size < offsetof(mm_engine_config, abi_version) + sizeof(uint32_t))
    return fail(err, MM_ERR_INVALID_ARGUMENT, "config.struct_size too small");
  if (c.abi_version != MM_ABI_VERSION)
    return fail(err, MM_ERR_ABI_MISMATCH, "config.abi_version " + std::to_string(c.abi_version) +
                                              " != library ABI " + std::to_string(MM_ABI_VERSION));
  if (c.reserved0 != 0) return fail(err, MM_ERR_INVALID_ARGUMENT, "config.reserved0 must be 0");
  auto e = std::make_unique<mm_engine>();
  e->flags = c.flags;
  e->device_kind = c.device_kind == MM_DEVICE_AUTO ? MM_DEVICE_CPU : c.device_kind;
#if defined(MM_DEFAULT_DEVICE_KIND)
  if (c.device_kind == MM_DEVICE_AUTO) e->device_kind = MM_DEFAULT_DEVICE_KIND;
#endif
  e->device = c.device;
  e->max_inflight = c.max_inflight;
  e->lane = c.lane && *c.lane ? std::string(c.lane) : vc::detect_lane(e->device_kind, e->device);
  if (c.lanes_json && *c.lanes_json) {
    std::vector<std::string> warnings;
    Status s = vc::LanesTable::load_file(c.lanes_json, &e->lanes, &warnings);
    if (!s.ok()) return fail(err, s);
    e->lanes_source = c.lanes_json;
  } else {
    e->lanes = vc::LanesTable::builtin();
    e->lanes_source = "the built-in table";
  }
  e->memory = vc::make_byte_planner(c.device_arena_bytes, c.host_arena_bytes);
  e->publisher = vc::make_publisher();
  e->sink = std::make_unique<EngineSink>(e.get());
  e->publisher->set_cancel_hook(&cancel_from_callback, e.get());
  *out = e.release();
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API void mm_engine_destroy(mm_engine* engine) {
  if (!engine) return;
  try {
    engine->destroying = true;
    std::vector<std::shared_ptr<LoadedModel>> models;
    {
      std::lock_guard<std::mutex> lk(engine->mu);
      for (auto& kv : engine->models) models.push_back(kv.second);
    }
    for (auto& m : models) m->inst->shutdown();  // cancels everything and publishes terminal events
    engine->publisher->flush();
    engine->publisher->shutdown();
    {
      std::lock_guard<std::mutex> lk(engine->mu);
      engine->models.clear();
    }
    models.clear();
  } catch (...) {
  }
  delete engine;
}

/* ---- model registry ---- */

MM_API int32_t mm_model_load(mm_engine* engine, const mm_model_desc* desc, mm_model_id* out, mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !desc || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, desc and out are required");
  *out = MM_INVALID_ID;
  if (engine->destroying.load()) return fail(err, MM_ERR_NOT_READY, "engine is shutting down");
  mm_model_desc d{};
  if (!copy_in(desc, &d)) return fail(err, MM_ERR_INVALID_ARGUMENT, "desc.struct_size too small");
  if (!d.name || !*d.name) return fail(err, MM_ERR_INVALID_ARGUMENT, "desc.name is required", "name");
  vc::ModelPlugin* plugin = vc::ModelRegistry::instance().find(d.name);
  if (!plugin)
    return fail(err, MM_ERR_MODEL_NOT_FOUND, std::string("model '") + d.name + "' is not compiled into this library",
                "model");
  if (engine->device_kind == MM_DEVICE_METAL && !plugin->supports_metal())
    return fail(err, MM_ERR_NO_BACKEND, std::string("model '") + d.name + "' has no Metal backend", "device_kind");
  {
    std::lock_guard<std::mutex> lk(engine->mu);
    for (auto& kv : engine->models)
      if (kv.second->name == d.name)
        return fail(err, MM_ERR_INVALID_REQUEST, std::string("model '") + d.name + "' is already loaded", "model");
  }
  const std::string mode = d.mode && *d.mode ? d.mode : "default";
  const vc::LaneEntry* entry = engine->lanes.resolve(d.name, engine->lane, mode);
  if (!entry)
    return fail(err, MM_ERR_NO_BACKEND, std::string("lanes.json has no active backend for (") + d.name + ", " +
                                            engine->lane + ", " + mode + ") in " + engine->lanes_source);
  if (d.options_json && *d.options_json) {
    vc::json::Value v;
    std::string perr;
    if (!vc::json::parse(d.options_json, &v, &perr) || !v.is_object())
      return fail(err, MM_ERR_INVALID_ARGUMENT, "desc.options_json is not a JSON object: " + perr, "options_json");
  }
  auto lm = std::make_shared<LoadedModel>();
  lm->name = d.name;
  lm->plugin = plugin;
  lm->entry = *entry;
  lm->lane = engine->lane;
  lm->mode = mode;
  lm->revision = d.revision ? d.revision : "";
  lm->sha256 = d.sha256 ? d.sha256 : "";

  vc::LoadContext ctx;
  ctx.desc = &d;
  ctx.lane_entry = &lm->entry;
  ctx.lane = lm->lane;
  ctx.mode = mode;
  ctx.options_json = d.options_json && *d.options_json ? d.options_json : "{}";
  ctx.device_kind = engine->device_kind;
  ctx.device = engine->device;
  ctx.engine_flags = engine->flags;
  ctx.sink = engine->sink.get();
  ctx.memory = engine->memory.get();
  ctx.conductor = nullptr;
  std::unique_ptr<vc::ModelInstance> inst;
  Status s = plugin->load(ctx, &inst);
  if (!s.ok()) return fail(err, s);
  if (!inst) return fail(err, MM_ERR_INTERNAL, "plugin returned no instance");
  lm->inst = std::move(inst);
  lm->id = engine->new_id(Kind::Model);
  {
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->models[lm->id] = lm;
  }
  *out = lm->id;
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API int32_t mm_model_unload(mm_engine* engine, mm_model_id model) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  std::shared_ptr<LoadedModel> m;
  {
    std::lock_guard<std::mutex> lk(engine->mu);
    auto it = engine->models.find(model);
    if (it == engine->models.end()) return MM_ERR_INVALID_HANDLE;
    m = it->second;
    engine->models.erase(it);
  }
  m->inst->shutdown();
  engine->publisher->flush();
  {
    std::lock_guard<std::mutex> lk(engine->mu);
    for (auto it = engine->voices.begin(); it != engine->voices.end();) {
      if (it->second.first == model) {
        engine->voice_ids.erase(it->second);
        it = engine->voices.erase(it);
      } else {
        ++it;
      }
    }
  }
  return MM_OK;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_model_lookup(mm_engine* engine, const char* name, mm_model_id* out) {
  if (!engine || !name || !out) return MM_ERR_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lk(engine->mu);
  for (auto& kv : engine->models)
    if (kv.second->name == name) {
      *out = kv.first;
      return MM_OK;
    }
  *out = MM_INVALID_ID;
  return MM_ERR_MODEL_NOT_FOUND;
}

namespace {

void fill_model_info(const LoadedModel& m, mm_model_info* out) {
  const uint32_t sz = out->struct_size;
  mm_model_info info{};
  info.struct_size = sizeof(info);
  m.inst->info(&info);
  copy_str(info.name, sizeof info.name, m.name);
  if (!info.revision[0]) copy_str(info.revision, sizeof info.revision, m.revision);
  if (!info.sha256[0]) copy_str(info.sha256, sizeof info.sha256, m.sha256);
  copy_str(info.backend, sizeof info.backend, m.entry.backend);
  copy_str(info.lane, sizeof info.lane, m.lane);
  copy_str(info.mode, sizeof info.mode, m.mode);
  copy_str(info.evidence, sizeof info.evidence, m.entry.evidence);
  info.precision_tier = m.entry.tier == "P" ? MM_TIER_P : MM_TIER_X;
  std::memcpy(out, &info, std::min<size_t>(sz, sizeof info));
  out->struct_size = sz;
}

std::string model_info_json(const LoadedModel& m) {
  mm_model_info i{};
  i.struct_size = sizeof(i);
  fill_model_info(m, &i);
  std::string o = "{";
  o += "\"id\":" + std::to_string(m.id);
  o += ",\"name\":" + vc::json::quote(i.name);
  o += ",\"task\":" + std::string(i.task == MM_TASK_ASR ? "\"asr\"" : "\"tts\"");
  o += ",\"caps\":" + std::to_string(i.caps);
  o += ",\"sample_rate\":" + std::to_string(i.sample_rate);
  o += ",\"tier\":" + std::string(i.precision_tier == MM_TIER_P ? "\"P\"" : "\"X\"");
  o += ",\"revision\":" + vc::json::quote(i.revision);
  o += ",\"sha256\":" + vc::json::quote(i.sha256);
  o += ",\"backend\":" + vc::json::quote(i.backend);
  o += ",\"lane\":" + vc::json::quote(i.lane);
  o += ",\"mode\":" + vc::json::quote(i.mode);
  o += ",\"evidence\":" + vc::json::quote(i.evidence);
  o += ",\"device_bytes\":" + std::to_string(i.device_bytes);
  o += ",\"host_bytes\":" + std::to_string(i.host_bytes);
  o += "}";
  return o;
}

}  // namespace

MM_API int32_t mm_model_info_get(mm_engine* engine, mm_model_id model, mm_model_info* out) {
  MM_GUARD_BEGIN
  if (!engine || !out || out->struct_size < sizeof(uint32_t)) return MM_ERR_INVALID_ARGUMENT;
  auto m = engine->model(model);
  if (!m) return MM_ERR_INVALID_HANDLE;
  fill_model_info(*m, out);
  return MM_OK;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_models_json(mm_engine* engine, char* buf, size_t cap, size_t* len) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  std::vector<std::shared_ptr<LoadedModel>> ms;
  {
    std::lock_guard<std::mutex> lk(engine->mu);
    for (auto& kv : engine->models) ms.push_back(kv.second);
  }
  std::sort(ms.begin(), ms.end(), [](auto& a, auto& b) { return a->id < b->id; });
  std::string o = "[";
  for (size_t k = 0; k < ms.size(); ++k) o += (k ? "," : "") + model_info_json(*ms[k]);
  o += "]";
  return write_out(o, buf, cap, len);
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_lanes_resolve(mm_engine* engine, const char* name, const char* lane, const char* mode, char* buf,
                                size_t cap, size_t* len, mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !name) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine and name are required");
  const std::string l = lane && *lane ? lane : engine->lane;
  const std::string md = mode && *mode ? mode : "default";
  const vc::LaneEntry* e = engine->lanes.resolve(name, l, md);
  if (!e)
    return fail(err, MM_ERR_NO_BACKEND,
                std::string("no active lanes.json entry for (") + name + ", " + l + ", " + md + ")");
  return write_out(vc::LanesTable::to_json(*e), buf, cap, len);
  MM_GUARD_END(err)
}

/* ---- batching hooks ---- */

MM_API int32_t mm_batch_policy_get(mm_engine* engine, mm_model_id model, mm_batch_policy* out) {
  MM_GUARD_BEGIN
  if (!engine || !out || out->struct_size < sizeof(uint32_t)) return MM_ERR_INVALID_ARGUMENT;
  auto m = engine->model(model);
  if (!m) return MM_ERR_INVALID_HANDLE;
  const uint32_t sz = out->struct_size;
  mm_batch_policy p{};
  p.struct_size = sizeof(p);
  Status s = m->inst->batch_policy_get(&p);
  if (!s.ok()) return s.code;
  std::memcpy(out, &p, std::min<size_t>(sz, sizeof p));
  out->struct_size = sz;
  return MM_OK;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_batch_policy_set(mm_engine* engine, mm_model_id model, const mm_batch_policy* policy,
                                   mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !policy) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine and policy are required");
  mm_batch_policy p{};
  if (!copy_in(policy, &p)) return fail(err, MM_ERR_INVALID_ARGUMENT, "policy.struct_size too small");
  auto m = engine->model(model);
  if (!m) return fail(err, MM_ERR_INVALID_HANDLE, "unknown model id");
  const bool lab = engine->flags & MM_CFG_LAB;
  const bool release_only = p.max_rows == 0 && p.n_buckets == 0 && p.run_ahead == 0 && p.admission_run_ahead == 0 &&
                            p.coalesce_us == 0;
  if (!lab && !release_only)
    return fail(err, MM_ERR_UNSUPPORTED, "batch policy fields other than max_queue and priority_class need MM_CFG_LAB");
  if (p.n_buckets < 0 || p.n_buckets > MM_MAX_BUCKETS)
    return fail(err, MM_ERR_INVALID_ARGUMENT, "n_buckets out of range", "n_buckets");
  for (int32_t k = 1; k < p.n_buckets; ++k)
    if (p.buckets[k] <= p.buckets[k - 1])
      return fail(err, MM_ERR_INVALID_ARGUMENT, "buckets must be strictly ascending", "buckets");
  Status s = m->inst->batch_policy_set(p);
  if (!s.ok()) return fail(err, s);
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API int32_t mm_model_share_device(mm_engine* engine, mm_model_id model, int32_t shared) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  auto m = engine->model(model);
  if (!m) return MM_ERR_INVALID_HANDLE;
  m->inst->share_device(shared != 0);
  return MM_OK;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_set_step_observer(mm_engine* engine, mm_step_observer fn, void* user) {
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  if (fn && !(engine->flags & MM_CFG_LAB)) return MM_ERR_UNSUPPORTED;
  std::lock_guard<std::mutex> lk(engine->mu);
  engine->observer = fn;
  engine->observer_user = user;
  return MM_OK;
}

/* ---- events ---- */

MM_API int32_t mm_set_event_sink(mm_engine* engine, mm_event_cb fn, void* user) {
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  engine->publisher->set_sink(fn, user);
  return MM_OK;
}

MM_API int mm_event_fd(mm_engine* engine) { return engine ? engine->publisher->event_fd() : -1; }

MM_API int32_t mm_poll(mm_engine* engine, mm_event* out, int32_t max, int32_t timeout_ms, int32_t* n) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  return engine->publisher->poll(out, max, timeout_ms, n);
  MM_GUARD_END(nullptr)
}

MM_API void mm_events_release(mm_engine* engine, const mm_event* events, int32_t n) {
  if (!engine) return;
  try {
    engine->publisher->release(events, n);
  } catch (...) {
  }
}

/* ---- cancel / release ---- */

MM_API int32_t mm_cancel(mm_engine* engine, uint64_t id, int32_t reason) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  if (reason < MM_CANCEL_REQUEST || reason > MM_CANCEL_SHUTDOWN) return MM_ERR_INVALID_ARGUMENT;
  auto m = engine->owner_any(id);
  if (!m) return MM_ERR_INVALID_HANDLE;
  if (engine->publisher->terminal_delivered(id)) return MM_OK;  // idempotent: already finished
  Status s = m->inst->cancel(id, reason);
  return s.code;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_release(mm_engine* engine, uint64_t id) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  auto m = engine->owner_any(id);
  if (!m) return MM_ERR_INVALID_HANDLE;
  if (!engine->publisher->terminal_delivered(id)) return MM_ERR_NOT_READY;
  m->inst->release(id);
  engine->publisher->close(id);
  std::lock_guard<std::mutex> lk(engine->mu);
  engine->owned.erase(id);
  return MM_OK;
  MM_GUARD_END(nullptr)
}

/* ---- TTS ---- */

MM_API int32_t mm_tts_submit(mm_engine* engine, const mm_tts_params* params, mm_request_id* out, mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !params || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, params and out are required");
  *out = MM_INVALID_ID;
  mm_tts_params p{};
  if (!copy_in(params, &p)) return fail(err, MM_ERR_INVALID_ARGUMENT, "params.struct_size too small");
  auto m = engine->model(p.model);
  if (!m) return fail(err, MM_ERR_MODEL_NOT_FOUND, "unknown model id", "model");
  if (!(m->plugin->task() == MM_TASK_TTS)) return fail(err, MM_ERR_INVALID_REQUEST, "model is not a TTS model", "model");
  if (!p.text && p.text_len) return fail(err, MM_ERR_INVALID_ARGUMENT, "text is NULL", "input");
  if (p.marking == MM_MARKING_NONE && !(engine->flags & MM_CFG_LAB))
    return fail(err, MM_ERR_INVALID_REQUEST, "marking none is a lab-only setting", "marking");
  uint64_t local_voice = 0;
  if (!engine->local_voice(p.voice, p.model, &local_voice))
    return fail(err, MM_ERR_INVALID_VOICE, "unknown voice id for this model", "voice");
  p.voice = local_voice;
  if (int32_t rc = admit(engine, err); rc != MM_OK) return rc;
  const uint64_t id = open_id(engine, Kind::Request, p.model, p.user_data, p.on_event, p.on_event_user);
  vc::RequestHandle h{id, p.user_data};
  Status s = m->inst->tts_submit(h, p);
  if (!s.ok()) {
    abandon_id(engine, id);
    return fail(err, s);
  }
  *out = id;
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API int32_t mm_tts_session_open(mm_engine* engine, const mm_tts_session_params* params, mm_session_id* out,
                                   mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !params || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, params and out are required");
  *out = MM_INVALID_ID;
  mm_tts_session_params p{};
  if (!copy_in(params, &p)) return fail(err, MM_ERR_INVALID_ARGUMENT, "params.struct_size too small");
  auto m = engine->model(p.model);
  if (!m) return fail(err, MM_ERR_MODEL_NOT_FOUND, "unknown model id", "model");
  if (m->plugin->task() != MM_TASK_TTS) return fail(err, MM_ERR_INVALID_REQUEST, "model is not a TTS model", "model");
  uint64_t local_voice = 0;
  if (!engine->local_voice(p.voice, p.model, &local_voice))
    return fail(err, MM_ERR_INVALID_VOICE, "unknown voice id for this model", "voice");
  p.voice = local_voice;
  if (int32_t rc = admit(engine, err); rc != MM_OK) return rc;
  const uint64_t id = open_id(engine, Kind::Session, p.model, p.user_data, p.on_event, p.on_event_user);
  Status s = m->inst->tts_session_open(vc::RequestHandle{id, p.user_data}, p);
  if (!s.ok()) {
    abandon_id(engine, id);
    return fail(err, s);
  }
  *out = id;
  return MM_OK;
  MM_GUARD_END(err)
}

#define MM_SESSION_CALL(kind, call)                                                       \
  MM_GUARD_BEGIN                                                                          \
  if (!engine) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine is required");           \
  auto m = engine->owner(session, kind);                                                  \
  if (!m) return fail(err, MM_ERR_INVALID_HANDLE, "unknown session id");                  \
  Status s = m->inst->call;                                                               \
  if (!s.ok()) return fail(err, s);                                                       \
  return MM_OK;                                                                           \
  MM_GUARD_END(err)

MM_API int32_t mm_tts_session_append(mm_engine* engine, mm_session_id session, const char* text, size_t len,
                                     mm_error* err) {
  MM_SESSION_CALL(Kind::Session, tts_session_append(session, text, len))
}

MM_API int32_t mm_tts_session_commit(mm_engine* engine, mm_session_id session, mm_error* err) {
  MM_SESSION_CALL(Kind::Session, tts_session_commit(session))
}

MM_API int32_t mm_tts_session_done(mm_engine* engine, mm_session_id session, mm_error* err) {
  MM_SESSION_CALL(Kind::Session, tts_session_done(session))
}

/* ---- voices ---- */

MM_API int32_t mm_voice_lookup(mm_engine* engine, mm_model_id model, const char* name, mm_voice_id* out,
                               mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !name || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, name and out are required");
  *out = MM_INVALID_ID;
  auto m = engine->model(model);
  if (!m) return fail(err, MM_ERR_MODEL_NOT_FOUND, "unknown model id", "model");
  uint64_t local = 0;
  Status s = m->inst->voice_lookup(name, &local);
  if (!s.ok()) return fail(err, s);
  *out = engine->public_voice(model, local);
  return MM_OK;
  MM_GUARD_END(err)
}

namespace {
std::shared_ptr<LoadedModel> voice_owner(mm_engine* e, mm_voice_id voice, uint64_t* local) {
  mm_model_id mid = 0;
  {
    std::lock_guard<std::mutex> lk(e->mu);
    auto it = e->voices.find(voice);
    if (it == e->voices.end()) return nullptr;
    mid = it->second.first;
    *local = it->second.second;
  }
  return e->model(mid);
}
}  // namespace

MM_API int32_t mm_voice_info_get(mm_engine* engine, mm_voice_id voice, mm_voice_info* out) {
  MM_GUARD_BEGIN
  if (!engine || !out || out->struct_size < sizeof(uint32_t)) return MM_ERR_INVALID_ARGUMENT;
  uint64_t local = 0;
  auto m = voice_owner(engine, voice, &local);
  if (!m) return MM_ERR_INVALID_HANDLE;
  const uint32_t sz = out->struct_size;
  mm_voice_info info{};
  info.struct_size = sizeof(info);
  Status s = m->inst->voice_info(local, &info);
  if (!s.ok()) return s.code;
  std::memcpy(out, &info, std::min<size_t>(sz, sizeof info));
  out->struct_size = sz;
  return MM_OK;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_voices_json(mm_engine* engine, mm_model_id model, char* buf, size_t cap, size_t* len) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  auto m = engine->model(model);
  if (!m) return MM_ERR_INVALID_HANDLE;
  std::string j;
  Status s = m->inst->voices_json(&j);
  if (!s.ok()) return s.code;
  return write_out(j, buf, cap, len);
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_voice_prepare(mm_engine* engine, mm_voice_id voice, mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine is required");
  uint64_t local = 0;
  auto m = voice_owner(engine, voice, &local);
  if (!m) return fail(err, MM_ERR_INVALID_VOICE, "unknown voice id", "voice");
  Status s = m->inst->voice_prepare(local);
  if (!s.ok()) return fail(err, s);
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API int32_t mm_voice_build(mm_engine* engine, const mm_voice_build_params* params, mm_job_id* out, mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !params || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, params and out are required");
  *out = MM_INVALID_ID;
  mm_voice_build_params p{};
  if (!copy_in(params, &p)) return fail(err, MM_ERR_INVALID_ARGUMENT, "params.struct_size too small");
  auto m = engine->model(p.model);
  if (!m) return fail(err, MM_ERR_MODEL_NOT_FOUND, "unknown model id", "model");
  if (!p.consent_attestation || !*p.consent_attestation)
    return fail(err, MM_ERR_CONSENT_REQUIRED, "reference audio needs a consent attestation", "consent_attestation");
  if (int32_t rc = admit(engine, err); rc != MM_OK) return rc;
  const uint64_t id = open_id(engine, Kind::Job, p.model, p.user_data, nullptr, nullptr);
  Status s = m->inst->voice_build(vc::RequestHandle{id, p.user_data}, p);
  if (!s.ok()) {
    abandon_id(engine, id);
    return fail(err, s);
  }
  *out = id;
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API int32_t mm_voice_load(mm_engine* engine, mm_model_id model, const void* artifact, size_t len,
                             mm_voice_id* out, mm_error* err) {
  MM_GUARD_BEGIN
  if (!engine || !artifact || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, artifact and out are required");
  *out = MM_INVALID_ID;
  auto m = engine->model(model);
  if (!m) return fail(err, MM_ERR_MODEL_NOT_FOUND, "unknown model id", "model");
  uint64_t local = 0;
  Status s = m->inst->voice_load(artifact, len, &local);
  if (!s.ok()) return fail(err, s);
  *out = engine->public_voice(model, local);
  return MM_OK;
  MM_GUARD_END(err)
}

MM_API int32_t mm_voice_export(mm_engine* engine, mm_voice_id voice, void* buf, size_t cap, size_t* len) {
  MM_GUARD_BEGIN
  if (!engine || !len) return MM_ERR_INVALID_ARGUMENT;
  uint64_t local = 0;
  auto m = voice_owner(engine, voice, &local);
  if (!m) return MM_ERR_INVALID_HANDLE;
  return m->inst->voice_export(local, buf, cap, len).code;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_voice_evict(mm_engine* engine, mm_voice_id voice) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  uint64_t local = 0;
  auto m = voice_owner(engine, voice, &local);
  if (!m) return MM_ERR_INVALID_HANDLE;
  Status s = m->inst->voice_evict(local);
  if (s.ok()) {
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->voices.erase(voice);
    engine->voice_ids.erase({m->id, local});
  }
  return s.code;
  MM_GUARD_END(nullptr)
}

/* ---- ASR ---- */

namespace {
int32_t asr_open(mm_engine* engine, const mm_asr_params* params, uint64_t* out, mm_error* err, bool stream) {
  if (!engine || !params || !out) return fail(err, MM_ERR_INVALID_ARGUMENT, "engine, params and out are required");
  *out = MM_INVALID_ID;
  mm_asr_params p{};
  if (!copy_in(params, &p)) return fail(err, MM_ERR_INVALID_ARGUMENT, "params.struct_size too small");
  auto m = engine->model(p.model);
  if (!m) return fail(err, MM_ERR_MODEL_NOT_FOUND, "unknown model id", "model");
  if (m->plugin->task() != MM_TASK_ASR) return fail(err, MM_ERR_INVALID_REQUEST, "model is not an ASR model", "model");
  if (!stream && (!p.audio || !p.audio_len)) return fail(err, MM_ERR_INVALID_AUDIO, "no audio", "file");
  if (p.input < MM_AUDIO_IN_ENCODED || p.input > MM_AUDIO_IN_PCM_S16)
    return fail(err, MM_ERR_INVALID_REQUEST, "unknown input kind", "input");
  if (p.input != MM_AUDIO_IN_ENCODED && p.sample_rate <= 0)
    return fail(err, MM_ERR_INVALID_REQUEST, "PCM input needs sample_rate", "sample_rate");
  if (int32_t rc = admit(engine, err); rc != MM_OK) return rc;
  const uint64_t id =
      open_id(engine, stream ? Kind::Session : Kind::Request, p.model, p.user_data, p.on_event, p.on_event_user);
  vc::RequestHandle h{id, p.user_data};
  Status s = stream ? m->inst->asr_stream_open(h, p) : m->inst->asr_submit(h, p);
  if (!s.ok()) {
    abandon_id(engine, id);
    return fail(err, s);
  }
  *out = id;
  return MM_OK;
}
}  // namespace

MM_API int32_t mm_asr_submit(mm_engine* engine, const mm_asr_params* params, mm_request_id* out, mm_error* err) {
  MM_GUARD_BEGIN
  return asr_open(engine, params, out, err, false);
  MM_GUARD_END(err)
}

MM_API int32_t mm_asr_stream_open(mm_engine* engine, const mm_asr_params* params, mm_session_id* out, mm_error* err) {
  MM_GUARD_BEGIN
  return asr_open(engine, params, out, err, true);
  MM_GUARD_END(err)
}

MM_API int32_t mm_asr_stream_feed(mm_engine* engine, mm_session_id session, const void* audio, size_t len,
                                  mm_error* err) {
  MM_SESSION_CALL(Kind::Session, asr_stream_feed(session, audio, len))
}

MM_API int32_t mm_asr_stream_finalize(mm_engine* engine, mm_session_id session, mm_error* err) {
  MM_SESSION_CALL(Kind::Session, asr_stream_finalize(session))
}

/* ---- stats ---- */

namespace {
void collect_stats(mm_engine* e, mm_stats* s) {
  *s = mm_stats{};
  s->struct_size = sizeof(*s);
  {
    std::lock_guard<std::mutex> lk(e->mu);
    s->models_loaded = int32_t(e->models.size());
    for (auto& kv : e->owned) {
      if (e->publisher->terminal_delivered(kv.first)) continue;
      if (kv.second.kind == Kind::Session) s->active_sessions++;
      else s->active_requests++;
    }
  }
  s->device_arena_bytes = e->memory->device_capacity();
  s->device_arena_used = e->memory->device_used();
  s->host_arena_bytes = e->memory->host_capacity();
  s->host_arena_used = e->memory->host_used();
  s->requests_done = e->done;
  s->requests_failed = e->failed;
  s->requests_cancelled = e->cancelled;
  s->requests_rejected = e->rejected;
  s->inflight_gauge = uint64_t(std::max<int32_t>(0, e->inflight()));
}
}  // namespace

MM_API int32_t mm_stats_get(mm_engine* engine, mm_stats* out) {
  MM_GUARD_BEGIN
  if (!engine || !out || out->struct_size < sizeof(uint32_t)) return MM_ERR_INVALID_ARGUMENT;
  const uint32_t sz = out->struct_size;
  mm_stats s;
  collect_stats(engine, &s);
  std::memcpy(out, &s, std::min<size_t>(sz, sizeof s));
  out->struct_size = sz;
  return MM_OK;
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_stats_json(mm_engine* engine, char* buf, size_t cap, size_t* len) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  mm_stats s;
  collect_stats(engine, &s);
  std::vector<std::shared_ptr<LoadedModel>> ms;
  {
    std::lock_guard<std::mutex> lk(engine->mu);
    for (auto& kv : engine->models) ms.push_back(kv.second);
  }
  std::sort(ms.begin(), ms.end(), [](auto& a, auto& b) { return a->id < b->id; });
  std::string o = "{";
  o += "\"lane\":" + vc::json::quote(engine->lane);
  o += ",\"models_loaded\":" + std::to_string(s.models_loaded);
  o += ",\"active_requests\":" + std::to_string(s.active_requests);
  o += ",\"active_sessions\":" + std::to_string(s.active_sessions);
  o += ",\"inflight\":" + std::to_string(s.inflight_gauge);
  o += ",\"requests_done\":" + std::to_string(s.requests_done);
  o += ",\"requests_failed\":" + std::to_string(s.requests_failed);
  o += ",\"requests_cancelled\":" + std::to_string(s.requests_cancelled);
  o += ",\"requests_rejected\":" + std::to_string(s.requests_rejected);
  o += ",\"device_arena_bytes\":" + std::to_string(s.device_arena_bytes);
  o += ",\"device_arena_used\":" + std::to_string(s.device_arena_used);
  o += ",\"models\":{";
  for (size_t k = 0; k < ms.size(); ++k) {
    o += (k ? "," : "") + vc::json::quote(ms[k]->name) + ":";
    const std::string sj = ms[k]->inst->stats_json();
    o += sj.empty() ? "{}" : sj;
  }
  o += "}}";
  return write_out(o, buf, cap, len);
  MM_GUARD_END(nullptr)
}

MM_API int32_t mm_metrics_text(mm_engine* engine, char* buf, size_t cap, size_t* len) {
  MM_GUARD_BEGIN
  if (!engine) return MM_ERR_INVALID_ARGUMENT;
  mm_stats s;
  collect_stats(engine, &s);
  std::string o;
  auto metric = [&](const char* name, const char* type, const char* help, uint64_t v) {
    o += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n" + name + " " +
         std::to_string(v) + "\n";
  };
  metric("multimodal_models_loaded", "gauge", "Models loaded on this engine.", uint64_t(s.models_loaded));
  metric("multimodal_inflight", "gauge", "Requests and sessions holding resources.", s.inflight_gauge);
  metric("multimodal_requests_done_total", "counter", "Requests finished OK.", s.requests_done);
  metric("multimodal_requests_failed_total", "counter", "Requests finished with an error.", s.requests_failed);
  metric("multimodal_requests_cancelled_total", "counter", "Requests cancelled or past their deadline.",
         s.requests_cancelled);
  metric("multimodal_requests_rejected_total", "counter", "Requests refused by admission (HTTP 429).",
         s.requests_rejected);
  metric("multimodal_device_arena_bytes", "gauge", "Device memory budget.", s.device_arena_bytes);
  metric("multimodal_device_arena_used_bytes", "gauge", "Device memory reserved.", s.device_arena_used);
  return write_out(o, buf, cap, len);
  MM_GUARD_END(nullptr)
}

}  // extern "C"
