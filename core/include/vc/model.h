// vc/model.h: the model plugin interface. A plugin (models/<model>/) registers one ModelPlugin; mm_model_load
// creates a ModelInstance from it. Plugins consume core interfaces and never patch the core.
//
// Registration: CMake generates builtin_models.cc from MM_MODELS; it calls, for every enabled models/<name>,
//   void mm_register_plugins_<name>(vc::ModelRegistry& registry);   (MM_DECLARE_PLUGINS(name) below)
// which adds that directory's plugin(s) with registry.add(). No static initialisers (they are dropped from static
// libraries).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vc/stage.h"
#include "vc/status.h"
#include "multimodal.h"

namespace vc {

struct LaneEntry;        // vc/registry.h
class ModelRegistry;     // vc/registry.h
class MemoryPlanner;     // vc/memory.h
class Conductor;         // vc/conductor.h

// One event a model publishes. The engine assigns seq numbers, routes it (per-request callback, engine sink or the
// poll queue) and owns the buffers until the consumer releases them.
struct EventRecord {
  int32_t kind = 0;       // mm_event_kind
  int32_t status = 0;
  int64_t at_ns = 0;      // 0 = stamped by the publisher
  int32_t segment_index = -1;
  int32_t phrase_index = -1;
  // AUDIO
  std::vector<uint8_t> data;
  int64_t sample_begin = -1;
  int32_t samples = 0;
  int32_t chunk_index = -1;
  int32_t is_final = 0;
  int32_t sample_rate = 0;
  // TRANSCRIPT
  std::string text;
  int64_t t0_ms = -1;
  int64_t t1_ms = -1;
  // TIMELINE / METRICS / HEADERS
  const char* name = nullptr;  // static storage
  std::string owned_name;     // copied from an event whose producer storage is temporary
  std::string fields_json;
  // DONE / VOICE_BUILT with an error
  bool has_error = false;
  mm_error error{};
  // VOICE_BUILT
  mm_voice_id voice = MM_INVALID_ID;
};

// Where a model sends events. `id` is the public request / session / job id the engine gave the model.
class EventSink {
 public:
  virtual ~EventSink() = default;
  virtual void publish(uint64_t id, EventRecord&& ev) = 0;
};

// What the engine hands a model with every submit / open.
struct RequestHandle {
  uint64_t id = 0;         // public id (generation-checked by the engine)
  uint64_t user_data = 0;
};

struct LoadContext {
  const mm_model_desc* desc = nullptr;
  const LaneEntry* lane_entry = nullptr;  // the resolved lanes.json entry
  std::string lane;
  std::string mode;
  std::string options_json;               // desc->options_json or "{}"
  int32_t device_kind = MM_DEVICE_CPU;
  int32_t device = 0;
  uint32_t engine_flags = 0;              // mm_config_flags
  EventSink* sink = nullptr;
  MemoryPlanner* memory = nullptr;
  Conductor* conductor = nullptr;         // nullptr for self-driven models
};

// A loaded model. Every method is called with the engine's id checks done; ids are public ids.
// Default implementations fail closed with MM_ERR_UNSUPPORTED.
class ModelInstance {
 public:
  virtual ~ModelInstance() = default;

  virtual void info(mm_model_info* out) const = 0;
  virtual std::string stats_json() const { return "{}"; }

  // TTS
  virtual Status tts_submit(const RequestHandle&, const mm_tts_params&) { return unsupported("tts"); }
  virtual Status tts_session_open(const RequestHandle&, const mm_tts_session_params&) { return unsupported("session"); }
  virtual Status tts_session_append(uint64_t, const char*, size_t) { return unsupported("session"); }
  virtual Status tts_session_commit(uint64_t) { return unsupported("session"); }
  virtual Status tts_session_done(uint64_t) { return unsupported("session"); }

  // Voices (ids are model-local; the engine wraps them into public mm_voice_id values)
  virtual Status voice_lookup(const char*, uint64_t*) { return Status::Error(MM_ERR_INVALID_VOICE, "no voices", "voice"); }
  virtual Status voice_info(uint64_t, mm_voice_info*) { return unsupported("voices"); }
  virtual Status voices_json(std::string*) { return unsupported("voices"); }
  virtual Status voice_prepare(uint64_t) { return Status::Ok(); }
  virtual Status voice_build(const RequestHandle&, const mm_voice_build_params&) { return unsupported("voice build"); }
  virtual Status voice_load(const void*, size_t, uint64_t*) { return unsupported("voice load"); }
  virtual Status voice_export(uint64_t, void*, size_t, size_t*) { return unsupported("voice export"); }
  virtual Status voice_evict(uint64_t) { return unsupported("voice evict"); }

  // ASR
  virtual Status asr_submit(const RequestHandle&, const mm_asr_params&) { return unsupported("asr"); }
  virtual Status asr_stream_open(const RequestHandle&, const mm_asr_params&) { return unsupported("asr stream"); }
  virtual Status asr_stream_feed(uint64_t, const void*, size_t) { return unsupported("asr stream"); }
  virtual Status asr_stream_finalize(uint64_t) { return unsupported("asr stream"); }

  // Cancellation (idempotent; the model still publishes the terminal DONE / VOICE_BUILT) and release.
  virtual Status cancel(uint64_t id, int32_t reason) = 0;
  virtual void release(uint64_t) {}
  // mm_model_share_device.
  virtual void share_device(bool /*shared*/) {}

  // Batching hooks
  virtual Status batch_policy_get(mm_batch_policy* out) const;
  virtual Status batch_policy_set(const mm_batch_policy&) { return unsupported("batch policy"); }

  // Stages for conductor-driven models. Self-driven models leave this empty.
  virtual StagePlan plan() { return {}; }

  // Called once before the instance is destroyed: stop, cancel everything, publish terminal events.
  virtual void shutdown() {}

 protected:
  static Status unsupported(const char* what) {
    return Status::Error(MM_ERR_UNSUPPORTED, std::string(what) + " is not supported by this model");
  }
};

inline Status ModelInstance::batch_policy_get(mm_batch_policy* out) const {
  const uint32_t sz = out->struct_size;
  *out = mm_batch_policy{};
  out->struct_size = sz;
  return Status::Ok();
}

// The factory of one model family.
class ModelPlugin {
 public:
  virtual ~ModelPlugin() = default;
  virtual const char* name() const = 0;       // lanes.json "model" key
  virtual int32_t task() const = 0;           // mm_task
  virtual uint32_t caps() const = 0;          // mm_model_caps the family can offer
  virtual bool gpl() const { return false; }  // true only for plugins built in the GPL distribution (Sano)
  virtual bool supports_metal() const { return false; }
  virtual Status load(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) = 0;
};

}  // namespace vc

// Each enabled models/<name> defines this function (plugin objects have static lifetime).
#define MM_DECLARE_PLUGINS(name) void mm_register_plugins_##name(::vc::ModelRegistry& registry)
