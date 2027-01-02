// lanes.json: parse, resolve, serialise; the built-in table; the plugin registry.
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "json_lite.h"
#include "vc/registry.h"

namespace vc {
class ModelRegistry;
}
void mm_register_builtin_models(vc::ModelRegistry& registry);  // generated: builtin_models.cc

namespace vc {

namespace {

constexpr const char* kSchema = "multimodal.lanes.v1";
constexpr const char* kLegacySchema = "voicecpp.lanes.v1";  // Published packs using the original schema name.

Status entry_from_json(const json::Value& v, size_t index, LaneEntry* e, std::vector<std::string>* warnings) {
  const std::string where = "entries[" + std::to_string(index) + "]";
  if (!v.is_object()) return Status::Error(MM_ERR_INVALID_ARGUMENT, where + " is not an object");
  static const char* kKnown[] = {"model", "lane", "mode", "backend", "tier", "precision", "evidence", "status",
                                 "reason", "options", "notes"};
  for (const auto& kv : v.obj) {
    bool known = false;
    for (const char* k : kKnown) known = known || kv.first == k;
    if (!known && warnings) warnings->push_back(where + ": unknown key '" + kv.first + "' ignored");
  }
  for (const char* req : {"model", "lane", "backend", "tier", "status"}) {
    const json::Value* f = v.get(req);
    if (!f || !f->is_string() || f->str.empty())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, where + ": missing string '" + req + "'");
  }
  e->model = v.string_or("model", "");
  e->lane = v.string_or("lane", "");
  e->mode = v.string_or("mode", "default");
  e->backend = v.string_or("backend", "");
  e->tier = v.string_or("tier", "");
  e->precision = v.string_or("precision", "");
  e->evidence = v.string_or("evidence", "");
  e->status = v.string_or("status", "");
  e->reason = v.string_or("reason", "");
  if (e->tier != "X" && e->tier != "P")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, where + ": tier must be \"X\" or \"P\"");
  if (e->status != "active" && e->status != "skipped" && e->status != "disabled" && e->status != "planned")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, where + ": status must be active|skipped|disabled|planned");
  if ((e->status == "skipped" || e->status == "disabled") && e->reason.empty())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, where + ": a skipped or disabled entry needs a reason");
  if (const json::Value* o = v.get("options")) {
    if (!o->is_object()) return Status::Error(MM_ERR_INVALID_ARGUMENT, where + ": options must be an object");
    e->options_json = json::dump(*o);
  }
  return Status::Ok();
}

}  // namespace

Status LanesTable::parse(std::string_view text, LanesTable* out, std::vector<std::string>* warnings) {
  json::Value root;
  std::string err;
  if (!json::parse(text, &root, &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "lanes.json: " + err);
  if (!root.is_object()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "lanes.json: top level must be an object");
  const auto schema = root.string_or("schema", "");
  if (schema != kSchema && schema != kLegacySchema)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("lanes.json: schema must be \"") + kSchema + "\"");
  const json::Value* entries = root.get("entries");
  if (!entries || !entries->is_array()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "lanes.json: missing entries[]");
  LanesTable t;
  for (size_t k = 0; k < entries->arr.size(); ++k) {
    LaneEntry e;
    Status s = entry_from_json(entries->arr[k], k, &e, warnings);
    if (!s.ok()) return s;
    for (const auto& prev : t.entries_)
      if (prev.model == e.model && prev.lane == e.lane && prev.mode == e.mode)
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "lanes.json: duplicate entry for (" + e.model + ", " + e.lane +
                                                          ", " + e.mode + ")");
    t.entries_.push_back(std::move(e));
  }
  *out = std::move(t);
  return Status::Ok();
}

Status LanesTable::load_file(const std::string& path, LanesTable* out, std::vector<std::string>* warnings) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return Status::Error(MM_ERR_INVALID_ARGUMENT, "cannot read lanes.json: " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str(), out, warnings);
}

const LaneEntry* LanesTable::resolve(std::string_view model, std::string_view lane, std::string_view mode) const {
  if (mode.empty()) mode = "default";
  const std::string_view lanes[] = {lane, "*"};
  const std::string_view modes[] = {mode, "default"};
  for (const auto l : lanes)
    for (const auto m : modes)
      for (const auto& e : entries_)
        if (e.model == model && e.lane == l && e.mode == m) return e.status == "active" ? &e : nullptr;
  return nullptr;
}

std::string LanesTable::to_json(const LaneEntry& e) {
  std::string o = "{";
  auto field = [&](const char* k, const std::string& v, bool comma = true) {
    o += json::quote(k);
    o += ':';
    o += json::quote(v);
    if (comma) o += ',';
  };
  field("model", e.model);
  field("lane", e.lane);
  field("mode", e.mode);
  field("backend", e.backend);
  field("tier", e.tier);
  field("precision", e.precision);
  field("evidence", e.evidence);
  field("status", e.status);
  field("reason", e.reason);
  o += "\"options\":" + (e.options_json.empty() ? std::string("{}") : e.options_json);
  o += '}';
  return o;
}

// The table compiled into the library. Tests check that its backend entries agree with config/lanes.json.
const LanesTable& LanesTable::builtin() {
  static const LanesTable table = [] {
    LanesTable t;
    auto add = [&](const char* model, const char* lane, const char* backend, const char* tier, const char* precision,
                   const char* evidence) {
      LaneEntry e;
      e.model = model;
      e.lane = lane;
      e.mode = "default";
      e.backend = backend;
      e.tier = tier;
      e.precision = precision;
      e.evidence = evidence;
      e.status = "active";
      t.entries_.push_back(std::move(e));
    };
    add("stub-tts", "*", "cpu-stub", "X", "fp32", "");
    add("stub-asr", "*", "cpu-stub", "X", "fp32", "");
    // IndicConformer uses the native ARM64 backend on Android and Apple silicon.
    add("indic-conformer", "android-arm64", "vcn-arm64", "X", "fp32", "");
#if defined(__APPLE__) && defined(__aarch64__)
    add("indic-conformer", "cpu-arm64", "vcn-arm64", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_KOKORO) || defined(__ANDROID__)
    // Android apps can use Kokoro on the CPU without supplying a lanes.json file.
    // The plugin's own defaults apply (fp32 direct conv); load options choose the Winograd row.
    add("kokoro", "android-arm64", "vcn-arm64", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_TINYASR)
    add("tinyasr", "cpu-x86_64", "tinyasr-ggml-cpu", "X", "int4", "");
    add("tinyasr", "cpu-arm64", "tinyasr-ggml-cpu", "X", "int4", "");
    add("tinyasr", "android-arm64", "tinyasr-ggml-cpu", "X", "int4", "");
    add("tinyasr", "metal", "tinyasr-ggml-metal", "P", "int4", "");
    add("tinyasr", "nvidia", "tinyasr-ggml-cuda", "P", "int4", "");
    add("tinyasr", "amd", "tinyasr-ggml-rocm", "P", "int4", "");
#endif
#if defined(MM_HAVE_MODEL_COHERE_ASR)
    // Cohere and Cohere Nano run on the shared ggml: its CPU backend on the CPU lanes, and Metal, CUDA and ROCm through ggml's GPU backends.
    add("cohere-transcribe-2.0", "cpu-x86_64", "cohere-asr-ggml-cpu", "X", "bf16", "");
    add("cohere-transcribe-2.0", "cpu-arm64", "cohere-asr-ggml-cpu", "X", "bf16", "");
    add("cohere-transcribe-2.0", "android-arm64", "cohere-asr-ggml-cpu", "X", "bf16", "");
    add("cohere-transcribe-2.0", "metal", "cohere-asr-ggml-metal", "X", "bf16", "");
    add("cohere-transcribe-2.0", "nvidia", "cohere-asr-ggml-cuda", "X", "bf16", "");
    add("cohere-transcribe-2.0", "amd", "cohere-asr-ggml-rocm", "X", "bf16", "");
    add("cohere-transcribe-2.0-nano", "cpu-x86_64", "cohere-asr-ggml-cpu", "X", "bf16", "");
    add("cohere-transcribe-2.0-nano", "cpu-arm64", "cohere-asr-ggml-cpu", "X", "bf16", "");
    add("cohere-transcribe-2.0-nano", "android-arm64", "cohere-asr-ggml-cpu", "X", "bf16", "");
    add("cohere-transcribe-2.0-nano", "metal", "cohere-asr-ggml-metal", "X", "bf16", "");
    add("cohere-transcribe-2.0-nano", "nvidia", "cohere-asr-ggml-cuda", "X", "bf16", "");
    add("cohere-transcribe-2.0-nano", "amd", "cohere-asr-ggml-rocm", "X", "bf16", "");
#endif
#if defined(MM_HAVE_MODEL_SMART_TURN)
    add("smart-turn", "cpu-x86_64", "smart-turn-ggml-cpu", "X", "fp32", "");
    add("smart-turn", "cpu-arm64", "smart-turn-ggml-cpu", "X", "fp32", "");
    add("smart-turn", "android-arm64", "smart-turn-ggml-cpu", "X", "fp32", "");
    add("smart-turn", "ios-arm64", "smart-turn-ggml-cpu", "X", "fp32", "");
    add("smart-turn", "nvidia", "smart-turn-ggml-cuda", "X", "fp32", "");
    add("smart-turn", "amd", "smart-turn-ggml-rocm", "X", "fp32", "");
    add("smart-turn", "metal", "smart-turn-ggml-metal", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_TINY_VOCA)
    add("tiny-voca", "cpu-x86_64", "tiny-voca-ggml-cpu", "P", "fp32", "");
    add("tiny-voca", "cpu-arm64", "tiny-voca-ggml-cpu", "P", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_AST_AUDIOSET)
    add("ast-audioset", "cpu-x86_64", "ast-audioset-ggml-cpu", "X", "fp32", "");
    add("ast-audioset", "cpu-arm64", "ast-audioset-ggml-cpu", "X", "fp32", "");
    add("ast-audioset", "metal", "ast-audioset-ggml-metal", "P", "fp32 (16-bit Metal matmul)", "");
    add("ast-audioset", "android-arm64", "ast-audioset-ggml-cpu", "X", "fp32", "");
    add("ast-audioset", "nvidia", "ast-audioset-ggml-cuda", "P", "fp32, fp16 attention K/V", "");
    add("ast-audioset", "amd", "ast-audioset-ggml-rocm", "P", "fp32, fp16 attention K/V", "");
#endif
#if defined(MM_HAVE_MODEL_NEMOTRON_DIAR)
    add("nemotron-3-diarization", "cpu-arm64", "nemotron-diar-ggml-cpu", "X", "fp32", "");
    add("nemotron-3-diarization", "metal", "nemotron-diar-ggml-metal", "X", "fp32", "");
    add("nemotron-3-diarization", "cpu-x86_64", "nemotron-diar-ggml-cpu", "X", "fp32", "");
    add("nemotron-3-diarization", "android-arm64", "nemotron-diar-ggml-cpu", "X", "fp32", "");
    add("nemotron-3-diarization", "nvidia", "nemotron-diar-ggml-cuda", "P", "fp32 (TF32 matmul), fp16 attention K/V", "");
    add("nemotron-3-diarization", "amd", "nemotron-diar-ggml-rocm", "X", "fp32, fp16 attention K/V", "");
#endif
#if defined(MM_HAVE_MODEL_ZONOS3)
    add("zonos3", "cpu-x86_64", "zonos3-ggml-cpu", "P", "checkpoint", "");
    add("zonos3", "cpu-arm64", "zonos3-ggml-cpu", "P", "checkpoint", "");
    add("zonos3", "android-arm64", "zonos3-ggml-cpu", "P", "checkpoint", "");
    add("zonos3", "metal", "zonos3-ggml-metal", "P", "checkpoint", "");
    add("zonos3", "nvidia", "zonos3-ggml-cuda", "P", "checkpoint", "");
    add("zonos3", "amd", "zonos3-ggml-rocm", "P", "checkpoint", "");
#endif
#if defined(MM_HAVE_MODEL_VOXCPM2)
    add("voxcpm2", "cpu-x86_64", "voxcpm2-ggml-cpu", "P", "checkpoint", "");
    add("voxcpm2", "cpu-arm64", "voxcpm2-ggml-cpu", "P", "checkpoint", "");
    add("voxcpm2", "android-arm64", "voxcpm2-ggml-cpu", "P", "checkpoint", "");
    add("voxcpm2", "metal", "voxcpm2-ggml-metal", "P", "checkpoint", "");
    add("voxcpm2", "nvidia", "voxcpm2-ggml-cuda", "P", "checkpoint", "");
    add("voxcpm2", "amd", "voxcpm2-ggml-rocm", "P", "checkpoint", "");
#endif
#if defined(MM_HAVE_MODEL_POKKA_MINI)
    add("pokka-mini", "cpu-x86_64", "pokka-mini-ggml-cpu", "P", "checkpoint", "");
    add("pokka-mini", "cpu-arm64", "pokka-mini-ggml-cpu", "P", "checkpoint", "");
    add("pokka-mini", "android-arm64", "pokka-mini-ggml-cpu", "P", "checkpoint", "");
    add("pokka-mini", "metal", "pokka-mini-ggml-metal", "P", "checkpoint", "");
    add("pokka-mini", "nvidia", "pokka-mini-ggml-cuda", "P", "checkpoint", "");
    add("pokka-mini", "amd", "pokka-mini-ggml-rocm", "P", "checkpoint", "");
#endif
#if defined(MM_HAVE_MODEL_NEMOTRON_ASR)
    add("nemotron-3.5-asr-streaming", "cpu-x86_64", "nemotron-asr-ggml-cpu", "X", "fp32", "");
    add("nemotron-3.5-asr-streaming", "cpu-arm64", "nemotron-asr-ggml-cpu", "X", "fp32", "");
    add("nemotron-3.5-asr-streaming", "metal", "nemotron-asr-ggml-metal", "P", "fp32 (16-bit Metal matmul)", "");
    add("nemotron-3.5-asr-streaming", "android-arm64", "nemotron-asr-ggml-cpu", "X", "fp32", "");
    add("nemotron-3.5-asr-streaming", "nvidia", "nemotron-asr-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("nemotron-3.5-asr-streaming", "amd", "nemotron-asr-ggml-rocm", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_CHATTERBOX)
    add("chatterbox", "cpu-x86_64", "chatterbox-ggml-cpu", "X", "fp32", "");
    add("chatterbox", "nvidia", "chatterbox-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("chatterbox", "amd", "chatterbox-ggml-rocm", "X", "fp32", "");
    add("chatterbox", "metal", "chatterbox-ggml-metal", "X", "fp32", "");
    add("chatterbox", "cpu-arm64", "chatterbox-ggml-cpu", "X", "fp32", "");
    add("chatterbox", "android-arm64", "chatterbox-ggml-cpu", "X", "fp32", "");
    add("chatterbox-multilingual", "cpu-x86_64", "chatterbox-ggml-cpu", "X", "fp32", "");
    add("chatterbox-multilingual", "nvidia", "chatterbox-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("chatterbox-multilingual", "amd", "chatterbox-ggml-rocm", "X", "fp32", "");
    add("chatterbox-multilingual", "metal", "chatterbox-ggml-metal", "X", "fp32", "");
    add("chatterbox-multilingual", "cpu-arm64", "chatterbox-ggml-cpu", "X", "fp32", "");
    add("chatterbox-multilingual", "android-arm64", "chatterbox-ggml-cpu", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_MOONSHINE_ASR)
    add("moonshine-streaming-tiny", "cpu-x86_64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-tiny", "nvidia", "moonshine-asr-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("moonshine-streaming-tiny", "amd", "moonshine-asr-ggml-rocm", "X", "fp32", "");
    add("moonshine-streaming-tiny", "metal", "moonshine-asr-ggml-metal", "X", "fp32", "");
    add("moonshine-streaming-tiny", "cpu-arm64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-tiny", "android-arm64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-small", "cpu-x86_64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-small", "nvidia", "moonshine-asr-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("moonshine-streaming-small", "amd", "moonshine-asr-ggml-rocm", "X", "fp32", "");
    add("moonshine-streaming-small", "metal", "moonshine-asr-ggml-metal", "X", "fp32", "");
    add("moonshine-streaming-small", "cpu-arm64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-small", "android-arm64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-medium", "cpu-x86_64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-medium", "nvidia", "moonshine-asr-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("moonshine-streaming-medium", "amd", "moonshine-asr-ggml-rocm", "X", "fp32", "");
    add("moonshine-streaming-medium", "metal", "moonshine-asr-ggml-metal", "X", "fp32", "");
    add("moonshine-streaming-medium", "cpu-arm64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
    add("moonshine-streaming-medium", "android-arm64", "moonshine-asr-ggml-cpu", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_QWEN3_ALIGNER)
    for (const char* lane : {"cpu-x86_64", "cpu-arm64", "android-arm64"}) add("qwen3-forced-aligner", lane, "qwen3-aligner-ggml-cpu", "X", "fp32", "");
    add("qwen3-forced-aligner", "metal", "qwen3-aligner-ggml-metal", "X", "fp32", "");
    add("qwen3-forced-aligner", "nvidia", "qwen3-aligner-ggml-cuda", "P", "fp32 (TF32 matmul)", "");
    add("qwen3-forced-aligner", "amd", "qwen3-aligner-ggml-rocm", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_WESPEAKER)
    add("wespeaker-resnet34-lm", "cpu-arm64", "wespeaker-cpu", "X", "fp32", "");
    add("wespeaker-resnet34-lm", "metal", "wespeaker-ggml-metal", "X", "fp32", "");
    add("wespeaker-resnet34-lm", "cpu-x86_64", "wespeaker-cpu", "X", "fp32", "");
    add("wespeaker-resnet34-lm", "android-arm64", "wespeaker-cpu", "X", "fp32", "");
    add("wespeaker-resnet34-lm", "nvidia", "wespeaker-ggml-cuda", "X", "fp32", "");
    add("wespeaker-resnet34-lm", "amd", "wespeaker-ggml-rocm", "X", "fp32", "");
#endif
#if defined(MM_HAVE_MODEL_PYANNOTE)
    add("pyannote-community-1", "cpu-x86_64", "pyannote-cpu", "X", "fp32", "");
    add("pyannote-community-1", "nvidia", "pyannote-ggml-cuda", "X", "fp32", "");
    add("pyannote-community-1", "cpu-arm64", "pyannote-cpu", "X", "fp32", "");
    add("pyannote-community-1", "metal", "pyannote-ggml-metal", "X", "fp32", "");
    add("pyannote-community-1", "android-arm64", "pyannote-cpu", "X", "fp32", "");
    add("pyannote-community-1", "amd", "pyannote-ggml-rocm", "X", "fp32", "");
#endif
    return t;
  }();
  return table;
}

ModelRegistry::ModelRegistry() = default;

ModelRegistry& ModelRegistry::instance() {
  static ModelRegistry* r = [] {
    auto* reg = new ModelRegistry();  // never destroyed: plugins have static lifetime
    mm_register_builtin_models(*reg);
    return reg;
  }();
  return *r;
}

void ModelRegistry::add(ModelPlugin* plugin) {
  if (!plugin) return;
  for (auto* p : plugins_)
    if (std::string_view(p->name()) == plugin->name()) return;
  plugins_.push_back(plugin);
}

ModelPlugin* ModelRegistry::find(std::string_view name) const {
  for (auto* p : plugins_)
    if (std::string_view(p->name()) == name) return p;
  return nullptr;
}

std::string detect_lane(int32_t device_kind, int32_t device) {
  (void)device;
  if (const char* env = std::getenv("MM_LANE"); env && *env) return env;
  switch (device_kind) {
    case MM_DEVICE_CUDA: return "nvidia";
    case MM_DEVICE_HIP: return "amd";
    case MM_DEVICE_METAL: return "metal";
    case MM_DEVICE_VULKAN: return "vulkan";
    default: break;
  }
#if defined(__ANDROID__)
  return "android-arm64";
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "cpu-arm64";
#else
  return "cpu-x86_64";
#endif
}

}  // namespace vc
