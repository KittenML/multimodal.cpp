// The generic Multimodal.cpp backend: serves any model plugin compiled into the core library (models/<name>/, loaded
// through the public C ABI core/include/multimodal.h). One mm_engine per configured device is shared by every model
// on it; each server model is one mm_model_load on that engine.
//
// Config (server JSON):
//   "engines": {"gpu0": {"device_kind": "cuda", "device": 0, "lane": null, "lanes_json": null, "cpuset": null,
//                        "threads_host": 0, "max_inflight": 0, "device_arena_bytes": 0, "flags": []}}
//   "models": [{"name": "kokoro", "backend": "multimodal", "engine": "gpu0", "plugin": "kokoro",
//               "pack": "packs/kokoro", "revision": null, "sha256": null, "mode": null,
//               "options": {}, "default_voice": "af_heart", "native_formats": null,
//               "max_inflight": 4, "max_queue": 2, "queue_timeout_ms": 10000}]
// "plugin" defaults to "name" and "engine" to "default" (device_kind auto, device 0).
//
// Threading: events arrive on the core's publisher thread through a per-request callback (mm_tts_params.on_event);
// the callback copies the bytes and hands them to the request's Sink, which only posts to the connection's strand,
// so the publisher thread never waits on a socket.
#include <atomic>
#include <cctype>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <unordered_map>
#include <utility>

#include "host.h"
#include "speech_input.h"
#include "util.h"
#include "vc/split_audio.h"
#include "vc/voice_alias.h"
#include "voice_detector.h"

namespace vc {
namespace {

std::mutex g_cfg_mu;
json g_engine_cfgs = json::object();
std::string g_default_lanes;  // --lanes-json or the installed share/multimodal/lanes.json; "" = the built-in table
std::mutex g_lost_mu;
std::function<void(const std::string&, const std::string&)> g_lost_hook;

Error from_vc(int32_t status, const mm_error* e) {
  const mm_error_info* info = mm_error_lookup(status);
  Error out;
  int http = e && e->http_status ? e->http_status : info->http_status;
  if (status == MM_ERR_AGAIN || status == MM_ERR_OVERLOADED) http = 429;
  out.code = e && e->code[0] ? e->code : (info->code ? info->code : "internal_error");
  out.param = e ? e->param : "";
  out.message = e && e->message[0] ? e->message : out.code;
  if (status == MM_ERR_UNSUPPORTED) {  // the plugin does not implement this option: a client error, fails closed
    http = 400;
    out.code = "unsupported_parameter";
  } else if (status == MM_ERR_NOT_READY) {
    http = 503;
    out.code = "service_unavailable";
  } else if (status < 100 && http != 429) {  // other internal codes are never shown to a client as such
    http = 500;
    out.code = "internal_error";
    out.param.clear();
  }
  if (http == 0) http = 500;
  out.http = http;
  out.status = http == 429                ? MM_ERR_OVERLOADED
               : http == 503              ? MM_ERR_SERVICE_UNAVAILABLE
               : (http >= 400 && http < 500) ? MM_ERR_INVALID_REQUEST
                                          : MM_ERR_INTERNAL;
  out.type = http == 429 ? "rate_limit_error" : http >= 500 ? "server_error" : "invalid_request_error";
  return out;
}

json error_json(const Error& e) {
  json j = e.to_json();
  j["http"] = e.http;
  return j;
}

int32_t mm_format_of(const std::string& f) {
  if (f == "pcm") return MM_FORMAT_PCM;
  if (f == "wav") return MM_FORMAT_WAV;
  if (f == "mp3") return MM_FORMAT_MP3;
  if (f == "opus") return MM_FORMAT_OPUS;
  if (f == "aac") return MM_FORMAT_AAC;
  if (f == "flac") return MM_FORMAT_FLAC;
  return -1;
}

// ------------------------------------------------------------------------------------------- engines
struct Engine {
  std::string key;
  mm_engine* e = nullptr;
  ~Engine() {
    if (e) mm_engine_destroy(e);
  }
};

std::mutex g_engines_mu;
std::map<std::string, std::weak_ptr<Engine>> g_engines;

std::shared_ptr<Engine> engine_for(const std::string& key, std::string* err) {
  std::lock_guard<std::mutex> lk(g_engines_mu);
  if (auto it = g_engines.find(key); it != g_engines.end())
    if (auto sp = it->second.lock()) return sp;
  json ec = json::object();
  {
    std::lock_guard<std::mutex> lk2(g_cfg_mu);
    if (g_engine_cfgs.contains(key)) ec = g_engine_cfgs[key];
    else if (key != "default") {
      *err = "engine \"" + key + "\" is not defined under \"engines\"";
      return nullptr;
    }
  }
  if (!ec.is_object()) {
    *err = "engine \"" + key + "\" must be a JSON object";
    return nullptr;
  }
  const auto kind = ec.find("device_kind");
  constexpr const char* device_help = "Use auto, cpu, cuda, hip (ROCm), metal or vulkan.";
  if (kind != ec.end() && !kind->is_string()) {
    *err = "engine \"" + key + "\": device_kind must be a string. " + device_help;
    return nullptr;
  }
  const std::string dk = kind == ec.end() ? "auto" : kind->get<std::string>();
  const int32_t device_kind = dk == "cuda" ? MM_DEVICE_CUDA : dk == "hip" ? MM_DEVICE_HIP
                              : dk == "cpu" ? MM_DEVICE_CPU : dk == "metal" ? MM_DEVICE_METAL
                              : dk == "vulkan" ? MM_DEVICE_VULKAN : MM_DEVICE_AUTO;
  if (device_kind == MM_DEVICE_AUTO && dk != "auto") {
    *err = "engine \"" + key + "\": unknown device_kind \"" + dk + "\". " + device_help;
    return nullptr;
  }
  // Strings the config struct points at must outlive mm_engine_create only.
  std::string lanes = ec.contains("lanes_json") && ec["lanes_json"].is_string() ? ec["lanes_json"].get<std::string>() : "";
  if (lanes.empty()) {
    std::lock_guard<std::mutex> lk2(g_cfg_mu);
    lanes = g_default_lanes;  // most plugins' lane entries live in config/lanes.json, not the core's built-in table
  }
  const std::string lane = ec.contains("lane") && ec["lane"].is_string() ? ec["lane"].get<std::string>() : "";
  const std::string cpuset = ec.contains("cpuset") && ec["cpuset"].is_string() ? ec["cpuset"].get<std::string>() : "";
  mm_engine_config c{};
  c.struct_size = sizeof(c);
  c.abi_version = MM_ABI_VERSION;
  c.device_kind = device_kind;
  c.device = ec.value("device", 0);
  c.lanes_json = lanes.empty() ? nullptr : lanes.c_str();
  c.lane = lane.empty() ? nullptr : lane.c_str();
  c.cpuset = cpuset.empty() ? nullptr : cpuset.c_str();
  c.threads_host = ec.value("threads_host", 0);
  c.max_inflight = ec.value("max_inflight", 0);
  c.device_arena_bytes = ec.value("device_arena_bytes", uint64_t(0));
  c.host_arena_bytes = ec.value("host_arena_bytes", uint64_t(0));
  c.min_free_device_bytes = ec.value("min_free_device_bytes", uint64_t(0));
  for (const auto& f : ec.value("flags", json::array())) {
    const std::string s = f.is_string() ? f.get<std::string>() : "";
    if (s == "lab") c.flags |= MM_CFG_LAB;
    else if (s == "timeline") c.flags |= MM_CFG_TIMELINE_ALLOWED;
    else if (s == "no_graphs") c.flags |= MM_CFG_NO_GRAPHS;
    else if (s == "spin_keepwarm") c.flags |= MM_CFG_SPIN_KEEPWARM;
    else if (s == "deterministic_commit") c.flags |= MM_CFG_DETERMINISTIC_COMMIT;
    else {
      *err = "engine " + key + ": unknown flag \"" + s + "\"";
      return nullptr;
    }
  }
  auto sp = std::make_shared<Engine>();
  sp->key = key;
  mm_error e{};
  const int32_t st = mm_engine_create(&c, &sp->e, &e);
  if (st != MM_OK) {
    *err = "mm_engine_create(" + key + ") failed (" + std::to_string(st) + "): " + e.message;
    sp->e = nullptr;
    return nullptr;
  }
  g_engines[key] = sp;
  return sp;
}

// ------------------------------------------------------------------------------------------- backend
class VcBackend final : public Backend {
 public:
  ~VcBackend() override { shutdown(); }

  bool init(const std::string& name, const json& cfg, std::string* err) {
    name_ = name;
    plugin_ = cfg.value("plugin", name);
    engine_ = engine_for(cfg.value("engine", std::string("default")), err);
    if (!engine_) return false;
    auto str = [&](const char* k) {
      return cfg.contains(k) && cfg[k].is_string() ? cfg[k].get<std::string>() : std::string();
    };
    const std::string pack = str("pack"), rev = str("revision"), sha = str("sha256"), mode = str("mode");
    const std::string opts = cfg.contains("options") ? cfg["options"].dump() : std::string();
    mm_model_desc d{};
    d.struct_size = sizeof(d);
    d.name = plugin_.c_str();
    d.pack = pack.empty() ? nullptr : pack.c_str();
    d.revision = rev.empty() ? nullptr : rev.c_str();
    d.sha256 = sha.empty() ? nullptr : sha.c_str();
    d.mode = mode.empty() ? nullptr : mode.c_str();
    d.options_json = opts.empty() ? nullptr : opts.c_str();
    d.priority_class = cfg.value("priority_class", 0);
    d.device_bytes_budget = cfg.value("device_bytes_budget", uint64_t(0));
    mm_error e{};
    const int64_t t0 = now_ns();
    int32_t st = mm_model_load(engine_->e, &d, &model_, &e);
    if (st != MM_OK) {
      *err = "mm_model_load(" + plugin_ + ") failed (" + std::to_string(st) + " " + e.code + "): " + e.message;
      model_ = 0;
      return false;
    }
    load_ms_ = double(now_ns() - t0) / 1e6;
    info_ = mm_model_info{};
    info_.struct_size = sizeof(info_);
    if (mm_model_info_get(engine_->e, model_, &info_) != MM_OK) {
      *err = "mm_model_info_get failed";
      return false;
    }
    rate_ = info_.sample_rate > 0 ? info_.sample_rate : 24000;
    max_input_chars_ = cfg.value("max_input_chars", size_t(50000));
    max_chunk_chars_ = cfg.value("max_chunk_chars", size_t(0));
    upload_part_s_ = cfg.value("upload_part_s", 0);
    expression_tags_ = cfg.value("expression_tags", plugin_ == "kitten2" || plugin_ == "kitten-tts-2-gguf");
    parts_go_on_ = cfg.value("parts_go_on", plugin_ == "qwen3-tts-design-native");
    default_voice_ = str("default_voice");
    asr_precision_selector_ = str("precision_selector");
    effective_ = {{"model", name_}, {"model_revision", info_.revision}, {"engine_version", MM_GIT_SHA}};
    for (const char* key : {"dtype", "quant"}) {
      const auto value = str(key);
      if (!value.empty()) effective_[key] = value;
    }
    if (cfg.contains("native_formats") && cfg["native_formats"].is_array()) {
      for (const auto& f : cfg["native_formats"]) native_.insert(f.get<std::string>());
      native_fixed_ = true;
    }
    if (info_.task == MM_TASK_TTS) {
      std::vector<char> buf(1 << 16);
      size_t len = 0;
      st = mm_voices_json(engine_->e, model_, buf.data(), buf.size(), &len);
      if (st == MM_ERR_TOO_SMALL) {
        buf.resize(len);
        st = mm_voices_json(engine_->e, model_, buf.data(), buf.size(), &len);
      }
      if (st == MM_OK) {
        try {
          voices_ = json::parse(buf.data());
        } catch (...) {
          voices_ = json::array();
        }
      }
      if (!default_voice_.empty()) {
        mm_voice_id v = 0;
        mm_error ve{};
        if (mm_voice_lookup(engine_->e, model_, default_voice_.c_str(), &v, &ve) != MM_OK) {
          *err = "default voice " + default_voice_ + " not found in " + plugin_;
          return false;
        }
        std::lock_guard<std::mutex> lk(voices_mu_);
        voice_ids_[default_voice_] = v;
      }
    }
    return true;
  }

  std::string kind() const override { return info_.task == MM_TASK_ASR ? "asr" : "tts"; }

  json info() const override {
    const uint32_t caps = info_.caps;
    json j = {{"backend", "multimodal"},
              {"plugin", plugin_},
              {"engine", engine_ ? engine_->key : ""},
              {"sample_rate", rate_},
              {"precision_tier", info_.precision_tier == MM_TIER_P ? "P" : "X"},
              {"engine_backend", info_.backend},
              {"lane", info_.lane},
              {"mode", info_.mode},
              {"revision", info_.revision},
              {"sha256", info_.sha256},
              {"evidence", info_.evidence},
              {"device_bytes", info_.device_bytes},
              {"host_bytes", info_.host_bytes},
              {"load_ms", load_ms_},
              {"max_input_chars", max_input_chars_},
              {"sessions", (caps & MM_CAP_TEXT_SESSIONS) != 0},
              {"streaming_audio", (caps & MM_CAP_STREAM_AUDIO_OUT) != 0},
              {"batch_invariant", (caps & MM_CAP_BATCH_INVARIANT) != 0},
              {"seeded_determinism", (caps & MM_CAP_SEEDED_DETERMINISM) != 0},
              {"word_timestamps", (caps & MM_CAP_WORD_TIMESTAMPS) != 0},
              {"build", json::parse(mm_build_info(), nullptr, false)}};
    if (info_.task == MM_TASK_ASR) j["streaming_input"] = (caps & MM_CAP_AUDIO_STREAM_IN) != 0;
    if (info_.task == MM_TASK_TTS) {
      j["reference_audio"] = (caps & MM_CAP_TTS_REFERENCE_AUDIO) != 0;
      j["response_formats"] = {"pcm", "wav", "mp3", "opus", "aac", "flac"};
      j["stream_formats"] = {"audio", "sse", "ndjson"};
      j["voices"] = voices_;
      if (!default_voice_.empty()) j["default_voice"] = default_voice_;
      std::lock_guard<std::mutex> lk(fmt_mu_);
      j["native_formats"] = json(std::vector<std::string>(native_.begin(), native_.end()));
    }
    return j;
  }

  json stats() override {
    mm_stats s{};
    s.struct_size = sizeof(s);
    if (!engine_ || mm_stats_get(engine_->e, &s) != MM_OK) return json::object();
    // Engine-wide numbers (shared by the models of one engine), labelled by the engine key in /metrics.
    return json{{"engine_key", engine_->key},
                {"models_loaded", s.models_loaded},
                {"active_requests", s.active_requests},
                {"queued_requests", s.queued_requests},
                {"active_sessions", s.active_sessions},
                {"live_rows", s.live_rows},
                {"device_arena_bytes", s.device_arena_bytes},
                {"device_arena_used", s.device_arena_used},
                {"host_arena_used", s.host_arena_used},
                {"requests_done", s.requests_done},
                {"requests_failed", s.requests_failed},
                {"requests_cancelled", s.requests_cancelled},
                {"requests_rejected", s.requests_rejected},
                {"steps", s.steps},
                {"inflight_gauge", s.inflight_gauge}};
  }

  // Whether the plugin encodes `fmt` itself; otherwise the server wraps PCM (wav) or encodes (the others).
  bool native_format(const std::string& fmt) {
    if (fmt == "pcm") return true;
    std::lock_guard<std::mutex> lk(fmt_mu_);
    if (native_fixed_) return native_.count(fmt) != 0;
    if (refused_.count(fmt)) return false;
    return true;  // try it once; a refusal is remembered (submit_tts)
  }

  Error start_tts(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    // VoxCPM2 can only redo a runaway answer that it has not sent, so it streams when the request asks for that.
    if (plugin_ == "voxcpm2" && p.stream && !p.stream_asked && p.stream_format != "sse") {
      TtsParams whole = p;
      whole.stream = false;
      return start_tts(whole, std::move(sink), handle);
    }
    Error e = start_speech(p, std::move(sink), handle);
    if (e.http == 400) e.param = speech_refused_field(e.param, e.message, p.sampler, p.control);
    return e;
  }

  Error start_speech(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* handle) {
    if (stopping_) return unavailable_error("model is shutting down");
    const bool ggml_custom = plugin_ == "qwen3-tts-custom";
    if (!p.instructions.empty() && !ggml_custom && plugin_ != "qwen3-tts-custom-native" &&
        plugin_ != "qwen3-tts-design-native" && plugin_ != "voxcpm2")
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "this model takes no instructions: leave the field out, or use a model that does, such as "
                         "OmniVoice or Qwen3-TTS CustomVoice",
                         "instructions");
    if (p.control.contains("x_vector_only_mode") && plugin_ != "qwen3-tts-base" && plugin_ != "qwen3-tts-base-native")
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "x_vector_only requires Qwen3-TTS Base", "x_vector_only");
    if (p.control.contains("reference_audio_b64") && !(info_.caps & MM_CAP_TTS_REFERENCE_AUDIO))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "this model does not accept a per-request reference", "reference_audio_b64");
    json effective;
    if (p.benchmark_rate != 0) {
      if (p.benchmark_rate != rate_)
        return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_sample_rate", "sample_rate must match the model's output",
                           "sample_rate");
      effective = effective_;
      if (!p.seed)
        return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_seed", "NDJSON requires a seed", "seed");
      effective["seed"] = *p.seed;
      if (!p.voice.empty()) effective["voice"] = p.voice;
      else if (!default_voice_.empty()) effective["voice"] = default_voice_;
      for (const auto& [key, expected] : p.benchmark_settings.items()) {
        if (!effective.contains(key) || effective[key] != expected)
          return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_setting",
                             "setting is unsupported or does not match the loaded model: " + key, key);
      }
    }
    auto req = std::make_shared<Req>();
    if (Error e = split_marks(p.input, p.voice, &req->pieces, &req->pauses, &req->voices, expression_tags_)) return e;
    for (const auto& voice : req->voices) {
      mm_voice_id known = 0;
      if (Error e = voice_id(voice, &known)) return e;
    }
    if (max_chunk_chars_) split_long(p.input, max_chunk_chars_, p.voice, &req->pieces, &req->pauses, &req->voices);
    req->self = this;
    req->sink = std::move(sink);
    req->chars = p.input.size();
    req->tts = true;
    req->effective = std::move(effective);
    req->rate = rate_;
    req->format = p.response_format;
    req->headers = json{{"format", p.response_format}, {"sample_rate", rate_}, {"model", name_},
                        {"content_type", content_type_for(p.response_format, p.stream_format == "sse")}};
    if (req->pieces.empty()) return submit_text(req, p, p.input, handle);
    req->speech = p;
    // A tag anywhere counts for the whole text, and the model sees one part at a time. A client's own choice stands.
    if (expression_tags_ && has_expression(p.input) && !req->speech.control.contains("emotion"))
      req->speech.control["emotion"] = true;
    // Without a seed Qwen3-TTS and VoxCPM2 draw one for each call; the parts of one text are spoken with the same one.
    if (!p.seed && (plugin_ == "voxcpm2" || (plugin_.starts_with("qwen3-tts-") && plugin_.ends_with("-native"))))
      req->speech.seed = std::random_device{}();
    req->going_on = parts_go_on_ && req->pieces.size() > 1;
    return submit_piece(req, handle);
  }

  Error start_asr(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    return submit_asr(std::move(p), std::move(sink), handle, false);
  }

  Error start_asr_stream(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (!(info_.caps & MM_CAP_AUDIO_STREAM_IN)) return Backend::start_asr_stream(std::move(p), std::move(sink), handle);
    return submit_asr(std::move(p), std::move(sink), handle, true);
  }

  Error feed_asr_stream(uint64_t h, const void* pcm, size_t bytes) override {
    const auto req = live_request(h);
    if (!req) return Error::make(MM_ERR_INVALID_HANDLE, 404, "session_not_found", "the session is not open");
    std::lock_guard<std::mutex> turn(req->submitting);
    const auto* samples = static_cast<const float*>(pcm);
    auto& arrived = req->finder ? req->unheard : req->waiting;
    arrived.insert(arrived.end(), samples, samples + bytes / sizeof(float));
    req->bytes_in += bytes;
    if (req->finder) find_turns(*req);
    size_t ahead = req->waiting.size() + req->unheard.size();
    for (const Turn& later : req->turns) ahead += later.pcm.size();
    if (ahead > kMaxAhead)
      return Error::make(MM_ERR_AUDIO_TOO_LONG, 400, "audio_too_long",
                         "the audio is more than 10 minutes ahead of the model; send it more slowly", "audio");
    return feed_part(*req);
  }

  Error finalize_asr_stream(uint64_t h) override {
    const auto req = live_request(h);
    if (!req) return Error::make(MM_ERR_INVALID_HANDLE, 404, "session_not_found", "the session is not open");
    std::lock_guard<std::mutex> turn(req->submitting);
    req->ended = true;
    if (req->finder) find_turns(*req);
    if (req->open) return feed_part(*req);
    // Nothing came after the part that is ending.
    if (req->turns.empty() && (req->turn_done || req->waiting.size() <= kOverlap)) req->cut = false;
    return {};
  }

  // How many seconds of audio the model takes at once. KittenASR takes several chunks of an upload, but only one of up
  // to 60 seconds when its text is wanted while it grows. Then short pieces also let other requests in between.
  int32_t at_once(bool growing) const {
    return growing && plugin_.starts_with("kitten-asr-") ? std::min(info_.max_audio_s, 60) : info_.max_audio_s;
  }

  // Moonshine cuts a live stream of any length itself, at a pause or its quietest point. A second cut here, over its
  // own, can fall inside a word, which the parts on both sides then write.
  bool cuts_live_itself() const { return plugin_.starts_with("moonshine-"); }

  Error submit_asr(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* handle, bool stream) {
    if (stopping_) return unavailable_error("model is shutting down");
    // Whisper, Cohere Transcribe and TinyASR decode with a beam.
    const bool cohere = plugin_.starts_with("cohere-transcribe-");
    const bool beam = plugin_ == "whisper-turbo" || plugin_ == "tinyasr" || cohere;
    if (!beam && p.beam_size != 0)
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "this model does not support the Whisper decoding options", "beam_size");
    if (p.beam_size > 8 && plugin_ != "tinyasr")
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_beam_size",
                         "beam_size must be an integer from 0 (default) to 8 (1 is greedy)", "beam_size");
    const bool wespeaker = plugin_.starts_with("wespeaker-");
    // For every model but WeSpeaker, vad cuts the recording into the stretches with speech, each transcribed by itself.
    // WeSpeaker gets the whole recording and, from the server, the times of its speech.
    const bool speech_only = p.vad.value_or(false) && !wespeaker;
    // A diarizer finds speech itself and must hear a recording whole: cut into parts, it loses who is who.
    const bool pyannote = plugin_.starts_with("pyannote-");
    if (speech_only && (plugin_ == "nemotron-3-diarization" || pyannote))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter", "this model finds speech itself: leave vad off",
                         "vad");
    // Parts of a live session would each give an embedding, joined as if they were text.
    if (stream && wespeaker)
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "a speaker embedding needs the whole recording: no stream or live session", "stream");
    // pyannote clusters the speakers of the whole recording, so it has no answer before the end.
    if (stream && pyannote)
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "speaker diarization needs the whole recording: no stream or live session", "stream");
    // Whisper can also look for speech itself, with the load option vad_model.
    if (p.vad && !speech_only && plugin_ == "whisper-turbo") p.control["vad"] = false;
    auto req = std::make_shared<Req>();
    req->self = this;
    req->sink = std::move(sink);
    req->tts = false;
    req->asr_stream = req->open = stream;
    req->input_samples = p.pcm.size();
    if (p.detector) req->finder.emplace(*p.detector, p.pause, p.vad_threshold);
    // KittenASR cuts a recording itself when max_chunk_sec says how.
    // Live talks get the model between the parts of an upload, so serve asks for short parts where they share it.
    const int32_t most = at_once(p.partial_text);
    const size_t limit = stream || p.control.contains("max_chunk_sec") ? 0
                         : size_t(upload_part_s_ ? std::min(most, upload_part_s_) : most) * 16000;
    const bool too_long = limit && p.sample_rate == 16000 && p.pcm.size() > limit;
    if ((too_long || speech_only) && p.control.contains("align_text"))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "align_text needs the whole recording at once, without vad", "align_text");
    if ((too_long || speech_only) && p.control.contains("reference_transcript"))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "reference_transcript needs the whole recording at once, without vad", "reference_transcript");
    if (too_long || (speech_only && !stream)) {
      // In parts of 60 seconds Parakeet can leave out long stretches of speech, so a longer recording gets parts of 30.
      const size_t part = plugin_ == "parakeet" && too_long ? std::min<size_t>(limit, 30 * 16000) : limit;
      std::vector<AudioPiece> stretches{{0, p.pcm.size()}};
      if (speech_only) stretches = std::move(p.speech);
      for (const auto& [from, to] : stretches)
        for (const auto& [begin, end] : split_audio(std::span<const float>(p.pcm).subspan(from, to - from),
                                                    part ? part : to - from, std::min<size_t>(part / 2, 10 * 16000)))
          req->pieces.push_back({from + begin, from + end});
      req->asr = std::move(p);
      req->want_words = req->asr.word_timestamps;
      if (!req->pieces.empty()) return submit_piece(req, handle);
      mm_event silent{};  // nobody speaks: an empty text, without asking the model
      silent.kind = MM_EVENT_DONE;
      silent.status = MM_OK;
      route(*req, silent);
      return {};
    }
    // Cohere, KittenASR, Nemotron, Moonshine and Qwen3-ForcedAligner copy PCM in asr_submit. Other plugins may read it asynchronously.
    std::vector<float> submitted_pcm;
    const bool copies_pcm = cohere || plugin_.starts_with("kitten-asr-") || plugin_.starts_with("nemotron-") ||
                            plugin_.starts_with("moonshine-") || plugin_ == "qwen3-forced-aligner" || pyannote;
    if (copies_pcm) submitted_pcm.swap(p.pcm);
    req->asr = std::move(p);
    req->want_words = req->asr.word_timestamps;
    return submit_audio(req, copies_pcm ? submitted_pcm : req->asr.pcm, handle);
  }

  bool supports_sessions() const override { return (info_.caps & MM_CAP_TEXT_SESSIONS) != 0; }

  Error session_open(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (stopping_) return unavailable_error("model is shutting down");
    if (!p.instructions.empty())
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "instructions require the HTTP speech route with a compatible model", "instructions");
    if (p.control.contains("x_vector_only_mode"))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "x_vector_only requires the HTTP speech route with Qwen3-TTS Base", "x_vector_only");
    if (p.control.contains("reference_audio_b64"))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "per-request reference audio requires the HTTP speech route", "reference_audio_b64");
    if (p.response_format != "pcm")
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_response_format",
                         "WebSocket sessions stream raw pcm (s16le mono at the model's sample rate)", "response_format");
    mm_tts_session_params sp{};
    sp.struct_size = sizeof(sp);
    sp.model = model_;
    if (Error e = voice_id(p.voice, &sp.voice)) return e;
    sp.language = p.language.empty() ? nullptr : p.language.c_str();
    sp.request_id = p.request_id.empty() ? nullptr : p.request_id.c_str();
    if (p.seed) {
      sp.flags |= MM_REQ_SEED;
      sp.seed = *p.seed;
    }
    if (Error e = fill_sampler(p.sampler, &sp.sampler)) return e;
    sp.speed = p.speed;
    sp.format = MM_FORMAT_PCM;
    sp.deadline_ns = p.deadline_ns;
    sp.on_event = &VcBackend::on_event_cb;
    auto req = std::make_shared<Req>();
    req->self = this;
    req->sink = std::move(sink);
    req->tts = true;
    req->rate = rate_;
    req->format = "pcm";
    req->headers = json{{"format", "pcm"}, {"sample_rate", rate_}, {"model", name_}, {"encode", ""},
                        {"content_type", "audio/pcm"}};
    sp.on_event_user = req.get();
    mm_session_id id = 0;
    if (Error e = submit(req, [&](mm_error* ve) { return mm_tts_session_open(engine_->e, &sp, &id, ve); }, &id))
      return e;
    *handle = id;
    return {};
  }

  Error session_append(uint64_t h, const std::string& text) override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = by_id_.find(h); it != by_id_.end()) it->second->chars += text.size();
    }
    mm_error e{};
    const int32_t st = mm_tts_session_append(engine_->e, h, text.data(), text.size(), &e);
    return st == MM_OK ? Error{} : from_vc(st, &e);
  }
  Error session_commit(uint64_t h) override {
    mm_error e{};
    const int32_t st = mm_tts_session_commit(engine_->e, h, &e);
    return st == MM_OK ? Error{} : from_vc(st, &e);
  }
  Error session_done(uint64_t h) override {
    mm_error e{};
    const int32_t st = mm_tts_session_done(engine_->e, h, &e);
    return st == MM_OK ? Error{} : from_vc(st, &e);
  }

  void share_device(bool shared) override {
    if (engine_ && model_) mm_model_share_device(engine_->e, model_, shared);
  }

  void cancel(uint64_t h, int reason) override {
    if (!engine_ || !model_) return;
    const int32_t why = reason == 1 ? MM_CANCEL_DEADLINE : reason == 2 ? MM_CANCEL_SHUTDOWN : MM_CANCEL_REQUEST;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& [raw, req] : live_) {
        if (req->handle != h) continue;
        req->cancelled = why;
        h = req->id;
        break;
      }
    }
    mm_cancel(engine_->e, h, why);
  }

  void shutdown() override {
    if (stopping_.exchange(true)) return;
    if (engine_ && model_) {
      // Unload cancels this model's requests and delivers their terminal events (through on_event_cb) first.
      mm_model_unload(engine_->e, model_);
      model_ = 0;
    }
    std::unordered_map<Req*, std::shared_ptr<Req>> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      left.swap(live_);
      by_id_.clear();
    }
    for (auto& [p, r] : left)
      if (!r->done.exchange(true))
        r->sink->on_done(MM_ERR_CANCELLED,
                         error_json(Error::make(MM_ERR_CANCELLED, 503, "shutdown", "server shutting down")));
    // engine_ stays referenced until this backend is destroyed (stats() may still read it); the last model of an
    // engine destroys it.
  }

 private:
  // What one person says in a live session until they pause.
  struct Turn {
    size_t start = 0;        // the sample at which it begins
    std::vector<float> pcm;  // what no part has taken yet
    bool over = false;
  };

  struct Req {
    VcBackend* self = nullptr;
    std::shared_ptr<Sink> sink;
    uint64_t id = 0;
    bool tts = true, headers_sent = false, want_words = false, asr_stream = false;
    bool finished = false;  // DONE seen by the callback (guarded by VcBackend::mu_)
    std::atomic<bool> done{false};
    int rate = 24000;
    std::atomic<size_t> chars{0};  // sessions append from the server thread
    std::atomic<size_t> bytes_in{0};
    size_t input_samples = 0;
    int64_t samples = 0, bytes = 0;
    std::string format;
    json headers, metrics, effective;
    AsrParams asr;
    std::string text;
    json segments = json::array(), words = json::array();
    json segment_words = json::array();  // how many of `words` each segment brought
    json frame_probabilities;  // null unless the model reports them
    json frame_embeddings;     // null unless asked for
    std::string language;
    // A recording longer than the model takes at once is cut at quiet moments, and its pieces run in turn as one
    // request. shortcut: one at a time, run them together when a model that batches needs the speed.
    std::vector<AudioPiece> pieces;
    size_t next = 0;                   // the piece after the running one
    uint64_t handle = 0;               // the first piece's id, which the host cancels by
    std::optional<int32_t> cancelled;  // guarded by VcBackend::mu_
    std::mutex submitting;             // held until a piece's id is known, so that the next one waits for it
    // A text with pauses or several voices is spoken the same way, part by part.
    TtsParams speech;
    std::vector<double> pauses;        // the silence before each part, and after the last
    std::vector<std::string> voices;   // of each part
    double wait = 0;                   // the silence that comes before the next sound
    std::string held;                  // the sound of all parts, if the client wants it at once
    bool going_on = false;             // VoiceDesign: later parts go on from the first, whose sound is kept
    std::string first_sound;
    double offset_s = 0;               // where the running piece starts
    std::string before;                // the text of the pieces before it
    bool piece_text = false;           // text of the running piece was sent
    // Live audio longer than the model takes at once is cut the same way, while it comes. The next part starts when the
    // text of the one before it is there.
    std::vector<float> waiting;        // the audio that no part has taken yet, after the last that one took
    size_t fed = 0;                    // how much of it the running part took
    LiveCut live;                      // where the running part ends
    size_t start = 0;                  // the sample at which it began
    int64_t committed_ms = 0;          // the audio whose text a model that cuts itself last committed
    bool open = false;                 // it takes more audio
    bool ended = false;                // no more audio comes
    std::atomic<bool> cut{false};      // another part follows
    std::atomic<bool> early{false};    // the model shows text before a part ends
    // With vad, the model hears only the turns, and each one ends a part.
    std::optional<SpeechFinder> finder;
    std::vector<float> unheard;        // audio that is not in a turn, or not yet
    size_t looked = 0;                 // the sample up to which the finder knows it
    size_t unheard_at = 0;             // the sample at which it begins
    std::deque<Turn> turns;            // the first is the running part's, if that one has not taken all of it
    bool in_turn = false;              // the running part has audio of a turn
    bool turn_over = false;            // and that turn has no more
    std::atomic<bool> turn_done{false};  // the running part is the last one of its turn
    std::atomic<bool> unused{false};   // nobody spoke any more: the open part was cancelled without audio
    size_t turn_text = 0;              // where the text of the turn begins
    double turn_start = 0;             // in seconds
  };
  static constexpr size_t kOverlap = 3200;               // a part starts in the quiet that ended the one before it
  static constexpr int32_t kLatePart = 20;               // seconds of a part while the model shows no text before its end
  static constexpr size_t kMaxAhead = 10 * 60 * 16000;   // audio may come faster than it was spoken

  std::shared_ptr<Req> live_request(uint64_t handle) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [raw, req] : live_)
      if (req->asr_stream && req->handle == handle) return req;
    return nullptr;
  }

  // Moves the speech out of the new audio, and tells the client where somebody begins and stops to speak.
  static void find_turns(Req& r) {
    constexpr size_t kWindow = VoiceDetector::kWindow;
    const size_t keep = r.asr.pause + 2 * 16000;  // a turn can begin with a short word before a pause
    if (r.ended) r.unheard.resize((r.unheard_at + r.unheard.size() + kWindow - 1) / kWindow * kWindow - r.unheard_at);
    const auto told = [&](const char* type, const char* key, size_t sample) {
      r.sink->on_event(json{{"type", type}, {key, sample / 16}});
    };
    const auto take = [&](size_t end) {  // up to this sample
      Turn& turn = r.turns.back();
      const size_t from = r.unheard_at, to = std::max(from, std::min(end, r.bytes_in / sizeof(float)));
      turn.pcm.insert(turn.pcm.end(), r.unheard.begin(), r.unheard.begin() + ptrdiff_t(to - from));
      r.unheard.erase(r.unheard.begin(), r.unheard.begin() + ptrdiff_t(to - from));
      r.unheard_at = to;
    };
    for (; r.looked + kWindow <= r.unheard_at + r.unheard.size(); r.looked += kWindow) {
      const auto window = std::span<const float>(r.unheard).subspan(r.looked - r.unheard_at).first<kWindow>();
      const auto change = r.finder->next(window);
      if (change == SpeechFinder::Change::kBegan) {
        const size_t start = std::max(r.finder->begin(), r.unheard_at);
        r.unheard.erase(r.unheard.begin(), r.unheard.begin() + ptrdiff_t(start - r.unheard_at));
        r.unheard_at = start;
        r.turns.push_back({start, {}, false});
        told("input_audio.speech_started", "audio_start_ms", start);
      } else if (change == SpeechFinder::Change::kEnded) {
        take(r.finder->end());
        r.turns.back().over = true;
        told("input_audio.speech_stopped", "audio_end_ms", r.unheard_at);
      }
    }
    if (r.finder->speaking()) {
      take(r.finder->end());
      if ((r.turns.back().over = r.ended)) told("input_audio.speech_stopped", "audio_end_ms", r.unheard_at);
    } else if (r.looked > r.unheard_at + keep) {
      r.unheard.erase(r.unheard.begin(), r.unheard.begin() + ptrdiff_t(r.looked - keep - r.unheard_at));
      r.unheard_at = r.looked - keep;
    }
  }

  // Gives the running part the audio that waits. Near the end of what the model takes at once, it ends the part at a
  // quiet moment.
  Error feed_part(Req& r) {
    if (!r.open) return {};
    if (r.finder && !r.turn_over && !r.turns.empty()) {
      Turn& turn = r.turns.front();
      if (!std::exchange(r.in_turn, true)) {
        r.start = turn.start;
        r.turn_start = r.offset_s = double(r.start) / 16000;
        r.turn_text = r.text.size();
      }
      r.waiting.insert(r.waiting.end(), turn.pcm.begin(), turn.pcm.end());
      turn.pcm.clear();
      if ((r.turn_over = turn.over)) r.turns.pop_front();
    }
    if (r.finder && !r.in_turn) {
      if (!r.ended) return {};
      r.open = r.cut = false;
      r.unused = true;
      mm_cancel(engine_->e, r.id, MM_CANCEL_REQUEST);
      return {};
    }
    const auto fresh = std::span<const float>(r.waiting).subspan(r.fed);
    // Short parts cost more: Whisper computes 30 seconds for each. A model that is behind gets longer ones to catch up.
    const int32_t late = fresh.size() > size_t(kLatePart) * 16000 ? 30 : kLatePart;
    const int32_t seconds = r.early ? at_once(true) : std::min(at_once(true), late);
    const auto cut = r.live.feed(fresh, cuts_live_itself() ? 0 : size_t(seconds) * 16000);
    const size_t take = cut.value_or(fresh.size());
    mm_error e{};
    int32_t st = take ? mm_asr_stream_feed(engine_->e, r.id, fresh.data(), take * sizeof(float), &e) : MM_OK;
    const bool all = take == fresh.size();
    if (st == MM_OK && (cut || (r.finder ? r.turn_over && all : r.ended))) {
      r.open = false;
      r.turn_done = r.turn_over && all;
      r.cut = r.turn_done ? !(r.ended && r.turns.empty()) : cut && !(r.ended && all);
      st = mm_asr_stream_finalize(engine_->e, r.id, &e);
    }
    r.fed += take;
    const size_t keep = std::min(r.fed, kOverlap);
    r.waiting.erase(r.waiting.begin(), r.waiting.begin() + ptrdiff_t(r.fed - keep));
    if (cut) r.live.silence_speech(std::span(r.waiting).first(keep));
    r.fed = cut ? 0 : keep;
    return st == MM_OK ? Error{} : from_vc(st, &e);
  }

  Error next_part(const std::shared_ptr<Req>& req, uint64_t* handle) {
    Req& r = *req;
    std::lock_guard<std::mutex> turn(r.submitting);
    r.cut = false;
    r.start += r.live.taken();
    r.live = {};
    r.sink->on_event(json{{"type", "transcript.text.snapshot"}, {"text", r.text}, {"audio_end_ms", r.start / 16}});
    if (r.turn_done.exchange(false)) {
      r.in_turn = r.turn_over = false;
      r.waiting.clear();
      r.fed = 0;
    } else {
      r.start -= kOverlap;
    }
    r.offset_s = double(r.start) / 16000;
    r.before = r.text;
    r.piece_text = false;
    if (Error e = submit_audio(req, {}, handle)) return e;
    r.open = true;
    return feed_part(r);
  }

  // Asks the model to speak `text`: all of the request's input, or its next part.
  Error submit_text(const std::shared_ptr<Req>& req, const TtsParams& p, std::string_view text, uint64_t* handle) {
    const bool ggml_custom = plugin_ == "qwen3-tts-custom";
    mm_tts_params rp{};
    rp.struct_size = sizeof(rp);
    rp.model = model_;
    rp.text = text.data();
    rp.text_len = text.size();
    if (Error e = voice_id(p.voice, &rp.voice)) return e;
    rp.language = p.language.empty() ? nullptr : p.language.c_str();
    rp.request_id = p.request_id.empty() ? nullptr : p.request_id.c_str();
    if (p.seed) {
      rp.flags |= MM_REQ_SEED;
      rp.seed = *p.seed;
    }
    if (Error e = fill_sampler(p.sampler, &rp.sampler)) return e;
    rp.speed = plugin_ == "supertonic-3" && !p.speed_provided ? 0 : p.speed;
    // OpenAI semantics: stream=false -> one complete file; a streamed wav -> the buffered complete WAV (its header
    // carries the true length); every other format streams progressively.
    rp.output = !p.stream ? MM_OUTPUT_COMPLETE
                : (p.response_format == "wav" && p.stream_format == "audio") ? MM_OUTPUT_STREAM_FILE
                                                                             : MM_OUTPUT_STREAM;
    std::string control;
    if (!p.instructions.empty()) {
      auto controls = p.control;
      controls[ggml_custom ? "instruct" : "instructions"] = p.instructions;
      control = controls.dump();
    } else if (p.control.is_object() && !p.control.empty()) {
      control = p.control.dump();
    }
    rp.control_json = control.empty() ? nullptr : control.c_str();
    rp.deadline_ns = p.deadline_ns;
    rp.on_event = &VcBackend::on_event_cb;
    rp.on_event_user = req.get();
    // Native encoding first; when the plugin refuses the format, ask for PCM and let the server encode. Parts of a text
    // make one file only as PCM.
    bool native = p.response_format == "pcm" || (req->pieces.empty() && native_format(p.response_format));
    rp.format = native ? mm_format_of(p.response_format) : MM_FORMAT_PCM;
    req->headers["encode"] = native ? "" : p.response_format;
    mm_request_id id = 0;
    Error e = submit(req, [&](mm_error* ve) { return mm_tts_submit(engine_->e, &rp, &id, ve); }, &id);
    if (e && native && p.response_format != "pcm" &&
        (e.param == "response_format" || e.code == "invalid_response_format")) {
      {
        std::lock_guard<std::mutex> lk(fmt_mu_);
        refused_.insert(p.response_format);
      }
      rp.format = MM_FORMAT_PCM;
      req->headers["encode"] = p.response_format;
      e = submit(req, [&](mm_error* ve) { return mm_tts_submit(engine_->e, &rp, &id, ve); }, &id);
    } else if (!e && native && p.response_format != "pcm") {
      std::lock_guard<std::mutex> lk(fmt_mu_);
      native_.insert(p.response_format);
    }
    if (e) return e;
    *handle = id;
    return {};
  }

  // Asks the model for the text of `pcm`: all of the request's audio, or its next piece.
  Error submit_audio(const std::shared_ptr<Req>& req, std::span<const float> pcm, uint64_t* handle) {
    const AsrParams& a = req->asr;
    mm_asr_params ap{};
    ap.struct_size = sizeof(ap);
    ap.model = model_;
    ap.audio = pcm.data();
    ap.audio_len = pcm.size_bytes();
    ap.input = MM_AUDIO_IN_PCM_F32;
    ap.sample_rate = a.sample_rate;
    ap.language = a.language.empty() ? nullptr : a.language.c_str();
    ap.prompt = a.prompt.empty() ? nullptr : a.prompt.c_str();
    ap.task = a.translate ? MM_ASR_TRANSLATE : MM_ASR_TRANSCRIBE;
    ap.timestamps = a.word_timestamps      ? MM_TIMESTAMPS_WORD
                    : a.segment_timestamps ? MM_TIMESTAMPS_SEGMENT
                                           : MM_TIMESTAMPS_NONE;
    ap.temperature = a.temperature;
    ap.beam_size = a.beam_size;
    if (a.partial_text) ap.flags |= MM_REQ_PARTIAL_TEXT;
    ap.request_id = a.request_id.empty() ? nullptr : a.request_id.c_str();
    ap.deadline_ns = req->asr_stream ? 0 : a.deadline_ns;  // the server ends a live session without audio
    const std::string control = a.control.is_object() && !a.control.empty() ? a.control.dump() : std::string();
    ap.control_json = control.empty() ? nullptr : control.c_str();
    ap.on_event = &VcBackend::on_event_cb;
    ap.on_event_user = req.get();
    mm_request_id id = 0;
    auto start = req->asr_stream ? mm_asr_stream_open : mm_asr_submit;
    if (Error e = submit(req, [&](mm_error* ve) { return start(engine_->e, &ap, &id, ve); }, &id)) return e;
    *handle = id;
    return {};
  }

  Error submit_piece(const std::shared_ptr<Req>& req, uint64_t* handle) {
    std::lock_guard<std::mutex> turn(req->submitting);
    if (req->tts) {
      req->wait += req->pauses[req->next];
      req->speech.voice = req->voices[req->next];
      // A model that makes its voice up for each text reads the first part again before every later one.
      if (req->next == 1 && !req->first_sound.empty()) {
        const auto [from, to] = req->pieces[0];
        req->speech.control["continue_audio_b64"] =
            base64(wav_header(req->rate, uint32_t(req->first_sound.size())) + req->first_sound);
        req->speech.control["continue_text"] = req->speech.input.substr(from, to - from);
        std::string().swap(req->first_sound);
      }
    }
    const auto [begin, end] = req->pieces[req->next++];
    if (req->tts) return submit_text(req, req->speech, std::string_view(req->speech.input).substr(begin, end - begin), handle);
    req->offset_s = double(begin) / 16000;
    req->before = req->text;
    req->piece_text = false;
    return submit_audio(req, std::span<const float>(req->asr.pcm).subspan(begin, end - begin), handle);
  }

  void continue_long(const std::shared_ptr<Req>& req) {
    uint64_t id = 0;
    Error e = stopping_ ? Error::make(MM_ERR_CANCELLED, 503, "shutdown", "server shutting down")
              : req->asr_stream ? next_part(req, &id)
                                : submit_piece(req, &id);
    std::optional<int32_t> cancelled;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (id && req->cancelled) e = {};  // cancelled while the part started: its last event says so
      if (e && id) {
        req->cancelled = MM_CANCEL_REQUEST;  // the engine has this piece, and its last event removes the request
      } else if (e) {
        live_.erase(req.get());
        by_id_.erase(req->id);
      }
      cancelled = req->cancelled;
    }
    if (e && !req->done.exchange(true)) req->sink->on_done(e.status, error_json(e));
    if (id && cancelled) mm_cancel(engine_->e, id, *cancelled);  // or it came between two pieces
  }

  // Moves event and word timestamps inside `value` to their place in the whole recording.
  static void shift_times(json& value, double seconds) {
    if (value.is_structured())
      for (auto& [key, item] : value.items()) {
        if (item.is_structured()) shift_times(item, seconds);
        else if ((key == "start" || key == "end" || key == "end_of_turn_at") && item.is_number())
          item = std::round((item.get<double>() + seconds) * 1000) / 1000;
      }
  }

  // Registers the request before the engine can publish for it; the callback gets the Req* directly.
  template <class F>
  Error submit(const std::shared_ptr<Req>& req, F&& call, uint64_t* id) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_[req.get()] = req;
    }
    mm_error e{};
    const int32_t st = call(&e);
    if (st == MM_ERR_DEVICE_LOST) report_device_lost(engine_ ? engine_->key : "", name_);
    std::lock_guard<std::mutex> lk(mu_);
    if (st != MM_OK) {
      live_.erase(req.get());
      return from_vc(st, &e);
    }
    by_id_.erase(req->id);  // of the piece before
    req->id = *id;
    if (!req->handle) req->handle = *id;
    if (!req->finished) by_id_[*id] = req;
    return {};
  }

  Error voice_id(const std::string& name, mm_voice_id* out) {
    const std::string& n = name.empty() ? default_voice_ : name;
    if (n.empty()) {
      *out = MM_INVALID_ID;  // the model's default voice
      return {};
    }
    {
      std::lock_guard<std::mutex> lk(voices_mu_);
      if (auto it = voice_ids_.find(n); it != voice_ids_.end()) {
        *out = it->second;
        return {};
      }
    }
    mm_error e{};
    int32_t st = mm_voice_lookup(engine_->e, model_, n.c_str(), out, &e);
    if (st != MM_OK) {
      // Only when the model has no voice of that name: Kokoro carries OpenAI's voices under prefixed names.
      mm_error ignored{};
      const char* alias = vc::kokoro_openai_voice(n);
      if (alias && mm_voice_lookup(engine_->e, model_, alias, out, &ignored) == MM_OK) st = MM_OK;
      // Apps send one of these without being asked, so another model answers it with its default voice.
      else if (!name.empty() && vc::openai_voice(n)) return voice_id("", out);
    }
    if (st != MM_OK) {
      Error err = from_vc(st, &e);
      if (st == MM_ERR_VOICE_NOT_FOUND || st == MM_ERR_INVALID_VOICE) err.param = "voice";
      return err;
    }
    std::lock_guard<std::mutex> lk(voices_mu_);
    if (voice_ids_.size() < 4096) voice_ids_[n] = *out;
    return {};
  }

  static Error fill_sampler(const json& s, mm_sampler* out) {
    *out = mm_sampler{};
    if (s.contains("preset")) {
      out->present |= MM_SAMPLER_HAS_PRESET;
      const json& v = s["preset"];
      if (v.is_number_integer()) out->preset = v.get<int32_t>();
      else {
        const std::string m = v.get<std::string>();
        out->preset = m == "stable" ? 1 : m == "expressive" ? 2 : 0;
        if (out->preset == 0)
          return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", "unknown preset " + m, "preset");
      }
    }
    if (s.contains("temperature")) out->present |= MM_SAMPLER_HAS_TEMPERATURE, out->temperature = s["temperature"];
    if (s.contains("top_p")) out->present |= MM_SAMPLER_HAS_TOP_P, out->top_p = s["top_p"];
    if (s.contains("min_p")) out->present |= MM_SAMPLER_HAS_MIN_P, out->min_p = s["min_p"];
    if (s.contains("top_k")) out->present |= MM_SAMPLER_HAS_TOP_K, out->top_k = s["top_k"];
    if (s.contains("max_tokens")) out->present |= MM_SAMPLER_HAS_MAX_NEW_TOKENS, out->max_new_tokens = s["max_tokens"];
    if (s.contains("repetition_penalty"))
      out->present |= MM_SAMPLER_HAS_REPETITION_PENALTY, out->repetition_penalty = s["repetition_penalty"];
    if (s.contains("cfg_scale")) out->present |= MM_SAMPLER_HAS_CFG_SCALE, out->cfg_scale = s["cfg_scale"];
    return {};
  }

  // The core's publisher thread. Must not block: copy and hand over. Returning nonzero cancels the request.
  static int32_t on_event_cb(void* user, const mm_event* ev) {
    Req* r = static_cast<Req*>(user);
    VcBackend* b = r->self;
    std::shared_ptr<Req> keep;
    mm_event last = *ev;
    bool more = false;
    {
      std::lock_guard<std::mutex> lk(b->mu_);
      auto it = b->live_.find(r);
      if (it == b->live_.end()) return 0;  // already finished (shutdown raced the engine)
      keep = it->second;
      more = ev->kind == MM_EVENT_DONE && ev->status == MM_OK && (keep->cut || keep->next < keep->pieces.size());
      if (more && keep->cancelled) {  // the model finished the piece all the same
        last.status = *keep->cancelled == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
        more = false;
      }
      if (ev->kind == MM_EVENT_DONE && keep->unused && !keep->cancelled) last.status = MM_OK;
      if (ev->kind == MM_EVENT_DONE && !more) {
        keep->finished = true;  // under mu_: submit() must not register a finished id
        b->live_.erase(it);
        b->by_id_.erase(ev->id);
      }
    }
    if (last.kind == MM_EVENT_DONE && last.status == MM_OK && keep->turn_done) tell_turn(*keep);
    if (more) b->continue_long(keep);
    else b->route(*keep, last);
    if (ev->kind == MM_EVENT_DONE) mm_release(b->engine_->e, ev->id);
    return 0;
  }

  // The text of what somebody said until they paused.
  static void tell_turn(Req& r) {
    const size_t begin = r.text.find_first_not_of(' ', r.turn_text);
    r.sink->on_event(json{{"type", "transcript.text.turn"}, {"text", begin == std::string::npos ? "" : r.text.substr(begin)},
                          {"start", r.turn_start}, {"end", std::round(double(r.start + r.live.taken()) / 16) / 1000}});
  }

  static json parse_or_null(const char* s) {
    if (!s || !*s) return json();
    return json::parse(s, nullptr, false);
  }

  // Without streaming, the sound waits for the last part, so that a part that fails still gets a proper error.
  static bool waits(const Req& r) { return !r.pauses.empty() && !r.speech.stream; }

  static void sound(Req& r, std::string&& pcm, bool final, int64_t at_ns) {
    r.bytes += int64_t(pcm.size());
    if (waits(r)) r.held += pcm;
    else r.sink->on_audio(std::move(pcm), final, at_ns);
  }

  static void silence(Req& r) {
    for (auto left = std::llround(std::exchange(r.wait, 0) * r.rate); left > 0; left -= r.rate) {
      const auto samples = std::min<long long>(left, r.rate);
      r.samples += samples;
      sound(r, std::string(size_t(samples) * 2, '\0'), false, now_ns());
    }
  }

  void route(Req& r, const mm_event& ev) {
    switch (ev.kind) {
      case MM_EVENT_HEADERS: {
        json h = r.headers;
        json f = parse_or_null(ev.fields_json);
        if (!f.is_discarded() && !f.is_null()) h["engine"] = f;
        if (!r.tts && f.is_object() && f.contains("language") && f["language"].is_string()) r.language = f["language"];
        if (r.tts && !std::exchange(r.headers_sent, true)) {
          if (waits(r)) r.headers = std::move(h);
          else r.sink->on_headers(h);
        }
        break;
      }
      case MM_EVENT_AUDIO: {
        if (!r.headers_sent) {
          r.headers_sent = true;
          if (ev.sample_rate > 0) r.headers["sample_rate"] = ev.sample_rate;
          if (!waits(r)) r.sink->on_headers(r.headers);
        }
        if (ev.data_len) silence(r);
        r.samples += ev.samples;
        if (ev.data_len && r.going_on && r.next == 1)
          r.first_sound.append(reinterpret_cast<const char*>(ev.data), ev.data_len);
        sound(r, std::string(reinterpret_cast<const char*>(ev.data), ev.data_len), ev.is_final != 0, ev.at_ns);
        break;
      }
      case MM_EVENT_PHRASE_DONE:
        r.sink->on_event(json{{"type", "phrase.done"}, {"phrase_index", ev.phrase_index}});
        break;
      case MM_EVENT_TRANSCRIPT: {
        if (!ev.is_final) {
          auto fields = parse_or_null(ev.fields_json);
          // The whole text of the running part again, now with its paragraph breaks.
          if (fields.is_object() && fields.contains("full_text") && fields["full_text"].is_string()) {
            const auto text = fields["full_text"].get<std::string>();
            r.text = r.before + joint(r.before, text) + text;
            break;
          }
          r.early = true;
          if (r.asr_stream && fields.is_object() && fields.contains("speaker")) {
            // A speaker who is still talking: where the turn stands so far, not a segment to keep.
            r.sink->on_event(json{{"type", "transcript.text.segment.partial"},
                                  {"start", double(ev.t0_ms) / 1000.0},
                                  {"end", double(ev.t1_ms) / 1000.0},
                                  {"speaker", fields["speaker"]}});
            break;
          }
          if (r.asr_stream && fields.is_object() && fields.contains("turns_known")) {
            r.sink->on_event(json{{"type", "transcript.text.progress"}, {"audio_end_ms", ev.t1_ms}});
            break;
          }
          if (r.asr_stream || r.asr.partial_text) {
            if (fields.is_object()) {
              const auto snapshot = fields.find("partial_snapshot");
              if (snapshot != fields.end() && snapshot->is_object() &&
                  snapshot->contains("text") && (*snapshot)["text"].is_string()) {
                if (r.offset_s > 0) {
                  const auto text = (*snapshot)["text"].get<std::string>();
                  (*snapshot)["text"] = r.before + joint(r.before, text) + text;
                  shift_times(*snapshot, r.offset_s);
                  r.piece_text = true;
                }
                r.sink->on_event(json{{"type", "transcript.text.snapshot"}, {"text", (*snapshot)["text"]},
                                      {"audio_end_ms", ev.t1_ms + int64_t(r.offset_s * 1000)}, {"snapshot", *snapshot}});
                break;
              }
            }
          }
          if ((r.asr_stream || r.asr.partial_text) && ev.text && *ev.text) {
            const char* space = std::exchange(r.piece_text, true) ? "" : joint(r.before, ev.text);
            r.sink->on_event(json{{"type", "transcript.text.delta"}, {"delta", std::string(space) + ev.text}});
          }
          break;
        }
        json f = parse_or_null(ev.fields_json);
        if (f.is_object() && f.contains("frame_probabilities")) {
          r.frame_probabilities = std::move(f["frame_probabilities"]);
          break;
        }
        if (f.is_object() && f.contains("frame_embeddings")) {  // the values are the event's bytes
          r.frame_embeddings = std::move(f["frame_embeddings"]);
          r.frame_embeddings["dtype"] = "float32";
          r.frame_embeddings["data"] = base64(std::string_view(reinterpret_cast<const char*>(ev.data), ev.data_len));
          break;
        }
        const std::string t = ev.text ? ev.text : "";
        if ((!r.pieces.empty() || r.cut || r.offset_s > 0) &&
            t.find_first_not_of(' ') == std::string::npos) break;  // a silent piece is no subtitle
        json seg = {{"id", r.segments.size()},
                    {"start", ev.t0_ms >= 0 ? double(ev.t0_ms) / 1000.0 : 0.0},
                    {"end", ev.t1_ms >= 0 ? double(ev.t1_ms) / 1000.0 : 0.0},
                    {"text", t}};
        if (r.offset_s > 0) {
          shift_times(seg, r.offset_s);
          shift_times(f, r.offset_s);
        }
        const size_t words_before = r.words.size();
        if (f.is_object()) {
          for (auto& [k, v] : f.items())
            if (k == "words") {
              if (v.is_array())
                for (auto& w : v) r.words.push_back(w);
            } else if (k == "language" && v.is_string()) {
              r.language = v;
            } else if (k != "text" && k != "start" && k != "end" && k != "id") {
              seg[k] = v;
            }
        }
        const std::string text = joint(r.text, t) + t;
        r.text += text;
        r.segments.push_back(seg);
        r.segment_words.push_back(r.words.size() - words_before);
        if (!r.asr_stream) {
          r.sink->on_event(json{{"type", "segment"}, {"segment", seg}, {"delta", text}});
        } else if (cuts_live_itself()) {
          // No cut here says what is final, so the end of one of the model's parts does, about as often as a cut would:
          // the event repeats the whole text.
          const int64_t end_ms = ev.t1_ms + int64_t(r.offset_s * 1000);
          if (end_ms - r.committed_ms >= kLatePart * 1000) {
            r.committed_ms = end_ms;
            r.sink->on_event(json{{"type", "transcript.text.snapshot"}, {"text", r.text}, {"audio_end_ms", end_ms}});
          }
        }
        if (r.asr_stream && (seg.contains("speaker") || r.asr.segment_timestamps)) {
          // A live stream has no deltas to carry who spoke when, nor the times: send the segment as OpenAI names it.
          seg["type"] = "transcript.text.segment";
          seg["id"] = std::to_string(r.segments.size() - 1);
          if (r.words.size() > words_before)
            seg["words"] = json(r.words.begin() + std::ptrdiff_t(words_before), r.words.end());
          r.sink->on_event(seg);
        }
        break;
      }
      case MM_EVENT_METRICS: {
        json f = parse_or_null(ev.fields_json);
        if (!f.is_discarded()) r.metrics = f;
        break;
      }
      case MM_EVENT_DONE: {
        if (r.done.exchange(true)) break;
        if (ev.status == MM_OK) {
          if (r.tts) {
            if (!r.pauses.empty() && r.headers_sent) {
              r.wait += r.pauses.back();
              silence(r);
            }
            if (waits(r) && r.headers_sent) {
              r.sink->on_headers(r.headers);
              r.sink->on_audio(std::move(r.held), true, now_ns());
            }
            json usage = {{"input_characters", r.chars.load()}, {"audio_samples", r.samples},
                          {"audio_seconds", double(r.samples) / double(r.rate)}, {"audio_bytes", r.bytes}};
            json out = {{"usage", usage}};
            if (r.effective.is_object()) out["effective"] = r.effective;
            r.sink->on_done(MM_OK, std::move(out));
          } else {
            size_t a = r.text.find_first_not_of(' ');
            const size_t samples = r.asr_stream ? r.bytes_in.load() / sizeof(float) : r.input_samples;
            const double duration = double(samples) / double(std::max(1, r.asr.sample_rate));
            json out = {{"text", a == std::string::npos ? std::string() : r.text.substr(a)},
                        {"segments", r.segments},
                        {"language", r.language},
                        {"duration", duration}};
            auto effective = effective_;
            if (!asr_precision_selector_.empty() && r.asr.precision_selector == asr_precision_selector_)
              effective["model"] = asr_precision_selector_;
            effective["temperature"] = r.asr.temperature;
            if (plugin_ == "tinyasr" && ev.id != MM_INVALID_ID && r.asr.beam_size > 0)
              effective["beam_size"] = r.asr.beam_size;
            effective["language"] = r.asr.language.empty() ? r.language : r.asr.language;
            effective["cache"] = false;
            effective["audio_duration_s"] = r.asr_stream ? duration : r.asr.source_duration_s;
            if (!r.language.empty()) effective["detected_language"] = r.language;
            out["effective"] = std::move(effective);
            if (r.want_words) out["words"] = r.words;
            if (r.want_words) out["segment_words"] = r.segment_words;  // for the server's speaker labels
            if (!r.frame_probabilities.is_null()) out["frame_probabilities"] = std::move(r.frame_probabilities);
            if (!r.frame_embeddings.is_null()) out["frame_embeddings"] = std::move(r.frame_embeddings);
            r.sink->on_done(MM_OK, out);
          }
        } else if (ev.status == MM_ERR_CANCELLED) {
          r.sink->on_done(MM_ERR_CANCELLED, error_json(Error::make(MM_ERR_CANCELLED, 499, "request_cancelled", "cancelled")));
        } else if (ev.status == MM_ERR_DEADLINE_EXCEEDED) {
          r.sink->on_done(MM_ERR_DEADLINE_EXCEEDED, error_json(Error::make(MM_ERR_DEADLINE_EXCEEDED, 504, "deadline_exceeded",
                                                                           "request deadline exceeded")));
        } else {
          Error e = from_vc(ev.status, ev.error);
          r.sink->on_done(e.status, error_json(e));
          if (ev.status == MM_ERR_DEVICE_LOST) report_device_lost(engine_ ? engine_->key : "", name_);
        }
        break;
      }
      default:
        break;
    }
  }

  std::string name_, plugin_, default_voice_;
  std::shared_ptr<Engine> engine_;
  mm_model_id model_ = 0;
  mm_model_info info_{};
  json effective_;
  std::string asr_precision_selector_;
  int rate_ = 24000;
  size_t max_input_chars_ = 50000;
  bool expression_tags_ = false;  // KittenTTS 2: [sad], <sigh> and (((word))) in the text
  bool parts_go_on_ = false;      // Qwen3-TTS VoiceDesign: the parts of a long text keep the first part's voice
  size_t max_chunk_chars_ = 0;  // longer text for speech is read sentence by sentence; 0 = never
  int32_t upload_part_s_ = 0;   // longer recordings go to the model in parts of this; 0 = as much as it takes at once
  double load_ms_ = 0;
  json voices_ = json::array();
  std::mutex mu_;
  std::unordered_map<Req*, std::shared_ptr<Req>> live_;
  std::unordered_map<uint64_t, std::shared_ptr<Req>> by_id_;
  std::mutex voices_mu_;
  std::unordered_map<std::string, mm_voice_id> voice_ids_;
  mutable std::mutex fmt_mu_;
  std::set<std::string> native_, refused_;
  bool native_fixed_ = false;
  std::atomic<bool> stopping_{false};
};

}  // namespace

void set_device_lost_hook(std::function<void(const std::string&, const std::string&)> fn) {
  std::lock_guard<std::mutex> lk(g_lost_mu);
  g_lost_hook = std::move(fn);
}

void report_device_lost(const std::string& engine, const std::string& model) {
  std::function<void(const std::string&, const std::string&)> fn;
  {
    std::lock_guard<std::mutex> lk(g_lost_mu);
    fn = g_lost_hook;
  }
  if (fn) fn(engine, model);
}

void set_default_lanes_json(const std::string& path) {
  std::lock_guard<std::mutex> lk(g_cfg_mu);
  g_default_lanes = path;
}

void set_engine_configs(const json& engines) {
  std::lock_guard<std::mutex> lk(g_cfg_mu);
  g_engine_cfgs = engines.is_object() ? engines : json::object();
}

std::string engine_metrics_text() {
  // One exposition per live engine (mm_metrics_text), labelled with the engine key.
  std::vector<std::shared_ptr<Engine>> live;
  {
    std::lock_guard<std::mutex> lk(g_engines_mu);
    for (auto& [k, w] : g_engines)
      if (auto sp = w.lock()) live.push_back(sp);
  }
  std::string out;
  for (auto& e : live) {
    std::vector<char> buf(1 << 16);
    size_t len = 0;
    int32_t st = mm_metrics_text(e->e, buf.data(), buf.size(), &len);
    if (st == MM_ERR_TOO_SMALL) {
      buf.resize(len);
      st = mm_metrics_text(e->e, buf.data(), buf.size(), &len);
    }
    if (st != MM_OK) continue;
    out += "# engine " + e->key + "\n";
    out.append(buf.data(), strnlen(buf.data(), buf.size()));
    if (!out.empty() && out.back() != '\n') out += '\n';
  }
  return out;
}

std::unique_ptr<Backend> make_vc_backend(const std::string& name, const json& cfg, std::string* err) {
  auto b = std::make_unique<VcBackend>();
  if (!b->init(name, cfg, err)) return nullptr;
  return b;
}

}  // namespace vc
