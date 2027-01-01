// Multimodal.cpp host: model registry, per-model admission (bounded concurrency + bounded FIFO queue),
// cancellation and drain. Used by multimodal-server; models are served through backends (backend_vc.cc = any plugin
// of the core library through core/include/multimodal.h).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "multimodal.h"  // the core C ABI (core/include): status codes shared with every plugin
#include "vc/split_audio.h"

namespace vc {

using json = nlohmann::json;

int64_t now_ns();  // CLOCK_MONOTONIC

// A public (client-visible) error, OpenAI envelope: {"error":{"message","type","param","code"}}.
struct Error {
  int status = MM_OK;  // mm_status
  int http = 0;
  std::string code, type, param, message;
  explicit operator bool() const { return status != MM_OK; }
  json to_json() const;
  static Error make(int status, int http, std::string code, std::string message, std::string param = "");
};
Error busy_error(const std::string& model);
Error unavailable_error(const std::string& why);

// Receives one request's output. Called from backend threads: implementations must not block for long.
struct Sink {
  virtual ~Sink() = default;
  virtual void on_admitted(uint64_t /*id*/) {}  // the host id, before any other callback
  virtual void on_headers(const json& h) = 0;
  virtual void on_audio(std::string&& bytes, bool is_final, int64_t at_ns) = 0;
  virtual void on_event(const json& ev) = 0;           // ASR segments, WS phrase boundaries
  virtual void on_done(int status, json info) = 0;     // exactly once; info = {"usage":..} or {"error":..}
};

// Validated OpenAI /v1/audio/speech body (plus KittenML extensions: stream, seed, sampler fields).
struct TtsParams {
  std::string model, input, voice, response_format = "pcm", stream_format = "audio";
  bool stream = true;
  bool stream_asked = false;  // the request asked for a stream itself, not by the default above
  double speed = 1.0;
  std::optional<uint64_t> seed;
  json sampler = json::object();  // temperature, top_p, top_k, min_p, max_tokens, preset
  std::string request_id;
  std::string instructions;
  std::string language;           // KittenML extension: BCP 47 for multilingual models; "" = the model's default
  json control = json::object();  // KittenML extension: model-specific controls (mm_tts_params.control_json)
  json benchmark_settings = json::object();
  int benchmark_rate = 0;
  int64_t deadline_ns = 0;
  static Error parse(const json& body, TtsParams* out, size_t max_input_chars);
};

// A feeling of KittenTTS 2, as a pattern: a way to speak, not a sound.
inline constexpr char kFeelings[] = R"(\[(?:mundane|nervous|tender|angry|excited|stern|sad|contemplative|surprised|joyful)\])";

// Whether a text uses an expression control of KittenTTS 2. One is enough for the whole request.
bool has_expression(const std::string& text);

// Cuts a text at its "[pause:1.5s]" and "[voice:af_bella]" marks: the parts with words in them, the seconds of silence
// before each part and after the last, and the voice of each part, which is `voice` before the first voice mark. All stay
// empty for a text without a mark. With `feelings`, a feeling such as "[sad]" is not a word.
Error split_marks(const std::string& text, std::string voice, std::vector<AudioPiece>* parts, std::vector<double>* pauses,
                  std::vector<std::string>* voices, bool feelings = false);

// Cuts every part longer than `limit` bytes where a sentence ends, else after a comma or between two words, for a model
// that reads only so much at once. It takes and fills the vectors of split_marks(); a text that fits stays as it is.
void split_long(const std::string& text, size_t limit, const std::string& voice, std::vector<AudioPiece>* parts,
                std::vector<double>* pauses, std::vector<std::string>* voices);

class VoiceDetector;

struct AsrParams {
  std::string model, language, prompt, request_id;
  std::string precision_selector;
  double temperature = 0.0;
  double source_duration_s = 0.0;
  int beam_size = 0;
  std::optional<bool> vad;
  std::optional<float> vad_threshold;  // generic Silero speech detection, only when vad is enabled
  std::vector<AudioPiece> speech;  // with vad: the parts of the recording that the model hears
  std::shared_ptr<const VoiceDetector> detector;  // with vad in a live session: finds them while the audio comes
  size_t pause = 0;                               // and how many samples without speech end one
  bool word_timestamps = false;
  // Segment times are needed only for verbose_json/srt/vtt or timestamp_granularities=segment; plain json/text ask
  // the model for no timestamps (Whisper then decodes without timestamp tokens: faster, the OpenAI-reference contract).
  bool segment_timestamps = true;
  bool translate = false;         // /v1/audio/translations
  bool partial_text = false;      // stream=true: ask the model for text deltas while it decodes (MM_REQ_PARTIAL_TEXT)
  json control = json::object();  // model-specific (e.g. Indic decoder), mm_asr_params.control_json
  std::vector<float> pcm;  // mono float32
  int sample_rate = 16000;
  int64_t deadline_ns = 0;
};

#ifdef MM_GGML_MEDIA
struct MediaParams {
  std::string model, prompt, reference;
  std::string video, ffmpeg;  // a video to upscale, and the FFmpeg that reads and writes it
  std::string end_reference;
  std::string audio_reference;  // WAV bytes for LTX audio-to-video conditioning
  double audio_start_time = 0;
  // Video editing (LTX retake): the source video's file bytes, the seconds to redo, and what of them.
  std::string video_reference;
  double retake_start_time = 0, retake_end_time = 0;
  bool retake_video = true, retake_audio = true, retake_keep_source = true;
  std::vector<std::string> image_references;
  std::string mask;  // PNG: which part of the reference an inpainting request repaints
  json settings;
  int count = 1;  // the images of one request ("n")
  bool preview = false;
  int64_t deadline_ns = 0;
};
#endif

// One loaded model. Backends are created from a JSON config block ({"backend":"kt2n",...}).
class Backend {
 public:
  virtual ~Backend() = default;
  virtual std::string kind() const = 0;  // "tts" | "asr"
  virtual json info() const = 0;         // voices, formats, sample rate...
  virtual json stats() = 0;              // engine counters (flat object of numbers)
  virtual Error start_tts(const TtsParams&, std::shared_ptr<Sink>, uint64_t* handle);
  virtual Error start_asr(AsrParams&&, std::shared_ptr<Sink>, uint64_t* handle);
  virtual Error start_asr_stream(AsrParams&&, std::shared_ptr<Sink>, uint64_t* handle);
  virtual Error feed_asr_stream(uint64_t handle, const void* pcm, size_t bytes);
  virtual Error finalize_asr_stream(uint64_t handle);
#ifdef MM_GGML_MEDIA
  virtual Error start_media(MediaParams&&, std::shared_ptr<Sink>, uint64_t* handle);
  virtual bool takes_prompt() const { return true; }  // false: a media model that works from its input files alone
  virtual bool keeps_picture() const { return false; }  // true: it answers with the input picture, at its own size
  virtual bool takes_mask() const { return false; }  // an image model that repaints where MediaParams::mask says
  virtual bool takes_preview() const { return false; }  // enabled only when a backend can produce previews
#endif
  virtual void cancel(uint64_t handle, int reason) = 0;  // reason: 0 client, 1 deadline, 2 shutdown
  // Whether another process has a model on the same device, or loads one. A model that holds more device memory than it needs
  // gives it back before this returns.
  virtual void share_device(bool /*shared*/) {}
  // Incremental text sessions (WebSocket).
  virtual bool supports_sessions() const { return false; }
  virtual Error session_open(const TtsParams&, std::shared_ptr<Sink>, uint64_t* handle);
  virtual Error session_append(uint64_t handle, const std::string& text);
  virtual Error session_commit(uint64_t handle);
  virtual Error session_done(uint64_t handle);
  virtual void shutdown() = 0;  // cancel everything, stop threads (on_done delivered to every live sink)
};

std::unique_ptr<Backend> make_backend(const std::string& name, const json& cfg, std::string* err);
// A no-model-load answer from this executable's compiled Edge-dit SDK, or unknown when it has no Edge backend.
std::optional<bool> edge_ltx_retake_capability();
#ifdef MM_EDGE_WAN
bool edge_ltx_retake_compiled();
std::unique_ptr<Backend> make_edge_wan_backend(const std::string& name, const json& cfg, std::string* err);
#endif
#ifdef MM_QWEN_IMAGE_21
std::unique_ptr<Backend> make_qwen_image_21_backend(const std::string& name, const json& cfg, std::string* err);
#endif
#ifdef MM_REAL_ESRGAN
std::unique_ptr<Backend> make_real_esrgan_backend(const std::string& name, const json& cfg, std::string* err);
#endif
#ifdef MM_FLUX_IMAGE_3
std::unique_ptr<Backend> make_flux_image_3_backend(const std::string& name, const json& cfg, std::string* err);
std::unique_ptr<Backend> make_flux2_klein_backend(const std::string& name, const json& cfg, std::string* err);
std::unique_ptr<Backend> make_z_image_backend(const std::string& name, const json& cfg, std::string* err);
std::unique_ptr<Backend> make_moss_image_backend(const std::string& name, const json& cfg, std::string* err);
std::unique_ptr<Backend> make_ideogram4_backend(const std::string& name, const json& cfg, std::string* err);
std::unique_ptr<Backend> make_birefnet_backend(const std::string& name, const json& cfg, std::string* err);
#endif
#ifdef MM_WAN
std::unique_ptr<Backend> make_wan_backend(const std::string& name, const json& cfg, std::string* err);
#endif
#ifdef MM_MINIMAX_H3_IMAGE
std::unique_ptr<Backend> make_minimax_h3_backend(const std::string& name, const json& cfg, std::string* err);
#endif
#ifdef MM_ACE_STEP
std::unique_ptr<Backend> make_ace_step_backend(const std::string& name, const json& cfg, std::string* err);
#endif
// The generic core backend (backend_vc.cc): any plugin of libmultimodal through core/include/multimodal.h.
std::unique_ptr<Backend> make_vc_backend(const std::string& name, const json& cfg, std::string* err);
void set_engine_configs(const json& engines);  // the server config's "engines" object (before any model loads)
// lanes.json used by every engine whose config has no "lanes_json" ("" = the core's built-in table).
void set_default_lanes_json(const std::string& path);
std::string engine_metrics_text();             // mm_metrics_text of every live engine (Prometheus)
// Sticky device errors (MM_ERR_DEVICE_LOST from any engine): the server installs a hook that marks the process
// unhealthy, drains and exits with a non-zero code so the supervisor (systemd Restart=always) starts a fresh process.
void set_device_lost_hook(std::function<void(const std::string& engine, const std::string& model)> fn);
void report_device_lost(const std::string& engine, const std::string& model);

// Admission counters for /metrics.
struct ModelCounters {
  std::atomic<uint64_t> admitted{0}, rejected_busy{0}, rejected_draining{0}, queue_timeouts{0};
  std::atomic<uint64_t> completed{0}, failed{0}, cancelled{0};
  std::atomic<uint64_t> client_errors{0};  // 4xx from the plugin (bad voice, bad option...): not server failures
  std::atomic<uint64_t> queue_wait_ns_total{0};
  std::atomic<uint64_t> rejected_wait{0};  // 429 because the estimated queue wait exceeded max_queue_wait_ms
};

class Host {
 public:
  static std::unique_ptr<Host> create(const json& config, std::string* err);
  ~Host();

  // Admission: runs now if a slot is free, else queues (bounded), else BUSY. The id is valid for cancel()
  // until the sink's on_done. Errors that need no engine work (BUSY, UNAVAILABLE, NOT_FOUND) come back here.
  Error submit_tts(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* id);
  Error submit_asr(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* id, bool stream = false);
  Error feed_asr_stream(uint64_t id, const void* pcm, size_t bytes);
  Error finalize_asr_stream(uint64_t id);
#ifdef MM_GGML_MEDIA
  Error submit_media(MediaParams&& p, std::string_view task, std::shared_ptr<Sink> sink, uint64_t* id);
  std::string sole_media_model(std::string_view task) const;
  std::string media_device(const std::string& model) const;
  bool takes_prompt(const std::string& model) const;
  bool keeps_picture(const std::string& model) const;
#endif
  Error open_session(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* id);
  Error session_append(uint64_t id, const std::string& text);
  Error session_commit(uint64_t id);
  Error session_done(uint64_t id);
  void cancel(uint64_t id, int reason = 0);
  void share_device(bool shared);

  // Drain: stop admitting; wait up to timeout for in-flight + queued to finish; cancel the rest.
  int drain(int timeout_ms, const std::atomic<bool>& stop);
  bool draining() const { return draining_.load(); }
  bool ready() const { return !draining_.load(); }
  void shutdown();

  json models_json() const;
  json stats_json();
  std::vector<std::string> model_names() const;
  bool has_model(const std::string& m) const { return models_.count(m) != 0; }
  std::string model_kind(const std::string& m) const;
  int inflight_total();

  struct Model;
  struct Ticket;

 private:
  Host() = default;
  Error admit(const std::string& model, std::function<Error(std::shared_ptr<Sink>, uint64_t*)> start,
              std::shared_ptr<Sink> sink, int64_t deadline_ns, uint64_t* id, bool session, bool alone = false);
  void start_ticket(std::shared_ptr<Ticket> t);
  void finish_ticket(Ticket* t);
  void reaper_loop();
  std::shared_ptr<Ticket> find(uint64_t id);

  std::map<std::string, std::unique_ptr<Model>> models_;
  std::mutex tickets_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<Ticket>> tickets_;
  std::atomic<uint64_t> next_id_{1};
  std::atomic<bool> draining_{false}, stop_{false};
  std::thread reaper_;
  std::mutex reaper_mu_;
  std::condition_variable reaper_cv_, idle_cv_;
  std::mutex idle_mu_;
  friend struct TicketSink;
};

struct Host::Model {
  std::string name;
  std::unique_ptr<Backend> backend;
  int max_inflight = 16, max_queue = 64;
  int64_t queue_timeout_ns = 10'000'000'000LL;
  // Deadline-aware admission (0 = off): a request that would have to wait longer than this in the queue, by the
  // estimate (position in queue + 1) x service EWMA / max_inflight, gets 429 at once instead of queueing.
  int64_t max_queue_wait_ns = 0;
  double service_ewma_ns = 0;  // seat-hold time per finished request (EWMA, alpha 0.1); guarded by mu
  std::mutex mu;
  int inflight = 0;
  bool alone = false;  // the running request has the model to itself, whatever max_inflight is
  std::deque<std::shared_ptr<Ticket>> queue;
  ModelCounters c;
};

}  // namespace vc
