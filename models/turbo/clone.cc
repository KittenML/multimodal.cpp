#include "chatterbox/chatterbox.hpp"
#include "vc/audio.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "../../core/src/registry/json_lite.h"

#include <bit>
#include <condition_variable>
#include <cctype>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <random>
#include <thread>

namespace vc::turbo {
namespace {

constexpr auto kRate = chatterbox::kSampleRate;

bool decode_prompt(std::string_view input, chatterbox::Audio& prompt) {
  std::string bytes;
  if (!vc::decode_reference_base64(input, bytes)) return false;
  std::string error;
  if (!decode_wav(bytes, &prompt.samples, &prompt.sample_rate, &error) || !error.empty() ||
      prompt.sample_rate < 8000 || prompt.sample_rate > 192000)
    return false;
  const auto seconds = static_cast<double>(prompt.samples.size()) / prompt.sample_rate;
  return seconds > chatterbox::ChatterboxTurboTTS::MIN_PROMPT_SECONDS && seconds <= 60 &&
         std::all_of(prompt.samples.begin(), prompt.samples.end(), [](float x) { return std::isfinite(x); });
}

Status sampling(const mm_sampler& sampler, chatterbox::GenerationOptions& options) {
  constexpr auto supported = MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_P | MM_SAMPLER_HAS_TOP_K |
                             MM_SAMPLER_HAS_MAX_NEW_TOKENS | MM_SAMPLER_HAS_REPETITION_PENALTY;
  const auto invalid = [](const char* field) {
    return Status::Error(MM_ERR_INVALID_REQUEST, "invalid Chatterbox Turbo sampling value", field);
  };
  if (sampler.present & ~supported) return Status::Error(MM_ERR_UNSUPPORTED, "unsupported Turbo sampler field", "sampler");
  if (sampler.present & MM_SAMPLER_HAS_TEMPERATURE) {
    if (!std::isfinite(sampler.temperature) || sampler.temperature < 0 || sampler.temperature > 5)
      return invalid("temperature");
    options.temperature = static_cast<float>(sampler.temperature);
    options.do_sample = sampler.temperature > 0;
  }
  if (sampler.present & MM_SAMPLER_HAS_TOP_P) {
    if (!(sampler.top_p > 0 && sampler.top_p <= 1)) return invalid("top_p");
    options.top_p = static_cast<float>(sampler.top_p);
  }
  if (sampler.present & MM_SAMPLER_HAS_TOP_K) {
    if (sampler.top_k < 0 || sampler.top_k > chatterbox::kSpeechVocabSize) return invalid("top_k");
    options.top_k = sampler.top_k;
  }
  if (sampler.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) {
    if (sampler.max_new_tokens < 1 || sampler.max_new_tokens > 1000) return invalid("max_new_tokens");
    options.max_new_tokens = sampler.max_new_tokens;
  }
  if (sampler.present & MM_SAMPLER_HAS_REPETITION_PENALTY) {
    if (!(sampler.repetition_penalty > 0 && sampler.repetition_penalty <= 5)) return invalid("repetition_penalty");
    options.repetition_penalty = static_cast<float>(sampler.repetition_penalty);
  }
  return Status::Ok();
}

struct Job {
  uint64_t id;
  int64_t deadline;
  int32_t format;
  int32_t cancellation = MM_OK;
  bool normalize_loudness = true;
  bool streaming = false;
  std::string text;
  std::optional<chatterbox::Audio> reference;
  chatterbox::GenerationOptions options = chatterbox::ChatterboxTurboTTS::default_generation_options();
};

class CloneInstance final : public ModelInstance {
 public:
  CloneInstance(const LoadContext& ctx, bool sentence_streaming)
      : sink_(ctx.sink), sentence_streaming_(sentence_streaming),
        model_(chatterbox::ChatterboxTurboTTS::from_local(
            ctx.desc->pack, ctx.device_kind == MM_DEVICE_CUDA ? "cuda:" + std::to_string(ctx.device) : "cpu")) {
    if (model_.manifest().backend != "onnx") throw std::invalid_argument("onnx_clone expects a Turbo ONNX bundle");
    if (sentence_streaming_ && model_.manifest().perth_encoder.empty())
      throw std::invalid_argument("sentence_streaming needs a Turbo bundle with the Perth watermark encoder");
    const auto conditionals = std::filesystem::path(ctx.desc->pack) / "default-conditionals.json";
    if (std::filesystem::exists(conditionals)) model_.load_conditionals(conditionals.string());
    if (model_.has_conditionals()) default_voice_ = model_.conditionals();
    worker_ = std::thread(&CloneInstance::run, this);
  }
  ~CloneInstance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_TTS_REFERENCE_AUDIO;
    if (sentence_streaming_) out->caps |= MM_CAP_STREAM_AUDIO_OUT;
    if (!model_.manifest().perth_encoder.empty()) out->caps |= MM_CAP_MARKING;
    out->sample_rate = kRate;
  }
  Status voice_lookup(const char* name, uint64_t* id) override {
    if (name && *name && std::string_view(name) != "default")
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown Chatterbox Turbo voice", "voice");
    *id = 1;
    return Status::Ok();
  }
  Status voice_info(uint64_t id, mm_voice_info* out) override {
    if (id != 1) return Status::Error(MM_ERR_INVALID_VOICE, "unknown Chatterbox Turbo voice", "voice");
    std::snprintf(out->name, sizeof(out->name), "default");
    std::snprintf(out->language, sizeof(out->language), "en");
    return Status::Ok();
  }
  Status tts_submit(const RequestHandle& handle, const mm_tts_params& params) override {
    const bool streaming = params.output == MM_OUTPUT_STREAM && sentence_streaming_;
    const bool buffered = params.output == MM_OUTPUT_COMPLETE || params.output == MM_OUTPUT_STREAM_FILE;
    if (!buffered && !streaming) return unsupported("incremental audio");
    if (params.format != MM_FORMAT_PCM && params.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "Turbo clone returns PCM or float32", "response_format");
    if (!params.text || !params.text_len || std::memchr(params.text, '\0', params.text_len))
      return Status::Error(MM_ERR_INVALID_INPUT, "expected nonempty text without NUL", "input");
    if (params.voice > 1) return Status::Error(MM_ERR_INVALID_VOICE, "unknown Chatterbox Turbo voice", "voice");
    if (params.language && *params.language && std::string_view(params.language) != "en" &&
        !std::string_view(params.language).starts_with("en-"))
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "Chatterbox Turbo expects English", "language");
    if (params.speed != 0 && params.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "Chatterbox Turbo supports speed 1.0 only", "speed");
    if (params.flags & MM_REQ_NORMALIZE_OFF) return unsupported("text normalization override");
    if ((params.marking == MM_MARKING_WATERMARK && model_.manifest().perth_encoder.empty()) ||
        (params.marking == MM_MARKING_NONE && !model_.manifest().perth_encoder.empty()))
      return unsupported("requested marking on this Turbo bundle");
    Job job{.id = handle.id, .deadline = params.deadline_ns, .format = params.format,
            .streaming = streaming, .text = std::string(params.text, params.text_len), .reference = std::nullopt};
    if (auto status = sampling(params.sampler, job.options); !status.ok()) return status;
    job.options.seed = params.flags & MM_REQ_SEED ? params.seed : std::random_device{}();
    try {
      json::Value controls;
      std::string error;
      if (!json::parse(params.control_json ? params.control_json : "{}", &controls, &error) || !controls.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "expected a control object", "control");
      for (const auto& [key, value] : controls.obj) {
        if (key == "reference_audio_b64") {
          job.reference.emplace();
          if (!value.is_string() || !decode_prompt(value.str, *job.reference))
            return Status::Error(MM_ERR_INVALID_REQUEST, "reference must be a PCM WAV longer than 5 and at most 60 seconds",
                                 "reference_audio_b64");
        } else if (key == "norm_loudness") {
          if (!value.is_bool()) return Status::Error(MM_ERR_INVALID_REQUEST, "norm_loudness must be a boolean", "norm_loudness");
          job.normalize_loudness = value.b;
        } else {
          return unsupported(key.c_str());
        }
      }
      if (!job.reference && !default_voice_)
        return Status::Error(MM_ERR_INVALID_REQUEST, "this bundle needs per-request reference audio", "reference_audio_b64");
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
      queue_.push_back(std::move(job));
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error.what());
    }
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto code = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancellation = code;
    for (auto& job : queue_) if (job.id == id) job.cancellation = code;
    return Status::Ok();
  }
  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      if (active_) active_->cancellation = MM_ERR_CANCELLED;
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

 private:
  static Status terminal(const Job& job) {
    if (job.cancellation == MM_ERR_CANCELLED) return Status::Error(MM_ERR_CANCELLED, "request cancelled");
    if (job.cancellation == MM_ERR_DEADLINE_EXCEEDED || (job.deadline > 0 && monotonic_ns() >= job.deadline))
      return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "request deadline exceeded");
    return Status::Ok();
  }
  static EventRecord encode(const chatterbox::Audio& waveform, int32_t format) {
    if (waveform.sample_rate != kRate || waveform.samples.empty() || waveform.samples.size() > kRate * 60u)
      throw std::runtime_error("invalid Chatterbox Turbo waveform length or sample rate");
    EventRecord event;
    event.kind = MM_EVENT_AUDIO;
    event.sample_rate = kRate;
    event.samples = static_cast<int32_t>(waveform.samples.size());
    event.sample_begin = 0;
    event.chunk_index = 0;
    event.is_final = 1;
    const int bytes = format == MM_FORMAT_F32 ? 4 : 2;
    event.data.reserve(waveform.samples.size() * bytes);
    for (float sample : waveform.samples) {
      if (!std::isfinite(sample)) throw std::runtime_error("non-finite Chatterbox Turbo audio sample");
      const auto bits = bytes == 4 ? std::bit_cast<uint32_t>(sample) :
                        static_cast<uint16_t>(std::clamp(std::lround(std::clamp(sample, -1.f, 1.f) * 32768), -32768L, 32767L));
      for (int index = 0; index < bytes; ++index) event.data.push_back(static_cast<uint8_t>(bits >> (8 * index)));
    }
    return event;
  }
  EventRecord synthesize(const Job& job) {
    const auto waveform = job.reference ? model_.generate(job.text, *job.reference, job.options, job.normalize_loudness)
                                        : model_.generate(job.text, *default_voice_, job.options);
    return encode(waveform, job.format);
  }
  Status stream(const Job& job) {
    if (job.reference) model_.prepare_conditionals(*job.reference, job.normalize_loudness);
    else model_.prepare_conditionals(*default_voice_);
    const std::string_view text = job.text;
    std::vector<std::string_view> sentences;
    size_t start = 0;
    for (size_t end = text.find_first_of(".!?\n"); end != std::string_view::npos;
         end = text.find_first_of(".!?\n", end + 1)) {
      const auto next = end + 1;
      if (end == start || (next < text.size() && !std::isspace(static_cast<unsigned char>(text[next])))) continue;
      sentences.push_back(text.substr(start, next - start));
      start = text.find_first_not_of(" \t\r\n", next);
      if (start == std::string_view::npos) break;
    }
    if (start < text.size()) sentences.push_back(text.substr(start));
    if (sentences.empty()) sentences.push_back(text);

    int64_t offset = 0;
    for (size_t chunk = 0; chunk < sentences.size(); ++chunk) {
      {
        std::lock_guard lock(mutex_);
        if (auto status = terminal(job); !status.ok()) return status;
      }
      auto options = job.options;
      options.seed += chunk;
      auto event = encode(model_.generate(std::string(sentences[chunk]), options), job.format);
      {
        std::lock_guard lock(mutex_);
        if (auto status = terminal(job); !status.ok()) return status;
      }
      event.sample_begin = offset;
      event.chunk_index = static_cast<int32_t>(chunk);
      event.is_final = chunk + 1 == sentences.size();
      offset += event.samples;
      sink_->publish(job.id, std::move(event));
    }
    return Status::Ok();
  }
  void run() {
    for (;;) {
      Job job{};
      Status result;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        active_ = &job;
        result = terminal(job);
      }
      EventRecord audio;
      if (result.ok()) {
        try {
          if (job.streaming) result = stream(job);
          else audio = synthesize(job);
        } catch (const std::exception& error) {
          result = Status::Error(MM_ERR_INTERNAL, error.what());
        }
      }
      {
        std::lock_guard lock(mutex_);
        if (auto ended = terminal(job); !ended.ok()) result = std::move(ended);
        active_ = nullptr;
      }
      if (result.ok() && !job.streaming) sink_->publish(job.id, std::move(audio));
      EventRecord done;
      done.kind = MM_EVENT_DONE;
      done.status = result.code;
      done.has_error = !result.ok();
      if (done.has_error) fill_error(result, &done.error);
      sink_->publish(job.id, std::move(done));
    }
  }

  EventSink* sink_;
  bool sentence_streaming_;
  chatterbox::ChatterboxTurboTTS model_;
  std::optional<chatterbox::Conditionals> default_voice_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Job> queue_;
  Job* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace

Status load_clone(const LoadContext& ctx, bool sentence_streaming, std::unique_ptr<ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CPU
#if defined(MM_TURBO_CLONE_CUDA)
      && ctx.device_kind != MM_DEVICE_CUDA
#endif
  ) return Status::Error(MM_ERR_NO_BACKEND, "the Turbo ONNX clone SDK has no support for this device", "device");
  try {
    *out = std::make_unique<CloneInstance>(ctx, sentence_streaming);
    return Status::Ok();
  } catch (const std::exception& error) {
    return Status::Error(MM_ERR_INVALID_REQUEST, error.what(), "pack");
  }
}

}  // namespace vc::turbo
