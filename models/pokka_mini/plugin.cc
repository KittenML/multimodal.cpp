// Pokka Mini 1.1: English preset speech, buffered or streamed, on any ggml device.
#include "english_frontend.h"
#include "long_text.h"
#include "synthesis.h"
#include "weights.h"

#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <gguf.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;
using vc::EventRecord;
using vc::Status;

constexpr auto kRevision = "1d01f1defb43f71f35869675f0dd00be3a366ed1";
constexpr auto kCaps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Metadata = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

const char* gguf_string(const gguf_context* metadata, const char* name) {
  const auto key = gguf_find_key(metadata, name);
  if (key < 0 || gguf_get_kv_type(metadata, key) != GGUF_TYPE_STRING)
    throw std::runtime_error(std::string("missing Pokka metadata: ") + name);
  return gguf_get_val_str(metadata, key);
}

uint32_t gguf_u32(const gguf_context* metadata, const char* name) {
  const auto key = gguf_find_key(metadata, name);
  if (key < 0 || gguf_get_kv_type(metadata, key) != GGUF_TYPE_UINT32)
    throw std::runtime_error(std::string("missing Pokka metadata: ") + name);
  return gguf_get_val_u32(metadata, key);
}

struct Request {
  uint64_t id;
  std::string text, variety;
  ggml_tensor* voice;
  mm_pokka::SynthesisOptions options;
  int64_t deadline;
  bool stream;
  std::atomic<int32_t> cancellation{MM_OK};
};

void append_pcm(std::vector<uint8_t>& bytes, std::span<const float> samples) {
  bytes.reserve(bytes.size() + samples.size() * 2);
  for (const float value : samples) {
    if (!std::isfinite(value)) throw std::runtime_error("Pokka Mini produced non-finite PCM");
    const auto sample = std::lround(std::clamp(value, -1.0f, 1.0f) * 32768.0f);
    const auto bits = static_cast<uint16_t>(std::clamp(sample, -32768l, 32767l));
    bytes.push_back(static_cast<uint8_t>(bits));
    bytes.push_back(static_cast<uint8_t>(bits >> 8));
  }
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, Backend backend, const std::filesystem::path& pack, const gguf_context* metadata,
           int cpu_threads, int gpu_device)
      : sink_(sink), backend_(std::move(backend)), weights_(pack, backend_.get()),
        runner_(backend_.get(), weights_.get(), cpu_threads, gpu_device) {
    const auto registry = json::parse(gguf_string(metadata, "pokka_mini.voices.registry_json"));
    const auto preferred = registry.at("default_by_lang").at("en").get<std::string>();
    for (const auto& voice : registry.at("voices")) {
      if (voice.at("lang") != "en") throw std::runtime_error("expected English Pokka presets");
      const auto name = voice.at("id").get<std::string>();
      uint64_t ignored;
      if (voice_lookup(name.c_str(), &ignored).ok())
        throw std::runtime_error("duplicate Pokka preset: " + name);
      auto* tensor = ggml_get_tensor(weights_.get(), ("voice." + name).c_str());
      if (!tensor) throw std::runtime_error("missing Pokka preset tensor: " + name);
      voices_.push_back({name, tensor});
      if (name == preferred) default_voice_ = voices_.size();
    }
    if (!default_voice_) throw std::runtime_error("missing the default English Pokka preset");
    frontend_ = std::make_unique<mm_pokka::EnglishFrontend>(metadata);
    const auto config = json::parse(gguf_string(metadata, "pokka_mini.synthesis.defaults_json"));
    // The publisher's and audio.cpp's runtimes speak at 0.25; the bundle's 0.3 is its training default.
    defaults_.temperature = 0.25f;
    defaults_.eos_threshold = config.at("eos_threshold").get<float>();
    defaults_.min_steps_before_eos = config.at("min_steps_before_eos").get<int32_t>();
    defaults_.steps_after_eos = config.at("steps_after_eos").get<int32_t>();
    defaults_.chunk_frames = config.at("mimi_chunk_frames").get<int32_t>();
    if (config.at("sample_rate") != mm_pokka::SynthesisRunner::kSampleRate || config.at("lsd_decode_steps") != 1 ||
        defaults_.min_steps_before_eos < 0 || defaults_.steps_after_eos < 1 || defaults_.chunk_frames < 1 ||
        !std::isfinite(defaults_.eos_threshold) || !std::isfinite(defaults_.temperature) || defaults_.temperature < 0)
      throw std::runtime_error("invalid Pokka synthesis defaults");
    worker_ = std::thread([this] { work(); });
  }

  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = kCaps;
    out->sample_rate = mm_pokka::SynthesisRunner::kSampleRate;
    out->precision_tier = MM_TIER_P;
    std::snprintf(out->revision, sizeof out->revision, "%s", kRevision);
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    for (size_t i = 0; name && i < voices_.size(); ++i) {
      if (voices_[i].name == name) {
        *out = i + 1;
        return Status::Ok();
      }
    }
    return Status::Error(MM_ERR_INVALID_VOICE, "unknown Pokka preset", "voice");
  }

  Status voice_info(uint64_t id, mm_voice_info* out) override {
    if (id < 1 || id > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown Pokka preset", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "%s", voices_[id - 1].name.c_str());
    std::snprintf(out->language, sizeof out->language, "%s", "en");
    return Status::Ok();
  }

  Status voices_json(std::string* out) override {
    json voices = json::array();
    for (const auto& voice : voices_) voices.push_back({{"name", voice.name}, {"language", "en"}, {"kind", 0}});
    *out = voices.dump();
    return Status::Ok();
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    try {
      if (p.format != MM_FORMAT_PCM)
        return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "Pokka emits PCM", "response_format");
      if (!p.text || std::string_view(p.text, p.text_len).find_first_not_of(" \t\r\n") == std::string_view::npos)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
      const std::string_view language = p.language && *p.language ? p.language : "en-US";
      if (language != "en" && language != "en-US" && language != "en-GB" && language != "en-AU")
        return Status::Error(MM_ERR_INVALID_LANGUAGE, "Pokka Mini speaks English", "language");
      const uint64_t voice = p.voice == MM_INVALID_ID ? default_voice_ : p.voice;
      if (voice < 1 || voice > voices_.size())
        return Status::Error(MM_ERR_INVALID_VOICE, "unknown Pokka preset", "voice");
      if (p.speed != 0 && p.speed != 1)
        return Status::Error(MM_ERR_UNSUPPORTED, "Pokka Mini supports speed 1.0", "speed");
      if (p.marking == MM_MARKING_WATERMARK)
        return Status::Error(MM_ERR_UNSUPPORTED, "Pokka Mini does not provide a watermark", "marking");
      if (p.flags & MM_REQ_NORMALIZE_OFF)
        return Status::Error(MM_ERR_UNSUPPORTED, "Pokka Mini requires English text normalization", "input");
      if (p.sampler.present & ~uint32_t(MM_SAMPLER_HAS_TEMPERATURE))
        return Status::Error(MM_ERR_UNSUPPORTED, "Pokka Mini supports the temperature sampler control", "sampler");
      if (p.control_json && *p.control_json) {
        const auto control = json::parse(p.control_json, nullptr, false);
        if (!control.is_object())
          return Status::Error(MM_ERR_INVALID_REQUEST, "Pokka controls must be a JSON object", "control");
        if (!control.empty())
          return Status::Error(MM_ERR_UNSUPPORTED, "Pokka Mini takes no extra controls", "control");
      }

      auto job = std::make_unique<Request>();
      job->id = h.id;
      job->text.assign(p.text, p.text_len);
      job->variety = language;
      job->voice = voices_[voice - 1].tensor;
      job->options = defaults_;
      job->deadline = p.deadline_ns;
      job->stream = p.output != MM_OUTPUT_COMPLETE;  // a file built from the stream arrives in pieces too
      if (p.flags & MM_REQ_SEED) job->options.seed = p.seed;
      if (p.sampler.present & MM_SAMPLER_HAS_TEMPERATURE) {
        const float temperature = static_cast<float>(p.sampler.temperature);
        if (!(temperature >= 0.0f && temperature <= 100.0f))
          return Status::Error(MM_ERR_INVALID_REQUEST, "temperature must be from 0 to 100", "temperature");
        job->options.temperature = temperature;
      }
      {
        std::lock_guard lock(mutex_);
        if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Pokka is unloading");
        // One request runs at a time, far faster than real time; the ones that arrive meanwhile wait their turn.
        if (queue_.size() >= kWaiting) return Status::Error(MM_ERR_OVERLOADED, "Pokka is busy");
        queue_.push_back(std::move(job));
      }
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
    }
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::lock_guard lock(mutex_);
    const int32_t status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    for (const auto& job : queue_)
      if (job->id == id) mark_cancel(*job, status);
    if (active_ && active_->id == id) mark_cancel(*active_, status);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      for (const auto& job : queue_) mark_cancel(*job, MM_ERR_CANCELLED);
      if (active_) mark_cancel(*active_, MM_ERR_CANCELLED);
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
  struct Voice {
    std::string name;
    ggml_tensor* tensor;
  };

  static void mark_cancel(Request& job, int32_t status) {
    int32_t expected = MM_OK;
    job.cancellation.compare_exchange_strong(expected, status);
  }

  static int32_t cancellation(const Request& job) {
    const auto status = job.cancellation.load();
    if (status != MM_OK) return status;
    return job.deadline > 0 && vc::monotonic_ns() >= job.deadline ? MM_ERR_DEADLINE_EXCEEDED : MM_OK;
  }

  static EventRecord audio_event(std::vector<uint8_t>& buffer, int64_t position, int32_t chunk, bool final) {
    EventRecord event;
    event.kind = MM_EVENT_AUDIO;
    event.sample_rate = mm_pokka::SynthesisRunner::kSampleRate;
    event.sample_begin = position;
    event.samples = static_cast<int32_t>(buffer.size() / 2);
    event.chunk_index = chunk;
    event.is_final = final;
    event.data.swap(buffer);
    return event;
  }

  Status synthesize(const Request& job, EventRecord& final_audio) {
    const auto language = job.variety == "en" ? "en-US" : job.variety;
    std::vector<std::vector<int32_t>> parts;
    try {
      parts = frontend_->encode(job.text, language, mm_pokka::kPartTokens);
    } catch (const mm_pokka::TextTooLong& error) {
      return Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input");
    }
    if (parts.empty())
      return Status::Error(MM_ERR_INVALID_INPUT, "Pokka Mini found no English words or numbers to say", "input");

    std::vector<uint8_t> buffer;
    int64_t position = 0;
    int32_t chunk = 0;
    const auto cancelled = [&] { return cancellation(job) != MM_OK; };
    const auto collect_pcm = [&](std::span<const float> pcm) {
      if (cancelled()) return false;
      append_pcm(buffer, pcm);
      return !cancelled();
    };
    const auto publish_pcm = [&](std::span<const float> pcm) {
      if (!collect_pcm(pcm)) return false;
      if (job.stream) {
        std::lock_guard lock(mutex_);
        if (cancelled()) return false;
        auto event = audio_event(buffer, position, chunk++, false);
        position += event.samples;
        sink_->publish(job.id, std::move(event));
      }
      return true;
    };
    for (size_t i = 0; i < parts.size() && !cancelled(); ++i) {
      const auto& tokens = parts[i];
      auto options = job.options;
      // The publisher's frame budget for one text: a voice that never ends stops in proportion to what it was given.
      options.max_frames = static_cast<int32_t>(std::clamp<size_t>(4 * tokens.size() + 20, 32, 300));
      // The last piece's last audio is held back: it is published with the end of the request.
      mm_pokka::SynthesisRunner::AudioSink on_final_audio;
      if (job.stream && i + 1 == parts.size()) on_final_audio = collect_pcm;
      const auto stats = runner_.synthesize(tokens, job.voice, options, publish_pcm, cancelled, {}, {}, on_final_audio);
      if (stats.cancelled) break;
      if (const auto error = mm_pokka::cut_error(stats.frames, stats.eos_frame, options.max_frames); !error.empty())
        return Status::Error(MM_ERR_INVALID_INPUT, error, "input");
    }
    if (cancelled()) return Status::Ok();
    if (buffer.empty())
      return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED,
                           job.stream ? "Pokka produced no final PCM" : "Pokka produced no PCM");
    final_audio = audio_event(buffer, position, chunk, true);
    return Status::Ok();
  }

  void work() {
    for (;;) {
      std::unique_ptr<Request> job;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        active_ = job.get();
      }

      Status status = Status::Ok();
      EventRecord final_audio;
      try {
        if (cancellation(*job) == MM_OK) status = synthesize(*job, final_audio);
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
      }
      {
        std::lock_guard lock(mutex_);
        const auto code = cancellation(*job);
        if (code != MM_OK)
          status = Status::Error(code, code == MM_ERR_CANCELLED ? "Pokka request cancelled" : "Pokka deadline exceeded");
        // Arbitrate cancellation before committing the last PCM for either output mode.
        if (status.ok()) sink_->publish(job->id, std::move(final_audio));
        active_ = nullptr;
      }
      EventRecord done;
      done.kind = MM_EVENT_DONE;
      done.status = status.code;
      if (!status.ok()) {
        done.has_error = true;
        vc::fill_error(status, &done.error);
      }
      sink_->publish(job->id, std::move(done));
    }
  }

  vc::EventSink* sink_;
  Backend backend_;
  mm_pokka::Weights weights_;
  mm_pokka::SynthesisRunner runner_;
  std::unique_ptr<mm_pokka::EnglishFrontend> frontend_;
  std::vector<Voice> voices_;
  uint64_t default_voice_ = 0;
  mm_pokka::SynthesisOptions defaults_;
  std::mutex mutex_;
  std::condition_variable ready_;
  static constexpr std::size_t kWaiting = 32;
  std::deque<std::unique_ptr<Request>> queue_;
  Request* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "pokka-mini"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;  // the ggml registry of the GPU asked for
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Pokka Mini runs on the CPU, CUDA, ROCm or Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "a Pokka Mini GGUF is required", "pack");
    try {
      const auto pack = std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack));
      Metadata metadata(gguf_init_from_file(reinterpret_cast<const char*>(pack.u8string().c_str()), {true, nullptr}), gguf_free);
      if (!metadata || std::string_view(gguf_string(metadata.get(), "general.architecture")) != "pokka_mini" ||
          std::string_view(gguf_string(metadata.get(), "pokka_mini.source.model_revision")) != kRevision ||
          gguf_u32(metadata.get(), "pokka_mini.layout_version") != 1)
        return Status::Error(MM_ERR_INTEGRITY, "Pokka pack does not match the pinned revision and layout", "pack");
      const auto file_type = gguf_u32(metadata.get(), "general.file_type");
      if (file_type != 0 && file_type != 1 && file_type != 7)
        return Status::Error(MM_ERR_INTEGRITY, "Pokka packs are f32, f16 or q8_0", "pack");
      const auto options = json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, nullptr, false);
      if (!options.is_object())
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "Pokka options must be a JSON object", "options");
      int threads = 0;
      for (const auto& [key, value] : options.items()) {
        if (key != "threads" || !value.is_number_integer() || value < 1 || value > 512)
          return Status::Error(MM_ERR_INVALID_ARGUMENT, "Pokka takes threads, from 1 to 512", "options");
        threads = value.get<int>();
      }

      mm_cohere_asr::load_backends();  // release packages build ggml with its backends as modules
      Backend backend(nullptr, ggml_backend_free);
      int cpu_threads = 0;  // not zero on the CPU alone, which runs on the CPU engine
      if (!wanted) {
        backend.reset(mm_cohere_asr::init_cpu_backend());
        if (backend) {
          const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
          const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
              ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
          // At most half the CPUs: ggml's OpenMP threads spin while they wait, and with a thread on every CPU one other
          // busy program stalls each of its barriers.
          const int half = std::max(1, static_cast<int>(vc::platform::usable_cpus() / 2));
          cpu_threads = threads ? threads : std::min(mm_nemotron::default_threads(), half);
          if (set_threads) set_threads(backend.get(), cpu_threads);
        }
      } else if (const auto registry = ggml_backend_reg_by_name(wanted);
                 registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
        backend.reset(ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr));
      }
      if (!backend)
        return Status::Error(MM_ERR_NO_BACKEND,
                             std::string("Pokka Mini cannot use ") + (wanted ? wanted : "CPU") + " device " +
                                 std::to_string(ctx.device) + ". Check the driver or run on the CPU.",
                             "backend");
      *out = std::make_unique<Instance>(ctx.sink, std::move(backend), pack, metadata.get(), cpu_threads,
                                        wanted && (std::string_view(wanted) == "CUDA" || std::string_view(wanted) == "MTL") ? ctx.device : -1);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for Pokka Mini", "backend");
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack");
    }
  }
};
}  // namespace

MM_DECLARE_PLUGINS(pokka_mini) {
  static Plugin plugin;
  registry.add(&plugin);
}
