#include "synthesis.h"

#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;
using vc::Status;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using mm_supertonic3::CustomStyle;
using mm_supertonic3::SynthesisOptions;
using mm_supertonic3::Synthesizer;

constexpr auto kRevision = "3cadd1ee6394adea1bd021217a0e650ede09a323";
constexpr std::array<const char*, 10> kVoices{"M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"};
constexpr uint32_t kCaps = MM_CAP_TTS;

struct Request {
  uint64_t id;
  int64_t deadline;
  std::string text;
  std::string language;
  SynthesisOptions options;
  std::vector<float> duration_style, text_style;
  std::atomic<int32_t> cancelled{MM_OK};
};

void read_style_values(const json& leaf, std::vector<float>& values, std::size_t limit, unsigned depth) {
  if (leaf.is_array() && depth < 3) {
    for (const auto& item : leaf) read_style_values(item, values, limit, depth + 1);
    return;
  }
  if (!leaf.is_number() || values.size() == limit) throw std::invalid_argument("invalid Supertonic voice style values");
  const float value = leaf.get<float>();
  if (!std::isfinite(value)) throw std::invalid_argument("non-finite Supertonic voice style value");
  values.push_back(value);
}

void read_style(const json& object, const char* key, std::array<int, 3> shape, std::vector<float>& values) {
  const auto& item = object.at(key);
  if (item.at("dims") != shape) throw std::invalid_argument("invalid Supertonic voice style dimensions");
  const std::size_t count = shape[0] * shape[1] * shape[2];
  values.reserve(count);
  read_style_values(item.at("data"), values, count, 0);
  if (values.size() != count) throw std::invalid_argument("invalid Supertonic voice style length");
}

void parse_controls(std::string_view input, Request& job) {
  if (input.empty()) return;
  const auto root = json::parse(input);
  if (!root.is_object()) throw std::invalid_argument("Supertonic controls must be a JSON object");
  for (const auto& [key, value] : root.items()) {
    if (key == "steps" && value.is_number_integer() && value >= 1 && value <= 100) {
      job.options.steps = value.get<int>();
    } else if (key == "max_chunk_length" && value.is_number_integer() && value >= 10 && value <= 1000) {
      job.options.chunk_characters = value.get<std::size_t>();
    } else if (key == "silence_duration" && value.is_number() && value >= 0 && value <= 60) {
      job.options.silence_seconds = value.get<float>();
    } else if (key == "voice_style" && value.is_object()) {
      read_style(value, "style_dp", {1, 8, 16}, job.duration_style);
      read_style(value, "style_ttl", {1, 50, 256}, job.text_style);
    } else {
      throw std::invalid_argument("invalid Supertonic control " + key);
    }
  }
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, Backend cpu, Backend gpu, const std::filesystem::path& pack)
      : sink_(sink), cpu_(std::move(cpu)), gpu_(std::move(gpu)), model_(pack, cpu_.get(), gpu_.get()),
        worker_([this] { process(); }) {}

  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = kCaps;
    out->sample_rate = Synthesizer::kSampleRate;
    out->precision_tier = MM_TIER_P;
    std::snprintf(out->revision, sizeof out->revision, "%s", kRevision);
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    for (std::size_t i = 0; name && i < kVoices.size(); ++i) {
      if (std::string_view(name) != kVoices[i]) continue;
      *out = i + 1;
      return Status::Ok();
    }
    return Status::Error(MM_ERR_INVALID_VOICE, "unknown Supertonic preset", "voice");
  }

  Status voice_info(uint64_t voice, mm_voice_info* out) override {
    if (voice < 1 || voice > kVoices.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown Supertonic preset", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "%s", kVoices[voice - 1]);
    return Status::Ok();
  }

  Status voices_json(std::string* out) override {
    json voices = json::array();
    for (const auto* voice : kVoices) voices.push_back({{"name", voice}, {"kind", 0}});
    *out = voices.dump();
    return Status::Ok();
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "Supertonic emits PCM", "response_format");
    if (!p.text || !p.text_len) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be empty", "input");
    const auto voice = p.voice == MM_INVALID_ID ? 1 : p.voice;
    if (voice < 1 || voice > kVoices.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown Supertonic preset", "voice");
    if (p.speed != 0 && !(p.speed >= 0.7 && p.speed <= 2))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Supertonic speed must be between 0.7 and 2", "speed");
    if (p.marking == MM_MARKING_WATERMARK || p.sampler.present || (p.flags & MM_REQ_NORMALIZE_OFF))
      return Status::Error(MM_ERR_UNSUPPORTED, "unsupported Supertonic synthesis option", "control");
    try {
      auto job = std::make_unique<Request>();
      job->id = h.id;
      job->deadline = p.deadline_ns;
      job->text.assign(p.text, p.text_len);
      job->language = p.language ? p.language : "";
      job->options.voice = kVoices[voice - 1];
      job->options.language = job->language;
      if (p.speed != 0) job->options.speed = static_cast<float>(p.speed);
      if (p.flags & MM_REQ_SEED) job->options.seed = p.seed;
      else job->options.seed = static_cast<uint64_t>(vc::monotonic_ns());
      if (p.control_json) parse_controls(p.control_json, *job);
      {
        std::lock_guard lock(mutex_);
        if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Supertonic is unloading");
        if (pending_ || (active_ && cancel_status(*active_) == MM_OK)) {
          return Status::Error(MM_ERR_OVERLOADED, "Supertonic is busy");
        }
        pending_ = std::move(job);
      }
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, error.what(), "control");
    }
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto code = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (pending_ && pending_->id == id) cancel_once(*pending_, code);
    if (active_ && active_->id == id) cancel_once(*active_, code);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      if (pending_) cancel_once(*pending_, MM_ERR_CANCELLED);
      if (active_) cancel_once(*active_, MM_ERR_CANCELLED);
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
  static void cancel_once(Request& job, int32_t status) {
    int32_t value = MM_OK;
    job.cancelled.compare_exchange_strong(value, status);
  }

  static int32_t cancel_status(const Request& job) {
    const auto code = job.cancelled.load();
    if (code != MM_OK) return code;
    return job.deadline > 0 && vc::monotonic_ns() >= job.deadline ? MM_ERR_DEADLINE_EXCEEDED : MM_OK;
  }

  static void append_pcm(vc::EventRecord& result, std::span<const float> pcm) {
    if (pcm.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max() - result.samples)) {
      throw std::invalid_argument("Supertonic audio is too long");
    }
    result.data.reserve(result.data.size() + pcm.size() * 2);
    for (const float value : pcm) {
      const auto bytes = static_cast<uint16_t>(std::lround(std::clamp(value, -1.0f, 1.0f) * 32767.0f));
      result.data.push_back(static_cast<uint8_t>(bytes));
      result.data.push_back(static_cast<uint8_t>(bytes >> 8));
    }
    result.samples += static_cast<int32_t>(pcm.size());
  }

  void process() {
    for (;;) {
      std::unique_ptr<Request> job;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return stopping_ || pending_; });
        if (!pending_) return;
        job = std::move(pending_);
        active_ = job.get();
      }
      Status status = Status::Ok();
      vc::EventRecord audio;
      audio.kind = MM_EVENT_AUDIO;
      audio.sample_rate = Synthesizer::kSampleRate;
      audio.is_final = true;
      try {
        const CustomStyle custom{job->duration_style, job->text_style};
        if (cancel_status(*job) == MM_OK) {
          model_.synthesize(job->text, job->options, [&](auto pcm) { append_pcm(audio, pcm); },
                            [&] { return cancel_status(*job) != MM_OK; },
                            custom.duration.empty() ? nullptr : &custom);
        }
        if (audio.data.empty()) status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, "Supertonic emitted no audio");
      } catch (const std::invalid_argument& error) {
        status = Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input");
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
      }
      {
        std::lock_guard lock(mutex_);
        if (const auto cancelled = cancel_status(*job); cancelled != MM_OK)
          status = Status::Error(cancelled, "Supertonic request stopped");
        if (status.ok()) sink_->publish(job->id, std::move(audio));
        active_ = nullptr;
      }
      vc::EventRecord done;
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
  Backend cpu_, gpu_;
  Synthesizer model_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::unique_ptr<Request> pending_;
  Request* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "supertonic-3"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* device = nullptr;
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: device = "CUDA"; break;
      case MM_DEVICE_HIP: device = "ROCm"; break;
      case MM_DEVICE_METAL: device = "MTL"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Supertonic requires CPU, CUDA, ROCm or Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "a Supertonic 3 GGUF is required", "pack");
    try {
      const auto options = json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json);
      if (!options.is_object()) throw std::invalid_argument("Supertonic options must be a JSON object");
      int threads = mm_nemotron::default_threads();
      for (const auto& [key, value] : options.items()) {
        if (key != "threads" || !value.is_number_integer() || value < 1 || value > 512)
          return Status::Error(MM_ERR_INVALID_ARGUMENT, "Supertonic takes threads from 1 to 512", "options");
        threads = value.get<int>();
      }
      Backend cpu(mm_cohere_asr::init_cpu_backend(), ggml_backend_free);
      Backend gpu(nullptr, ggml_backend_free);
      if (!cpu) return Status::Error(MM_ERR_NO_BACKEND, "Supertonic CPU backend is unavailable", "backend");
      const auto cpu_registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
      const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
          ggml_backend_reg_get_proc_address(cpu_registry, "ggml_backend_set_n_threads"));
      if (set_threads) set_threads(cpu.get(), threads);
      if (device) {
        const auto registry = ggml_backend_reg_by_name(device);
        if (registry && ctx.device >= 0 && static_cast<std::size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
          gpu.reset(ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, ctx.device), nullptr));
        }
        if (!gpu) return Status::Error(MM_ERR_NO_BACKEND, "Supertonic GPU backend is unavailable", "backend");
      }
      const auto pack = std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack));
      *out = std::make_unique<Instance>(ctx.sink, std::move(cpu), std::move(gpu), pack);
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(supertonic3) {
  static Plugin plugin;
  registry.add(&plugin);
}
