#include "synthesis.h"

#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include "../../core/src/registry/json_lite.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <thread>

namespace {

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using mm_tiny_voca::SynthesisOptions;
using mm_tiny_voca::Synthesizer;
using vc::Status;

constexpr std::array<std::string_view, 2> voices{"F2", "M2"};

struct Request {
  uint64_t id;
  int64_t deadline;
  std::string text;
  SynthesisOptions options;
  std::atomic<int32_t> cancellation{MM_OK};
};

void controls(std::string_view source, SynthesisOptions& options) {
  if (source.empty()) return;
  vc::json::Value control;
  std::string error;
  if (!vc::json::parse(source, &control, &error) || !control.is_object()) {
    throw std::invalid_argument("tiny-voca control must be a JSON object");
  }
  for (const auto& [key, value] : control.obj) {
    if (!value.is_number() || !std::isfinite(value.num)) throw std::invalid_argument("invalid tiny-voca control " + key);
    if (key == "pitch_shift" && std::abs(value.num) <= std::numeric_limits<float>::max()) {
      options.pitch_shift = static_cast<float>(value.num);
    } else if (key == "pitch_range" && value.num >= 0 && value.num <= 3) {
      options.pitch_range = static_cast<float>(value.num);
    } else {
      throw std::invalid_argument("invalid tiny-voca control " + key);
    }
  }
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, Backend cpu, const std::filesystem::path& path)
      : sink_(sink), cpu_(std::move(cpu)), model_(path, cpu_.get()), worker_([this] { run(); }) {}

  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS;
    out->sample_rate = model_.sample_rate();
    out->precision_tier = MM_TIER_P;
    std::snprintf(out->revision, sizeof out->revision, "%s", mm_tiny_voca::Pack::source_revision);
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (name) {
      const auto found = std::ranges::find(voices, std::string_view(name));
      if (found != voices.end()) {
        *out = static_cast<uint64_t>(found - voices.begin()) + 1;
        return Status::Ok();
      }
    }
    return invalid_voice();
  }

  Status voice_info(uint64_t voice, mm_voice_info* out) override {
    if (voice < 1 || voice > voices.size()) return invalid_voice();
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "%s", voices[voice - 1].data());
    return Status::Ok();
  }

  Status voices_json(std::string* out) override {
    *out = R"([{"name":"F2","kind":0},{"name":"M2","kind":0}])";
    return Status::Ok();
  }

  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& params) override {
    if (params.format != MM_FORMAT_PCM)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "tiny-voca emits PCM", "response_format");
    if (!params.text || !params.text_len) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be empty", "input");
    const auto voice = params.voice == MM_INVALID_ID ? 1 : params.voice;
    if (voice < 1 || voice > voices.size()) return invalid_voice();
    if (params.speed != 0 && !(params.speed >= 0.25 && params.speed <= 4))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "tiny-voca speed must be between 0.25 and 4", "speed");
    if (params.language && *params.language && std::string_view(params.language) != "en" &&
        !std::string_view(params.language).starts_with("en-"))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "tiny-voca reads English", "language");
    if (params.marking == MM_MARKING_WATERMARK || params.sampler.present || (params.flags & MM_REQ_NORMALIZE_OFF))
      return Status::Error(MM_ERR_UNSUPPORTED, "unsupported tiny-voca synthesis option", "control");

    auto job = std::make_unique<Request>();
    job->id = handle.id;
    job->deadline = params.deadline_ns;
    job->text.assign(params.text, params.text_len);
    job->options.voice = static_cast<int32_t>(voice - 1);
    if (params.speed != 0) job->options.speed = static_cast<float>(params.speed);
    const auto seed = params.flags & MM_REQ_SEED ? params.seed : static_cast<uint64_t>(vc::monotonic_ns());
    job->options.seed = static_cast<uint32_t>(seed);
    try {
      if (params.control_json) controls(params.control_json, job->options);
    } catch (const std::invalid_argument& error) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, error.what(), "control");
    }
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "tiny-voca is unloading");
      if (pending_ || active_) return Status::Error(MM_ERR_OVERLOADED, "tiny-voca is busy");
      pending_ = std::move(job);
    }
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto code = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (pending_ && pending_->id == id) mark_cancelled(*pending_, code);
    if (active_ && active_->id == id) mark_cancelled(*active_, code);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      if (pending_) mark_cancelled(*pending_, MM_ERR_CANCELLED);
      if (active_) mark_cancelled(*active_, MM_ERR_CANCELLED);
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
  static Status invalid_voice() { return Status::Error(MM_ERR_INVALID_VOICE, "tiny-voca voices are F2 and M2", "voice"); }

  static void mark_cancelled(Request& request, int32_t code) {
    int32_t expected = MM_OK;
    request.cancellation.compare_exchange_strong(expected, code);
  }

  static int32_t cancel_status(const Request& request) {
    const auto code = request.cancellation.load();
    if (code != MM_OK) return code;
    return request.deadline > 0 && vc::monotonic_ns() >= request.deadline ? MM_ERR_DEADLINE_EXCEEDED : MM_OK;
  }

  void run() {
    for (;;) {
      std::unique_ptr<Request> job;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return stopping_ || pending_; });
        if (!pending_) return;
        job = std::move(pending_);
        active_ = job.get();
      }
      auto status = Status::Ok();
      vc::EventRecord audio;
      audio.kind = MM_EVENT_AUDIO;
      audio.sample_rate = model_.sample_rate();
      audio.is_final = true;
      try {
        const auto pcm = model_.synthesize(job->text, job->options, [&] { return cancel_status(*job) != MM_OK; });
        if (pcm.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
          throw std::invalid_argument("tiny-voca audio is too long");
        audio.samples = static_cast<int32_t>(pcm.size());
        audio.data.reserve(pcm.size() * 2);
        for (const auto value : pcm) {
          const auto packed = static_cast<uint16_t>(std::lround(value * 32767.0f));
          audio.data.push_back(static_cast<uint8_t>(packed));
          audio.data.push_back(static_cast<uint8_t>(packed >> 8));
        }
      } catch (const std::invalid_argument& error) {
        status = Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input");
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
      }
      {
        std::lock_guard lock(mutex_);
        if (const auto code = cancel_status(*job); code != MM_OK) status = Status::Error(code, "tiny-voca request stopped");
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
  Backend cpu_;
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
  const char* name() const override { return "tiny-voca"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (ctx.device_kind != MM_DEVICE_CPU)
      return Status::Error(MM_ERR_NO_BACKEND, "tiny-voca requires a CPU backend", "backend");
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "a tiny-voca F32 GGUF is required", "pack");

    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &options, &error) || !options.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "tiny-voca options must be a JSON object", "options");
    int threads = mm_nemotron::default_threads();
    for (const auto& [key, value] : options.obj) {
      if (key != "threads" || !value.is_number() || value.num < 1 || value.num > 512 || value.num != std::floor(value.num))
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "tiny-voca takes threads from 1 to 512", "options");
      threads = static_cast<int>(value.num);
    }
    try {
      Backend cpu(mm_cohere_asr::init_cpu_backend(), ggml_backend_free);
      if (!cpu) return Status::Error(MM_ERR_NO_BACKEND, "tiny-voca CPU backend is unavailable", "backend");
      const auto cpu_registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
      const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
          ggml_backend_reg_get_proc_address(cpu_registry, "ggml_backend_set_n_threads"));
      if (set_threads) set_threads(cpu.get(), threads);
      const auto pack = std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack));
      *out = std::make_unique<Instance>(ctx.sink, std::move(cpu), pack);
      return Status::Ok();
    } catch (const std::exception& caught) {
      return Status::Error(MM_ERR_INTEGRITY, caught.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(tiny_voca) {
  static Plugin plugin;
  registry.add(&plugin);
}
