#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include <kitten_tq2_cpu.h>

#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

namespace {
using vc::Status;
constexpr int kRate = 24000;
using Model = std::unique_ptr<kt2cpu_model, decltype(&kt2cpu_close)>;

vc::json::Value object(const char* input) {
  vc::json::Value value;
  std::string error;
  if (!vc::json::parse(input ? input : "{}", &value, &error) || !value.is_object())
    throw std::invalid_argument("expected a JSON object: " + error);
  return value;
}

Model open(const vc::LoadContext& ctx) {
  const auto options = object(ctx.options_json.c_str());
  const double threads = options.number_or("threads", 4);
  const double decoder_threads = options.number_or("decoder_threads", threads);
  const auto text_data = options.string_or("text_data", "");
  const auto decoder = options.string_or("decoder", "");
  if (threads < 1 || threads > 128 || threads != std::floor(threads) ||
      decoder_threads < 1 || decoder_threads > 128 || decoder_threads != std::floor(decoder_threads))
    throw std::invalid_argument("thread counts must be integers between 1 and 128");
  if (text_data.empty()) throw std::invalid_argument("text_data is required for the KittenTTS 2 CPU pack");
  if (kt2cpu_abi_version() != KT2CPU_ABI_VERSION)
    throw std::runtime_error("KittenTTS 2 CPU SDK ABI mismatch");
  kt2cpu_model* model = nullptr;
  if (kt2cpu_open(ctx.desc->pack, text_data.c_str(), decoder.c_str(),
                 static_cast<int>(threads), static_cast<int>(decoder_threads), &model))
    throw std::runtime_error(kt2cpu_last_error());
  return Model(model, kt2cpu_close);
}

struct Job {
  uint64_t id;
  int64_t deadline;
  uint64_t voice;
  int format;
  int32_t seed;
  std::string text;
  std::atomic<int> cancelled{MM_OK};

  int status() const {
    const int cancellation = cancelled.load(std::memory_order_relaxed);
    if (cancellation != MM_OK) return cancellation;
    return deadline > 0 && vc::monotonic_ns() >= deadline ? MM_ERR_DEADLINE_EXCEEDED : MM_OK;
  }
};

vc::EventRecord audio_event(const kt2cpu_audio& audio, int format) {
  if (!audio.frames || audio.frames > 250 * kRate || !audio.samples)
    throw std::runtime_error("invalid KittenTTS 2 CPU waveform size");
  const bool pcm16 = format == MM_FORMAT_PCM;
  vc::EventRecord event;
  event.kind = MM_EVENT_AUDIO;
  event.samples = static_cast<int32_t>(audio.frames);
  event.sample_rate = kRate;
  event.is_final = 1;
  event.data.reserve(audio.frames * (pcm16 ? 2 : 4));
  for (size_t i = 0; i < audio.frames; ++i) {
    const float sample = audio.samples[i];
    if (!std::isfinite(sample)) throw std::runtime_error("nonfinite KittenTTS 2 CPU waveform");
    uint32_t bits = std::bit_cast<uint32_t>(sample);
    if (pcm16) {
      const float clipped = std::clamp(sample, -1.0f, 1.0f);
      bits = static_cast<uint16_t>(std::clamp(std::lround(clipped * 32768), -32768L, 32767L));
    }
    const int size = pcm16 ? 2 : 4;
    for (int byte = 0; byte < size; ++byte) event.data.push_back(static_cast<uint8_t>(bits >> (8 * byte)));
  }
  return event;
}

class Instance final : public vc::ModelInstance {
 public:
  explicit Instance(const vc::LoadContext& ctx) : sink_(ctx.sink), model_(open(ctx)) {
    for (size_t i = 0; i < kt2cpu_voice_count(model_.get()); ++i)
      voices_.emplace_back(kt2cpu_voice_name(model_.get(), i));
    const auto name = kt2cpu_default_voice(model_.get());
    auto voice = std::find(voices_.begin(), voices_.end(), name);
    if (voice == voices_.end()) throw std::runtime_error("KittenTTS 2 CPU default voice is unavailable");
    default_voice_ = static_cast<uint64_t>(voice - voices_.begin()) + 1;
    worker_ = std::thread([this] { run(); });
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS;
    out->sample_rate = kRate;
  }

  Status voice_lookup(const char* name, uint64_t* id) override {
    if (!name || !*name) {
      *id = default_voice_;
      return Status::Ok();
    }
    const auto voice = std::find(voices_.begin(), voices_.end(), name);
    if (voice == voices_.end()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown KittenTTS 2 voice");
    *id = static_cast<uint64_t>(voice - voices_.begin()) + 1;
    return Status::Ok();
  }

  Status voice_info(uint64_t id, mm_voice_info* out) override {
    if (!id || id > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown KittenTTS 2 voice");
    std::snprintf(out->name, sizeof(out->name), "%s", voices_[id - 1].c_str());
    return Status::Ok();
  }

  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& params) override {
    if (!params.text || !params.text_len || std::memchr(params.text, 0, params.text_len))
      return Status::Error(MM_ERR_INVALID_INPUT, "expected nonempty text without NUL", "input");
    if (params.output != MM_OUTPUT_COMPLETE) return unsupported("streaming");
    if (params.format != MM_FORMAT_PCM && params.format != MM_FORMAT_F32) return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "KittenTTS 2 CPU returns PCM or float32", "response_format");
    if (params.speed != 0 && params.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "KittenTTS 2 CPU supports speed 1.0 only", "speed");
    if (params.sampler.present || params.marking == MM_MARKING_WATERMARK || (params.flags & MM_REQ_NORMALIZE_OFF))
      return unsupported("sampler, watermark or normalization override");
    const uint64_t voice = params.voice ? params.voice : default_voice_;
    if (voice > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown KittenTTS 2 voice");
    if ((params.flags & MM_REQ_SEED) && params.seed > uint64_t{std::numeric_limits<int32_t>::max()})
      return Status::Error(MM_ERR_INVALID_REQUEST, "seed exceeds the KittenTTS 2 CPU range", "seed");
    try {
      // "emotion" is what the server says about the whole text. This SDK decides from each part by itself.
      for (const auto& field : object(params.control_json).obj)
        if (field.first != "emotion") return unsupported("synthesis controls");
      const int32_t seed = (params.flags & MM_REQ_SEED) ? static_cast<int32_t>(params.seed) :
                          static_cast<int32_t>(std::random_device{}() & 0x7fffffff);
      auto job = std::make_shared<Job>();
      job->id = handle.id;
      job->deadline = params.deadline_ns;
      job->voice = voice;
      job->format = params.format;
      job->seed = seed;
      job->text.assign(params.text, params.text_len);
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
      jobs_.push_back(std::move(job));
      ready_.notify_one();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error.what());
    }
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const int status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancelled.store(status, std::memory_order_relaxed);
    for (const auto& job : jobs_)
      if (job->id == id) job->cancelled.store(status, std::memory_order_relaxed);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      if (active_) active_->cancelled.store(MM_ERR_CANCELLED, std::memory_order_relaxed);
      for (const auto& job : jobs_) job->cancelled.store(MM_ERR_CANCELLED, std::memory_order_relaxed);
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

 private:
  void run() {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
        if (jobs_.empty()) return;
        job = std::move(jobs_.front());
        jobs_.pop_front();
        active_ = job;
      }
      Status status;
      vc::EventRecord audio;
      if (job->status() == MM_OK) {
        try {
          kt2cpu_audio result{};
          const std::unique_ptr<kt2cpu_audio, decltype(&kt2cpu_audio_free)> release(&result, kt2cpu_audio_free);
          const auto cancelled = [](void* context) noexcept -> int { return static_cast<Job*>(context)->status() != MM_OK; };
          const int code = kt2cpu_speak(model_.get(), job->text.c_str(), voices_[job->voice - 1].c_str(),
                                       job->seed, cancelled, job.get(), &result);
          if (code == 0) audio = audio_event(result, job->format);
          else if (code != -2) throw std::runtime_error(kt2cpu_last_error());
        } catch (const std::exception& error) {
          status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
        }
      }
      {
        std::lock_guard lock(mutex_);
        active_.reset();
      }
      const int terminal = job->status();
      if (terminal != MM_OK) status = Status::Error(terminal, "KittenTTS 2 CPU request stopped");
      if (status.ok()) sink_->publish(job->id, std::move(audio));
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
  Model model_;
  std::vector<std::string> voices_;
  uint64_t default_voice_ = 0;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> jobs_;
  std::shared_ptr<Job> active_;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "kitten2"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (ctx.device_kind != MM_DEVICE_CPU) return Status::Error(MM_ERR_UNSUPPORTED, "the KittenTTS 2 TQ2_1 SDK requires CPU");
    if (!ctx.desc->pack || !*ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "the TQ2_1 pack is required", "pack");
    try { *out = std::make_unique<Instance>(ctx); }
    catch (const std::exception& error) { return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack"); }
    return Status::Ok();
  }
};
}  // namespace

MM_DECLARE_PLUGINS(kitten2) {
  static Plugin plugin;
  registry.add(&plugin);
}
