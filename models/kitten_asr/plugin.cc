#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "runtime.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

namespace {
using vc::Status;
constexpr int kSampleRate = 16000;
constexpr int kMaxDuration = 60;
constexpr int kMaxChunkedDuration = 600;
constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_LANGUAGE_DETECT;

struct Job {
  uint64_t id;
  int64_t deadline;
  int32_t rate;
  std::string language;
  std::string prompt;
  double max_chunk_sec;
  std::vector<float> pcm;
  int32_t cancellation = MM_OK;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, std::unique_ptr<vc::kitten_asr::Runtime> runtime)
      : sink_(sink), runtime_(std::move(runtime)), worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = kCaps;
    out->sample_rate = kSampleRate;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& req) override {
    if (req.task != MM_ASR_TRANSCRIBE || req.timestamps > MM_TIMESTAMPS_SEGMENT ||
        req.temperature != 0 || req.beam_size > 1)
      return unsupported("KittenASR options other than greedy transcription and segment timestamps");
    if (req.input != MM_AUDIO_IN_PCM_F32) return unsupported("KittenASR input other than mono float32 PCM");
    if (!req.audio || !req.audio_len || req.audio_len % sizeof(float) ||
        req.sample_rate < 8000 || req.sample_rate > 48000)
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected mono float32 PCM at 8–48 kHz", "audio");
    const size_t samples = req.audio_len / sizeof(float);
    double max_chunk_sec = 0;
    if (req.control_json) {
      vc::json::Value control;
      std::string error;
      if (!vc::json::parse(req.control_json, &control, &error) || !control.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "KittenASR control must be an object", "control");
      const auto* value = control.get("max_chunk_sec");
      if (control.obj.size() != 1 || !value)
        return unsupported("KittenASR controls other than max_chunk_sec");
      if (!value->is_number() || !std::isfinite(value->num) || value->num < 10 || value->num > 300)
        return Status::Error(MM_ERR_INVALID_REQUEST, "max_chunk_sec must be between 10 and 300 seconds", "max_chunk_sec");
      max_chunk_sec = value->num;
    }
    const int limit = max_chunk_sec > 0 ? kMaxChunkedDuration : kMaxDuration;
    if (samples > size_t(limit) * req.sample_rate)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum duration is " + std::to_string(limit) + " seconds", "audio");
    Job job{handle.id, req.deadline_ns, req.sample_rate, req.language ? req.language : "",
            req.prompt ? req.prompt : "", max_chunk_sec, std::vector<float>(samples)};
    std::memcpy(job.pcm.data(), req.audio, req.audio_len);
    for (float sample : job.pcm) {
      if (!std::isfinite(sample)) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite audio sample", "audio");
    }
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "KittenASR is shutting down");
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const int32_t status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancellation = status;
    for (auto& job : queue_) if (job.id == id) job.cancellation = status;
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      if (active_) active_->cancellation = MM_ERR_CANCELLED;
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_one();
    worker_.join();
  }

 private:
  Status transcribe(const Job& job, vc::EventRecord* transcript) {
    const auto result = runtime_->transcribe(job.pcm, job.rate, job.language, job.prompt, job.max_chunk_sec, [&] {
      std::lock_guard lock(mutex_);
      return job.cancellation != MM_OK || (job.deadline > 0 && vc::monotonic_ns() >= job.deadline);
    });
    if (const auto* error = result.get("error"); error && error->is_string()) {
      if (result.bool_or("invalid_language", false))
        return Status::Error(MM_ERR_INVALID_LANGUAGE, error->str, "language");
      return Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error->str);
    }
    const auto* text = result.get("text");
    if (!text || !text->is_string()) throw std::runtime_error("KittenASR runtime returned no transcript field");
    transcript->kind = MM_EVENT_TRANSCRIPT;
    transcript->text = text->str;
    transcript->is_final = 1;
    transcript->segment_index = 0;
    transcript->t0_ms = 0;
    transcript->t1_ms = static_cast<int64_t>(job.pcm.size()) * 1000 / job.rate;
    transcript->fields_json = vc::json::dump(result);
    return Status::Ok();
  }

  void work() {
    for (;;) {
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;
      Job job = std::move(queue_.front());
      queue_.pop_front();
      active_ = &job;
      const auto expired = [&] { return job.deadline > 0 && vc::monotonic_ns() >= job.deadline; };
      const bool run = job.cancellation == MM_OK && !expired();
      Status status = Status::Ok();
      lock.unlock();

      vc::EventRecord transcript;
      if (run) {
        try {
          status = transcribe(job, &transcript);
        } catch (const std::exception& error) {
          status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
        }
      }

      lock.lock();
      const int32_t cancelled = job.cancellation;
      active_ = nullptr;
      lock.unlock();
      if (cancelled) status = Status::Error(cancelled, "transcription cancelled");
      else if (expired()) status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
      if (status.ok()) sink_->publish(job.id, std::move(transcript));
      vc::EventRecord done;
      done.kind = MM_EVENT_DONE;
      done.status = status.code;
      if (!status.ok()) {
        done.has_error = true;
        vc::fill_error(status, &done.error);
      }
      sink_->publish(job.id, std::move(done));
    }
  }

  vc::EventSink* sink_;
  std::unique_ptr<vc::kitten_asr::Runtime> runtime_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Job> queue_;
  Job* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  Plugin(const char* name, bool enriched) : name_(name), enriched_(enriched) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (!ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "KittenASR model pack is required", "pack");
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "expected a JSON object in KittenASR options", "options");
    if (options.string_or("runtime", "") != "native")
      return Status::Error(MM_ERR_UNSUPPORTED,
                           "Use a native KittenASR GGUF pack and set options.runtime to native",
                           "options");
    if (ctx.device_kind != MM_DEVICE_CPU && ctx.device_kind != MM_DEVICE_METAL &&
        ctx.device_kind != MM_DEVICE_HIP && ctx.device_kind != MM_DEVICE_CUDA && ctx.device_kind != MM_DEVICE_VULKAN)
      return Status::Error(MM_ERR_UNSUPPORTED, "Native KittenASR requires CPU, Metal, CUDA, ROCm or Vulkan");
    if (ctx.device_kind != MM_DEVICE_CPU && ctx.device != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "The KittenASR native SDK uses accelerator device 0");
    try {
      auto runtime = std::make_unique<vc::kitten_asr::Runtime>(*ctx.desc, name_, ctx.device_kind, enriched_, options);
      *out = std::make_unique<Instance>(ctx.sink, std::move(runtime));
    } catch (const std::invalid_argument& e) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, e.what(), "options");
    } catch (const std::exception& e) {
      return Status::Error(MM_ERR_NOT_READY, e.what(), "pack");
    }
    return Status::Ok();
  }

 private:
  const char* name_;
  bool enriched_;
};
}  // namespace

MM_DECLARE_PLUGINS(kitten_asr) {
  static Plugin tiny("kitten-asr-tiny", false);
  static Plugin small("kitten-asr-small-enhanced", true);
  static Plugin medium("kitten-asr-medium-enhanced", true);
  static Plugin pro("kitten-asr-pro-enhanced", true);
  registry.add(&tiny);
  registry.add(&small);
  registry.add(&medium);
  registry.add(&pro);
}
