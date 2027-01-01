#include "frontend.h"
#include "model.h"
#include "../cohere_asr/cpu_backend.h"

#include "vc/audio.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"
#include "vc/platform/usable_cpus.h"
#include "../../core/src/registry/json_lite.h"

#include <charconv>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>

namespace {

using vc::Status;
using mm::smart_turn::kSampleRate;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

struct Request {
  uint64_t id;
  int64_t deadline;
  int64_t duration_ms;
  std::vector<float> pcm;
  int32_t cancelled = MM_OK;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, Backend cpu, Backend accelerator, bool cpu_matmul)
      : sink_(sink), cpu_(std::move(cpu)), accelerator_(std::move(accelerator)),
        model_(path, cpu_.get(), accelerator_.get(), cpu_matmul), worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = MM_CAP_ASR;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt)
        || (params.language && *params.language) || params.beam_size != 0 || (params.flags & MM_REQ_PARTIAL_TEXT)
        || params.timestamps == MM_TIMESTAMPS_WORD) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Smart Turn classifies one audio buffer at a time");
    }
    if (params.control_json && *params.control_json) {
      vc::json::Value control;
      if (!vc::json::parse(params.control_json, &control, nullptr) || !control.is_object() || !control.obj.empty())
        return Status::Error(MM_ERR_INVALID_REQUEST, "Smart Turn has no request options", "control");
    }

    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (!params.audio || !params.audio_len)
      return Status::Error(MM_ERR_INVALID_AUDIO, "Smart Turn needs audio samples", "audio");
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      const std::string_view bytes(static_cast<const char*>(params.audio), params.audio_len);
      if (!vc::decode_wav(bytes, &pcm, &rate, &error))
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Smart Turn accepts PCM WAV", "audio");
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else if (params.input == MM_AUDIO_IN_PCM_F32 && params.audio_len % sizeof(float) == 0) {
      pcm.resize(params.audio_len / sizeof(float));
      std::memcpy(pcm.data(), params.audio, params.audio_len);
    } else if (params.input == MM_AUDIO_IN_PCM_S16 && params.audio_len % sizeof(int16_t) == 0) {
      const auto* bytes = static_cast<const uint8_t*>(params.audio);
      pcm.resize(params.audio_len / sizeof(int16_t));
      for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = static_cast<int16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8)) / 32768.0f;
      }
    } else {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Smart Turn expects whole mono PCM samples", "audio");
    }
    if (rate < 8000 || rate > 192000 || pcm.empty())
      return Status::Error(MM_ERR_INVALID_AUDIO, "Smart Turn expects nonempty PCM from 8 to 192 kHz", "audio");
    const auto duration = static_cast<int64_t>(pcm.size()) * 1000 / rate;
    const size_t keep = static_cast<size_t>(rate) * 8;
    if (pcm.size() > keep) pcm.erase(pcm.begin(), pcm.end() - keep);
    if (!std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); }))
      return Status::Error(MM_ERR_INVALID_AUDIO, "Smart Turn audio contains nonfinite samples", "audio");
    if (rate != kSampleRate) pcm = vc::resample(pcm, rate, kSampleRate);

    {
      const std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Smart Turn is shutting down");
      queued_.push_back({handle.id, params.deadline_ns, duration, std::move(pcm)});
    }
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    const std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancelled = status;
    for (auto& item : queued_) if (item.id == id) item.cancelled = status;
    return Status::Ok();
  }

  void shutdown() override {
    {
      const std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      if (active_) active_->cancelled = MM_ERR_CANCELLED;
      for (auto& item : queued_) item.cancelled = MM_ERR_CANCELLED;
    }
    ready_.notify_one();
    worker_.join();
  }

 private:
  void work() {
    for (;;) {
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [this] { return stopping_ || !queued_.empty(); });
      if (queued_.empty()) return;
      active_ = std::move(queued_.front());
      queued_.pop_front();
      if (active_->cancelled == MM_OK && active_->deadline > 0 && vc::monotonic_ns() >= active_->deadline)
        active_->cancelled = MM_ERR_DEADLINE_EXCEEDED;
      const bool should_run = active_->cancelled == MM_OK;
      lock.unlock();

      Status status = Status::Ok();
      mm::smart_turn::Result result{};
      try {
        if (should_run) result = model_.predict(active_->pcm);
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }

      lock.lock();
      const Request request = std::move(*active_);
      active_.reset();
      lock.unlock();
      if (request.cancelled != MM_OK) status = Status::Error(request.cancelled, "Smart Turn request cancelled");
      if (status.ok()) {
        char probability[32];
        const auto conversion = std::to_chars(probability, probability + sizeof(probability), result.probability);
        vc::EventRecord event;
        event.kind = MM_EVENT_TRANSCRIPT;
        event.text = result.complete ? "complete" : "incomplete";
        event.fields_json = "{\"probability\":" + std::string(probability, conversion.ptr) +
                            ",\"complete\":" + std::string(result.complete ? "true" : "false") + "}";
        event.is_final = 1;
        event.t0_ms = std::max<int64_t>(0, request.duration_ms - 8000);
        event.t1_ms = request.duration_ms;
        sink_->publish(request.id, std::move(event));
      }
      vc::EventRecord done;
      done.kind = MM_EVENT_DONE;
      done.status = status.code;
      if (!status.ok()) {
        done.has_error = true;
        vc::fill_error(status, &done.error);
      }
      sink_->publish(request.id, std::move(done));
    }
  }

  vc::EventSink* sink_;
  Backend cpu_, accelerator_;
  mm::smart_turn::Model model_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queued_;
  std::optional<Request> active_;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "smart-turn"; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return MM_CAP_ASR; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      case MM_DEVICE_VULKAN: wanted = "Vulkan"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported Smart Turn device", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Smart Turn GGUF pack is required", "pack");
    vc::json::Value options;
    if (!vc::json::parse(ctx.options_json, &options, nullptr) || !options.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Smart Turn options must be a JSON object", "options");
    const auto* count = options.get("threads");
    if (options.obj.size() != static_cast<size_t>(count != nullptr))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Smart Turn supports only the threads load option", "options");
    if (count && (!count->is_number() || count->num < 1 || count->num > 256 || std::floor(count->num) != count->num))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Smart Turn threads must be a whole number from 1 to 256", "threads");

    mm_cohere_asr::load_backends();
    Backend cpu(mm_cohere_asr::init_cpu_backend(), ggml_backend_free);
    Backend accelerator(nullptr, ggml_backend_free);
    if (wanted) {
      const auto registry = ggml_backend_reg_by_name(wanted);
      if (registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry))
        accelerator.reset(ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, ctx.device), nullptr));
    }
    if (!cpu || (wanted && !accelerator))
      return Status::Error(MM_ERR_NO_BACKEND, "Smart Turn cannot initialize the requested backend", "backend");
    const auto cpu_registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(cpu_registry, "ggml_backend_set_n_threads"));
    if (!set_threads) return Status::Error(MM_ERR_NO_BACKEND, "Smart Turn needs a compatible CPU backend", "backend");
    const int threads = count ? static_cast<int>(count->num) : vc::platform::within_cpu_limit(4);
    set_threads(cpu.get(), threads);
    try {
      // Keep F32 matrix arithmetic on CPU for the Metal route. Other backends retain their normal placement.
      const bool cpu_matmul = ctx.device_kind == MM_DEVICE_METAL;
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::u8path(ctx.desc->pack), std::move(cpu),
                                        std::move(accelerator), cpu_matmul);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for Smart Turn", "backend");
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack");
    }
  }
};

} // namespace

MM_DECLARE_PLUGINS(smart_turn) {
  static Plugin plugin;
  registry.add(&plugin);
}
