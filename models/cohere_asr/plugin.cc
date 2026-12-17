#include "chunking.h"
#include "language.h"
#include "stream_text.h"
#include "transcribe.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {

using vc::Status;
constexpr int kSampleRate = 16000;
constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_LANGUAGE_DETECT;

struct Request {
  uint64_t id;
  int64_t deadline;
  int rate;
  std::string language;
  std::string mode;
  int beams = 1;
  std::vector<float> pcm;
  bool partial = false;  // MM_REQ_PARTIAL_TEXT: publish text deltas while decoding
  int32_t cancellation = MM_OK;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, mm_cohere_asr::Backend accelerator,
           const char* checkpoint)
      : sink_(sink), model_(path, threads, std::move(accelerator), checkpoint), worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = kCaps;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.task != MM_ASR_TRANSCRIBE || params.timestamps != MM_TIMESTAMPS_NONE ||
        params.temperature != 0 || (params.prompt && *params.prompt)) {
      return unsupported("Cohere options beyond buffered transcription without timestamps or initial text");
    }
    if (params.beam_size < 0 || params.beam_size > 8) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere beam_size must be 0 (default, greedy) or 1 to 8", "beam_size");
    }
    Request job{handle.id, params.deadline_ns, params.sample_rate, params.language ? params.language : "", "",
                std::max(1, params.beam_size), {}};
    job.partial = (params.flags & MM_REQ_PARTIAL_TEXT) != 0;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &job.pcm, &job.rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Cohere accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else {
      const auto bytes = params.input == MM_AUDIO_IN_PCM_F32 ? sizeof(float) : sizeof(int16_t);
      if (params.audio_len % bytes || job.rate < 8000 || job.rate > 48000) {
        return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere expects mono PCM at 8 to 48 kHz", "audio");
      }
      const size_t count = params.audio_len / bytes;
      job.pcm.resize(count);
      if (params.input == MM_AUDIO_IN_PCM_F32) {
        std::memcpy(job.pcm.data(), params.audio, params.audio_len);
      } else {
        const auto* data = static_cast<const uint8_t*>(params.audio);
        for (size_t i = 0; i < count; ++i) {
          const auto sample = static_cast<int16_t>(data[2 * i] | (data[2 * i + 1] << 8));
          job.pcm[i] = static_cast<float>(sample) / 32768.f;
        }
      }
    }
    if (job.rate < 8000 || job.rate > 48000 || job.pcm.size() * 50 < static_cast<size_t>(job.rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere expects at least 20 milliseconds at 8 to 48 kHz", "audio");
    }
    if (const auto error = mm_cohere_asr::control_error(params.control_json, &job.mode); !error.empty()) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error, "control");
    }
    try {
      mm_cohere_asr::Transcriber::validate_options(job.language, "");
    } catch (const std::invalid_argument& error) {
      return Status::Error(MM_ERR_INVALID_LANGUAGE, error.what(), "language");
    }
    if (!std::all_of(job.pcm.begin(), job.pcm.end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere audio contains nonfinite samples", "audio");
    }
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Cohere is shutting down");
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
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
  void work() {
    for (;;) {
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;
      Request job = std::move(queue_.front());
      queue_.pop_front();
      active_ = &job;
      lock.unlock();
      const auto expired = [&] { return job.deadline > 0 && vc::monotonic_ns() >= job.deadline; };
      const auto cancelled = [&] {
        std::lock_guard guard(mutex_);
        return job.cancellation != MM_OK || expired();
      };

      // Long audio is transcribed chunk by chunk, and each chunk's text is published as a segment when it is ready.
      // A streaming request also gets the text as it is decoded, as deltas that add up to the joined segments.
      Status status = Status::Ok();
      try {
        const auto pcm = vc::resample(job.pcm, job.rate, kSampleRate);
        const auto chunks = mm_cohere_asr::split_audio(pcm);
        const auto publish_segment = [&](size_t i, std::string text) {
          if (cancelled()) return;
          const auto [begin, end] = chunks[i];
          vc::EventRecord transcript;
          transcript.text = std::move(text);
          transcript.kind = MM_EVENT_TRANSCRIPT;
          transcript.segment_index = static_cast<int32_t>(i);
          transcript.is_final = 1;
          transcript.t0_ms = static_cast<int64_t>(begin) * 1000 / kSampleRate;
          transcript.t1_ms = i + 1 == chunks.size() ? static_cast<int64_t>(job.pcm.size()) * 1000 / job.rate
                                                    : static_cast<int64_t>(end) * 1000 / kSampleRate;
          sink_->publish(job.id, std::move(transcript));
        };
        // Buffered requests can share decoder projections across chunks. Streaming keeps
        // emitting the current chunk's partial text as it is decoded.
        if (job.beams == 1 && !job.partial && chunks.size() > 1 &&
            std::getenv("MM_EXPERIMENT_COHERE_CHUNK_BATCH")) {
          for (size_t first = 0; first < chunks.size() && !cancelled(); first += mm_cohere_asr::kChunkBatch) {
            std::vector<std::span<const float>> audio;
            for (size_t i = first; i < std::min(first + mm_cohere_asr::kChunkBatch, chunks.size()); ++i) {
              const auto [begin, end] = chunks[i];
              audio.push_back(std::span(pcm).subspan(begin, end - begin));
            }
            auto segments = model_.run_batch(audio, job.language, job.mode, cancelled);
            for (size_t row = 0; row < segments.size() && !cancelled(); ++row) {
              publish_segment(first + row, std::move(segments[row]));
            }
          }
        } else {
          mm_cohere_asr::StreamText stream;
          for (size_t i = 0; i < chunks.size() && !cancelled(); ++i) {
            const auto [begin, end] = chunks[i];
            const auto start_ms = static_cast<int64_t>(begin) * 1000 / kSampleRate;
            stream.next_chunk();
            const auto publish_delta = [&](std::string_view decoded, bool final) {
              vc::EventRecord delta;
              delta.text = stream.update(decoded, final);
              if (delta.text.empty() || cancelled()) return;
              delta.kind = MM_EVENT_TRANSCRIPT;
              delta.segment_index = static_cast<int32_t>(i);
              delta.t0_ms = start_ms;
              sink_->publish(job.id, std::move(delta));
            };
            std::function<void(std::string_view)> progress;
            if (job.partial) progress = [&](std::string_view decoded) { publish_delta(decoded, false); };
            vc::EventRecord transcript;
            transcript.text = model_.run(std::span(pcm).subspan(begin, end - begin), job.language, job.mode, job.beams,
                                         cancelled, progress);
            if (job.partial) publish_delta(transcript.text, true);
            publish_segment(i, std::move(transcript.text));
          }
        }
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }
      lock.lock();
      active_ = nullptr;
      if (job.cancellation != MM_OK) status = Status::Error(job.cancellation, "Cohere transcription cancelled");
      else if (expired()) status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "Cohere transcription deadline exceeded");
      lock.unlock();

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
  mm_cohere_asr::Transcriber model_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  Request* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  Plugin(const char* name, const char* checkpoint) : name_(name), checkpoint_(checkpoint) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    ggml_backend_dev_t device = nullptr;
    if (ctx.device_kind != MM_DEVICE_CPU) {
      const char* backend = nullptr;
      switch (ctx.device_kind) {
        case MM_DEVICE_CUDA: backend = "CUDA"; break;
        case MM_DEVICE_HIP: backend = "ROCm"; break;
        case MM_DEVICE_METAL: backend = "MTL"; break;
        case MM_DEVICE_VULKAN: backend = "Vulkan"; break;
        default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported Cohere device kind", "backend");
      }
      const auto registry = ggml_backend_reg_by_name(backend);
      if (registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
        device = ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device));
      }
      if (!device) {
        const char* name = ctx.device_kind == MM_DEVICE_METAL ? "Metal" : backend;
        return Status::Error(MM_ERR_NO_BACKEND,
                             std::string("Cohere ggml ") + name + " device " + std::to_string(ctx.device) +
                                 " is unavailable. Use --device-kind cpu or install a matching ggml backend.",
                             "backend");
      }
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Cohere GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Cohere options must be a JSON object", "options");
    }
    int threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
    const auto* count = options.get("threads");
    if (options.obj.size() > (count ? 1u : 0u) ||
        (count && (!count->is_number() || count->num < 1 || count->num > 64 || std::floor(count->num) != count->num))) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Cohere supports threads from 1 to 64", "threads");
    }
    if (count) threads = static_cast<int>(count->num);
    mm_cohere_asr::Backend accelerator(nullptr, ggml_backend_free);
    if (device) {
      accelerator.reset(ggml_backend_dev_init(device, nullptr));
      if (!accelerator) {
        return Status::Error(MM_ERR_NO_BACKEND,
                             std::string("Cannot initialize Cohere device ") + ggml_backend_dev_name(device) +
                                 ". Check the driver or use --device-kind cpu.", "backend");
      }
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, std::move(accelerator), checkpoint_);
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack");
    }
  }

 private:
  const char* name_;
  const char* checkpoint_;
};

}  // namespace

MM_DECLARE_PLUGINS(cohere_asr) {
  // Each name loads only packs converted from its publisher checkpoint (SHA-256 of model.safetensors).
  static Plugin full("cohere-transcribe-2.0", "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30");
  static Plugin nano("cohere-transcribe-2.0-nano", "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14");
  registry.add(&full);
  registry.add(&nano);
}
