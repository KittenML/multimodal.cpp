#include "chunking.h"
#include "cpu_backend.h"
#include "language.h"
#include "stream_text.h"
#include "transcribe.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using vc::Status;
constexpr int kSampleRate = 16000;
constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_LANGUAGE_DETECT | MM_CAP_WORD_TIMESTAMPS | MM_CAP_SEGMENT_TIMESTAMPS;

struct Request {
  uint64_t id;
  int64_t deadline;
  int rate;
  std::string language;
  std::string mode;
  int beams = 1;
  std::string align_text;  // a known transcript to time instead of transcribing
  int32_t timestamps = MM_TIMESTAMPS_NONE;
  std::vector<float> pcm;
  bool partial = false;  // MM_REQ_PARTIAL_TEXT: publish text deltas while decoding
  int32_t cancellation = MM_OK;
};

// Seconds with the 10 ms resolution of the timing heads.
std::string seconds(int frames) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.2f", frames / 100.0);
  return text;
}

// The transcript event's fields for timed words (OpenAI verbose_json words), shifted by `offset` spectrogram frames,
// with any words that could not be timed and the reason.
std::string timing_json(const mm_cohere_asr::Alignment& alignment, int offset) {
  std::string json = "{\"words\":[";
  for (size_t i = 0; i < alignment.timed.size(); ++i) {
    const auto& word = alignment.timed[i];
    if (i) json += ',';
    json += "{\"word\":" + vc::json::quote(word.text) + ",\"start\":" + seconds(offset + word.start) +
            ",\"end\":" + seconds(offset + word.end) + '}';
  }
  json += ']';
  if (!alignment.untimed.empty()) {
    json += ",\"unaligned_words\":[";
    for (size_t i = 0; i < alignment.untimed.size(); ++i) {
      json += (i ? "," : "") + vc::json::quote(alignment.untimed[i]);
    }
    json += ']';
  }
  if (!alignment.warning.empty()) json += ",\"alignment_error\":" + vc::json::quote(alignment.warning);
  return json + '}';
}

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
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        params.timestamps < MM_TIMESTAMPS_NONE || params.timestamps > MM_TIMESTAMPS_WORD) {
      return unsupported("Cohere options beyond buffered transcription without initial text");
    }
    if (params.beam_size < 0 || params.beam_size > 8) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere beam_size must be 0 (default, greedy) or 1 to 8", "beam_size");
    }
    Request job{handle.id, params.deadline_ns, params.sample_rate, params.language ? params.language : "", "",
                std::max(1, params.beam_size), "", params.timestamps, {}};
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
    if (const auto error = mm_cohere_asr::control_error(params.control_json, &job.mode, &job.align_text);
        !error.empty()) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error, "control");
    }
    if (!job.align_text.empty() && job.timestamps != MM_TIMESTAMPS_WORD) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere align_text returns word timestamps; request them",
                           "timestamp_granularities");
    }
    // A streamed response carries only the transcript text, so the timing heads would run for nothing.
    if (job.partial && job.timestamps == MM_TIMESTAMPS_WORD) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere returns word timestamps only without stream=true",
                           "stream");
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

      // Long audio is cut into chunks. Greedy decoding transcribes them in groups of up to kBatchChunks whose decoder
      // steps run together; a beam search transcribes them one by one. Each chunk's text is published as a segment,
      // in audio order, once it and the chunks before it are done. A streaming request also gets the text as it is
      // decoded, as deltas that add up to the joined segments: the earliest unfinished chunk's text as it grows, and a
      // later chunk's text once the chunks before it are done. A streaming request transcribes its first chunk alone,
      // so that chunk's text arrives token by token as soon as it would without the other chunks.
      Status status = Status::Ok();
      try {
        const auto audio_end_ms = static_cast<int64_t>(job.pcm.size()) * 1000 / job.rate;
        auto pcm = std::move(job.pcm);
        if (job.rate != kSampleRate) pcm = vc::resample(pcm, job.rate, kSampleRate);
        const auto chunks = mm_cohere_asr::split_audio(pcm);
        const bool words = job.timestamps == MM_TIMESTAMPS_WORD;
        if (!job.align_text.empty()) {
          align(job, pcm, chunks, audio_end_ms, cancelled);
        }
        mm_cohere_asr::StreamText stream;
        std::vector<std::string> texts(chunks.size());
        std::vector<std::string> timings(chunks.size());  // each chunk's timed words, with word timestamps
        std::vector<bool> done(chunks.size(), false);
        size_t published = 0;  // the chunks whose segments are published
        const auto publish = [&] {
          for (; published < chunks.size() && !cancelled(); ++published) {
            const auto i = published;
            const auto start_ms = static_cast<int64_t>(chunks[i].begin) * 1000 / kSampleRate;
            if (job.partial) {
              vc::EventRecord delta;
              delta.text = stream.update(texts[i], done[i]);
              if (!delta.text.empty()) {
                delta.kind = MM_EVENT_TRANSCRIPT;
                delta.segment_index = static_cast<int32_t>(i);
                delta.t0_ms = start_ms;
                sink_->publish(job.id, std::move(delta));
              }
            }
            if (!done[i]) return;
            vc::EventRecord transcript;
            transcript.text = texts[i];
            transcript.fields_json = timings[i];
            transcript.kind = MM_EVENT_TRANSCRIPT;
            transcript.segment_index = static_cast<int32_t>(i);
            transcript.is_final = 1;
            transcript.t0_ms = start_ms;
            transcript.t1_ms = i + 1 == chunks.size() ? audio_end_ms
                                                      : static_cast<int64_t>(chunks[i].end) * 1000 / kSampleRate;
            sink_->publish(job.id, std::move(transcript));
            stream.next_chunk();
          }
        };
        const auto part = [&](size_t i) {
          return std::span<const float>(pcm).subspan(chunks[i].begin, chunks[i].end - chunks[i].begin);
        };
        // Word times count each chunk's whole 10 ms frames from the start, as the publisher's processor does.
        std::vector<int> offsets(chunks.size());
        for (size_t i = 1; i < chunks.size(); ++i) {
          offsets[i] = offsets[i - 1] + static_cast<int>(part(i - 1).size() / 160);
        }
        const auto time_words = [&](size_t i, const mm_cohere_asr::TimingScores& scores) {
          timings[i] = timing_json(model_.time_words(texts[i], job.language, scores), offsets[i]);
        };
        const bool one_by_one = job.beams > 1;
        for (size_t i = 0; job.align_text.empty() && one_by_one && i < chunks.size() && !cancelled(); ++i) {
          std::function<void(std::string_view)> progress;
          if (job.partial) {
            progress = [&](std::string_view decoded) {
              texts[i] = decoded;
              publish();
            };
          }
          mm_cohere_asr::TimingScores scores;
          texts[i] = model_.run(part(i), job.language, job.mode, job.beams, cancelled, progress,
                                words ? &scores : nullptr);
          if (words) time_words(i, scores);
          done[i] = true;
          publish();
        }
        size_t group = mm_cohere_asr::Transcriber::kBatchChunks;
        std::vector<mm_cohere_asr::TimingScores> scores(words ? std::min(group, chunks.size()) : 0);
        for (size_t first = 0, size = 0; job.align_text.empty() && !one_by_one && first < chunks.size() && !cancelled();
             first += size) {
          size = job.partial && first == 0 ? 1 : std::min(group, chunks.size() - first);
          std::vector<std::span<const float>> parts;
          for (size_t i = first; i < first + size; ++i) parts.push_back(part(i));
          const auto text = [&](size_t chunk, std::string_view decoded, bool final) {
            texts[first + chunk] = decoded;
            if (words && final) time_words(first + chunk, scores[chunk]);
            done[first + chunk] = done[first + chunk] || final;
            if (first + chunk == published) publish();
          };
          std::vector<std::string> finals;
          try {
            finals = model_.run_chunks(parts, job.language, job.mode, cancelled, text, job.partial,
                                       std::span(scores).first(words ? size : 0));
          } catch (const mm_cohere_asr::OutOfMemory&) {
            // A device too full for a group may still have room for one chunk at a time.
            if (size == 1) throw;
            group = 1;
            size = 0;
            continue;
          }
          for (size_t i = 0; i < finals.size(); ++i) {
            texts[first + i] = finals[i];
            done[first + i] = true;
          }
          publish();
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

  // Forced alignment: the known transcript is split into CTC labels first, then each chunk is scored by the timing
  // heads and handed to the aligner, which keeps only the transcript's classes and releases settled chunks.
  void align(const Request& job, std::span<const float> pcm, const std::vector<mm_cohere_asr::Chunk>& chunks,
             int64_t audio_end_ms, const std::function<bool()>& cancelled) {
    auto aligner = model_.aligner(job.align_text, job.language, static_cast<int>(chunks.size()));
    for (const auto& [begin, end] : chunks) {
      if (cancelled()) return;
      aligner->add(model_.score(pcm.subspan(begin, end - begin), cancelled));
    }
    vc::EventRecord transcript;
    transcript.fields_json = timing_json(aligner->finish(), 0);
    transcript.text = job.align_text;
    transcript.kind = MM_EVENT_TRANSCRIPT;
    transcript.segment_index = 0;
    transcript.is_final = 1;
    transcript.t0_ms = 0;
    transcript.t1_ms = audio_end_ms;
    if (!cancelled()) sink_->publish(job.id, std::move(transcript));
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
    mm_cohere_asr::load_backends();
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
