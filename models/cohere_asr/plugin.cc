#include "chunking.h"
#include "language.h"
#include "stream_text.h"
#include "transcribe.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using vc::Status;
constexpr int kSampleRate = 16000;
constexpr uint32_t kCaps =
    MM_CAP_ASR | MM_CAP_LANGUAGE_DETECT | MM_CAP_WORD_TIMESTAMPS | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_AUDIO_STREAM_IN;

struct LiveStream;

struct Request {
  uint64_t id = 0;
  int64_t deadline = 0;
  int rate = kSampleRate;
  std::string language;
  mm_cohere_asr::RequestControls controls;
  int beams = 1;
  int32_t timestamps = MM_TIMESTAMPS_NONE;
  std::vector<float> pcm;
  bool partial = false;  // MM_REQ_PARTIAL_TEXT: publish text deltas while decoding
  int32_t cancellation = MM_OK;
  std::shared_ptr<LiveStream> live;
  size_t first_sample = 0;
  size_t first_segment = 0;
  bool terminal = true;
};

struct LiveStream {
  Request config;
  int input = MM_AUDIO_IN_PCM_F32;
  std::vector<float> pending;
  size_t queued_samples = 0;
  size_t queued_segments = 0;
  bool closed = false;
  mm_cohere_asr::StreamText text;  // accessed only by the model worker
};

Status pcm_samples(int input, const void* audio, size_t size, std::vector<float>& pcm) {
  const auto bytes = input == MM_AUDIO_IN_PCM_F32 ? sizeof(float) : sizeof(int16_t);
  if (size % bytes || (!audio && size)) {
    return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere expects whole mono PCM samples", "audio");
  }
  if (!size) return Status::Ok();
  const size_t first = pcm.size();
  pcm.resize(first + size / bytes);
  if (input == MM_AUDIO_IN_PCM_F32) {
    std::memcpy(pcm.data() + first, audio, size);
  } else {
    const auto* data = static_cast<const uint8_t*>(audio);
    for (size_t i = 0; i < size / bytes; ++i) {
      const auto sample = static_cast<int16_t>(data[2 * i] | (data[2 * i + 1] << 8));
      pcm[first + i] = static_cast<float>(sample) / 32768.f;
    }
  }
  if (!std::all_of(pcm.begin() + first, pcm.end(), [](float x) { return std::isfinite(x); })) {
    pcm.resize(first);
    return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere audio contains nonfinite samples", "audio");
  }
  return Status::Ok();
}

Status request_options(const vc::RequestHandle& handle, const mm_asr_params& params, Request& job) {
  if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
      params.timestamps < MM_TIMESTAMPS_NONE || params.timestamps > MM_TIMESTAMPS_WORD) {
    return Status::Error(MM_ERR_UNSUPPORTED, "Cohere does not support translation, sampling or free-text prompts");
  }
  if (params.beam_size < 0 || params.beam_size > 8) {
    return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere beam_size must be 0 (default, greedy) or 1 to 8", "beam_size");
  }
  job.id = handle.id;
  job.deadline = params.deadline_ns;
  job.rate = params.sample_rate;
  job.language = params.language ? params.language : "";
  job.beams = std::max(1, params.beam_size);
  job.timestamps = params.timestamps;
  job.partial = (params.flags & MM_REQ_PARTIAL_TEXT) != 0;
  if (const auto error = mm_cohere_asr::control_error(params.control_json, job.controls); !error.empty()) {
    return Status::Error(MM_ERR_INVALID_REQUEST, error, "control");
  }
  if (!job.controls.align_text.empty() && job.timestamps != MM_TIMESTAMPS_WORD) {
    return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere align_text returns word timestamps; request them",
                         "timestamp_granularities");
  }
  if (!mm_cohere_asr::valid_language(job.language)) {
    return Status::Error(MM_ERR_INVALID_LANGUAGE, "use auto or a supported Cohere language code", "language");
  }
  return Status::Ok();
}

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
    Request job;
    if (auto status = request_options(handle, params, job); !status.ok()) return status;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &job.pcm, &job.rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Cohere accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
      if (!std::all_of(job.pcm.begin(), job.pcm.end(), [](float x) { return std::isfinite(x); })) {
        return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere audio contains nonfinite samples", "audio");
      }
    } else if (auto status = pcm_samples(params.input, params.audio, params.audio_len, job.pcm); !status.ok()) {
      return status;
    }
    if (job.rate < 8000 || job.rate > 48000 || job.pcm.size() * 50 < static_cast<size_t>(job.rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere expects at least 20 milliseconds at 8 to 48 kHz", "audio");
    }
    if (job.controls.chunk_mode == mm_cohere_asr::ChunkMode::none &&
        job.pcm.size() * kSampleRate > job.controls.chunk_limit * static_cast<size_t>(job.rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere audio exceeds the requested unchunked duration", "audio");
    }
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Cohere is shutting down");
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    auto stream = std::make_shared<LiveStream>();
    if (auto status = request_options(handle, params, stream->config); !status.ok()) return status;
    if (params.input == MM_AUDIO_IN_ENCODED || params.sample_rate != kSampleRate) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Cohere live input requires mono 16 kHz PCM", "audio");
    }
    if (!stream->config.controls.align_text.empty() || stream->config.controls.chunk_mode == mm_cohere_asr::ChunkMode::none) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Cohere live input requires chunked transcription", "control");
    }
    stream->input = params.input;
    stream->config.partial = true;
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Cohere is shutting down");
    streams_.emplace(handle.id, std::move(stream));
    return Status::Ok();
  }

  Status asr_stream_feed(uint64_t id, const void* data, size_t size) override {
    std::lock_guard lock(mutex_);
    const auto it = streams_.find(id);
    if (it == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown Cohere stream");
    const auto& stream = it->second;
    if (stream->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "Cohere stream already finalized");
    if (auto status = pcm_samples(stream->input, data, size, stream->pending); !status.ok()) return status;
    const auto& controls = stream->config.controls;
    const size_t window = controls.chunk_limit + 320;  // retain enough audio for a valid final chunk
    size_t used = 0;
    while (stream->pending.size() - used >= window) {
      const auto samples = std::span(stream->pending).subspan(used, window);
      const auto chunk = mm_cohere_asr::split_audio(samples, controls.chunk_mode, controls.chunk_limit).front();
      queue_window(stream, samples.first(chunk.end), false);
      used += chunk.end;
    }
    stream->pending.erase(stream->pending.begin(), stream->pending.begin() + used);
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::lock_guard lock(mutex_);
    const auto it = streams_.find(id);
    if (it == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown Cohere stream");
    const auto& stream = it->second;
    if (stream->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "Cohere stream already finalized");
    queue_window(stream, stream->pending, true);
    stream->pending.clear();
    stream->closed = true;
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancellation = status;
    for (auto& job : queue_) if (job.id == id) job.cancellation = status;
    if (auto it = streams_.find(id); it != streams_.end()) close_live(it->second, status);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      if (active_) active_->cancellation = MM_ERR_CANCELLED;
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
      for (auto& [id, stream] : streams_) close_live(stream, MM_ERR_CANCELLED);
    }
    ready_.notify_one();
    worker_.join();
  }

 private:
  // Called with mutex_ held. Windows are queued in source order and share the stream's output state.
  void queue_window(const std::shared_ptr<LiveStream>& stream, std::span<const float> samples, bool terminal) {
    Request job = stream->config;
    job.live = stream;
    job.first_sample = stream->queued_samples;
    job.first_segment = stream->queued_segments;
    job.terminal = terminal;
    job.pcm.assign(samples.begin(), samples.end());
    queue_.push_back(std::move(job));
    stream->queued_samples += samples.size();
    ++stream->queued_segments;
    ready_.notify_one();
  }

  void close_live(const std::shared_ptr<LiveStream>& stream, int32_t status) {
    if (!stream->closed) {
      queue_window(stream, {}, true);
      queue_.back().cancellation = status;
      stream->closed = true;
    }
  }

  void work() {
    for (;;) {
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;
      Request job = std::move(queue_.front());
      queue_.pop_front();
      if (job.live && !streams_.contains(job.id)) continue;
      active_ = &job;
      lock.unlock();
      const auto expired = [&] { return job.deadline > 0 && vc::monotonic_ns() >= job.deadline; };
      const auto cancelled = [&] {
        std::lock_guard guard(mutex_);
        return job.cancellation != MM_OK || expired();
      };

      // Long audio is cut into chunks. Greedy decoding transcribes them in groups of up to kBatchChunks whose decoder
      // steps run together; a beam search transcribes them one by one. Each chunk's text is published as a segment,
      // in audio order. A streaming request also gets the earliest unfinished chunk's text as it grows.
      Status status = Status::Ok();
      try {
        if (cancelled()) throw std::runtime_error("Cohere transcription cancelled");
        if (job.pcm.size() < 320 && job.live) {
          throw std::invalid_argument("Cohere live input expects at least 20 milliseconds of PCM");
        }
        const auto pcm = vc::resample(job.pcm, job.rate, kSampleRate);
        const auto& controls = job.controls;
        const auto chunks = mm_cohere_asr::split_audio(pcm, controls.chunk_mode, controls.chunk_limit);
        const bool words = job.timestamps == MM_TIMESTAMPS_WORD;
        if (!controls.align_text.empty()) {
          align(job, pcm, chunks, cancelled);
        }
        mm_cohere_asr::StreamText local_text;
        auto& stream = job.live ? job.live->text : local_text;
        std::vector<std::string> texts(chunks.size());
        std::vector<std::string> timings(chunks.size());  // each chunk's timed words, with word timestamps
        std::vector<bool> done(chunks.size(), false);
        size_t published = 0;  // the chunks whose segments are published
        const auto publish = [&] {
          for (; published < chunks.size() && !cancelled(); ++published) {
            const auto i = published;
            const auto start_ms = static_cast<int64_t>(job.first_sample + chunks[i].begin) * 1000 / kSampleRate;
            const auto segment = static_cast<int32_t>(job.first_segment + i);
            if (job.partial) {
              vc::EventRecord delta;
              delta.text = stream.update(texts[i], done[i]);
              if (!delta.text.empty()) {
                delta.kind = MM_EVENT_TRANSCRIPT;
                delta.segment_index = segment;
                delta.t0_ms = start_ms;
                sink_->publish(job.id, std::move(delta));
              }
            }
            if (!done[i]) return;
            vc::EventRecord transcript;
            transcript.text = texts[i];
            transcript.fields_json = timings[i];
            transcript.kind = MM_EVENT_TRANSCRIPT;
            transcript.segment_index = segment;
            transcript.is_final = 1;
            transcript.t0_ms = start_ms;
            transcript.t1_ms = i + 1 == chunks.size() && !job.live
                                   ? static_cast<int64_t>(job.pcm.size()) * 1000 / job.rate
                                   : static_cast<int64_t>(job.first_sample + chunks[i].end) * 1000 / kSampleRate;
            sink_->publish(job.id, std::move(transcript));
            stream.next_chunk();
          }
        };
        const auto part = [&](size_t i) {
          return std::span<const float>(pcm).subspan(chunks[i].begin, chunks[i].end - chunks[i].begin);
        };
        // Beam search uses separate decoder memory for each hypothesis and runs one chunk at a time.
        const bool one_by_one = job.beams > 1;
        int offset = static_cast<int>(job.first_sample / 160);  // cumulative whole 10 ms frames
        for (size_t i = 0; controls.align_text.empty() && one_by_one && i < chunks.size() && !cancelled(); ++i) {
          std::function<void(std::string_view)> progress;
          if (job.partial) {
            progress = [&](std::string_view decoded) {
              texts[i] = decoded;
              publish();
            };
          }
          mm_cohere_asr::TimingScores scores;
          scores.refine = controls.refine;
          texts[i] = model_.run(part(i), job.language, controls.mode, job.beams, cancelled, progress,
                                words ? &scores : nullptr, controls.length_penalty, controls.max_tokens);
          if (words) {
            timings[i] = timing_json(model_.time_words(texts[i], job.language, scores), offset);
          }
          offset += part(i).size() / 160;
          done[i] = true;
          publish();
        }
        constexpr auto group = mm_cohere_asr::Transcriber::kBatchChunks;
        std::array<mm_cohere_asr::TimingScores, group> scores;
        for (size_t first = 0, size = 0; controls.align_text.empty() && !one_by_one && first < chunks.size() && !cancelled();
             first += size) {
          size = job.partial && first == 0 ? 1 : std::min(group, chunks.size() - first);
          std::array<int, group> offsets;
          std::vector<std::span<const float>> parts;
          for (size_t chunk = 0; chunk < size; ++chunk) {
            parts.push_back(part(first + chunk));
            scores[chunk].refine = controls.refine;
            offsets[chunk] = offset;
            offset += parts.back().size() / 160;
          }
          const auto text = [&](size_t chunk, std::string_view decoded, bool final) {
            const auto i = first + chunk;
            texts[i] = decoded;
            if (final && words) {
              timings[i] = timing_json(model_.time_words(decoded, job.language, scores[chunk]), offsets[chunk]);
            }
            done[i] = final;
            if (i == published) publish();
          };
          model_.run_chunks(parts, job.language, controls.mode, cancelled, text, job.partial,
                            std::span(scores).first(words ? size : 0), controls.max_tokens);
        }
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }
      lock.lock();
      active_ = nullptr;
      if (job.cancellation != MM_OK) status = Status::Error(job.cancellation, "Cohere transcription cancelled");
      else if (expired()) status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "Cohere transcription deadline exceeded");
      const bool terminal = job.terminal || !status.ok();
      if (terminal && job.live) streams_.erase(job.id);
      lock.unlock();

      if (!terminal) continue;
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
  void align(const Request& job, const std::vector<float>& pcm, const std::vector<mm_cohere_asr::Chunk>& chunks,
             const std::function<bool()>& cancelled) {
    auto aligner = model_.aligner(job.controls.align_text, job.language, static_cast<int>(chunks.size()));
    for (const auto& [begin, end] : chunks) {
      if (cancelled()) return;
      aligner->add(model_.score(std::span(pcm).subspan(begin, end - begin), cancelled, job.controls.refine));
    }
    vc::EventRecord transcript;
    transcript.fields_json = timing_json(aligner->finish(), 0);
    transcript.text = job.controls.align_text;
    transcript.kind = MM_EVENT_TRANSCRIPT;
    transcript.segment_index = 0;
    transcript.is_final = 1;
    transcript.t0_ms = 0;
    transcript.t1_ms = static_cast<int64_t>(job.pcm.size()) * 1000 / job.rate;
    if (!cancelled()) sink_->publish(job.id, std::move(transcript));
  }

  vc::EventSink* sink_;
  mm_cohere_asr::Transcriber model_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  std::unordered_map<uint64_t, std::shared_ptr<LiveStream>> streams_;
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
