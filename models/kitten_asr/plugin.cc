#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "runtime.h"
#include "upload_dispatch.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

namespace {
using vc::Status;
constexpr int kSampleRate = 16000;
constexpr int kMaxDuration = 60;
constexpr int kMaxChunkedDuration = 600;
constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_LANGUAGE_DETECT | MM_CAP_AUDIO_STREAM_IN;
constexpr size_t kFirstSnapshotSamples = kSampleRate / 2;
constexpr size_t kSnapshotIntervalSamples = kSampleRate;

struct Job {
  uint64_t id;
  int64_t deadline;
  int32_t rate;
  std::string language;
  std::string prompt;
  double max_chunk_sec;
  std::vector<float> pcm;
  int32_t cancellation = MM_OK;
  bool partial = false;  // upload SSE asks for partial transcript text
  bool streaming = false;
  bool closed = false;
  bool queued = false;
  bool finished = false;
  bool has_snapshot = false;
  size_t last_started = 0;
  bool reuse_draft = false;
  std::vector<int32_t> draft;
  bool prioritize_final = false;
  bool preempt_snapshot = false;
  bool cache_snapshot = false;
  size_t last_completed = 0;
  vc::EventRecord last_transcript;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, std::unique_ptr<vc::kitten_asr::Runtime> runtime, bool cooperative_upload)
      : sink_(sink), runtime_(std::move(runtime)), cooperative_upload_(cooperative_upload) {
    if (cooperative_upload_)
      runtime_->set_upload_dispatch([this](std::function<void()> call) { dispatch_upload(std::move(call)); });
    try {
      worker_ = std::thread([this] { work(false); });
      if (cooperative_upload_) upload_worker_ = std::thread([this] { work(true); });
    } catch (...) {
      {
        std::lock_guard lock(mutex_);
        stopping_ = true;
      }
      ready_.notify_all();
      if (worker_.joinable()) worker_.join();
      if (upload_worker_.joinable()) upload_worker_.join();
      throw;
    }
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = kCaps;
    out->sample_rate = kSampleRate;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& req) override {
    if (const auto status = validate_request(req); !status.ok()) return status;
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
    auto job = std::make_shared<Job>(Job{handle.id, req.deadline_ns, req.sample_rate,
        req.language ? req.language : "", req.prompt ? req.prompt : "", max_chunk_sec,
        std::vector<float>(samples)});
    job->partial = (req.flags & MM_REQ_PARTIAL_TEXT) != 0;
    std::memcpy(job->pcm.data(), req.audio, req.audio_len);
    for (float sample : job->pcm) {
      if (!std::isfinite(sample)) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite audio sample", "audio");
    }
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "KittenASR is shutting down");
    enqueue(job);
    return Status::Ok();
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& req) override {
    if (const auto status = validate_request(req); !status.ok()) return status;
    if (req.sample_rate != kSampleRate)
      return Status::Error(MM_ERR_INVALID_AUDIO, "KittenASR stream requires 16 kHz mono float32 PCM", "audio");
    if (req.control_json) return unsupported("KittenASR stream controls");
    if (req.deadline_ns > 0 && vc::monotonic_ns() >= req.deadline_ns)
      return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
    auto job = std::make_shared<Job>(Job{handle.id, req.deadline_ns, req.sample_rate,
        req.language ? req.language : "", req.prompt ? req.prompt : "", 0, {}});
    job->streaming = true;
    const char* draft = std::getenv("KITTEN_ASR_STREAM_DRAFT");
    job->reuse_draft = draft && std::strcmp(draft, "1") == 0;
    job->prioritize_final = runtime_->prioritize_final();
    job->preempt_snapshot = runtime_->preempt_snapshot();
    const char* cache = std::getenv("KITTEN_ASR_STREAM_RESULT_CACHE");
    job->cache_snapshot = cache && std::strcmp(cache, "1") == 0;
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "KittenASR is shutting down");
    streams_.emplace(handle.id, std::move(job));
    wake(); // an idle stream still has a deadline
    return Status::Ok();
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t bytes) override {
    std::lock_guard lock(mutex_);
    const auto it = streams_.find(id);
    if (it == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown KittenASR stream");
    const auto& job = it->second;
    if (job->closed || job->cancellation != MM_OK)
      return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already closed", "audio");
    if (job->deadline > 0 && vc::monotonic_ns() >= job->deadline) {
      job->cancellation = MM_ERR_DEADLINE_EXCEEDED;
      enqueue(job);
      return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
    }
    if (bytes % sizeof(float) || (!audio && bytes))
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected complete float32 samples", "audio");
    if (!bytes) return Status::Ok();
    const size_t old_size = job->pcm.size();
    const size_t samples = bytes / sizeof(float);
    if (samples > size_t(kMaxDuration) * kSampleRate - old_size)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum stream duration is 60 seconds", "audio");
    job->pcm.resize(old_size + samples);
    std::memcpy(job->pcm.data() + old_size, audio, bytes);
    for (size_t i = old_size; i < job->pcm.size(); ++i) {
      if (!std::isfinite(job->pcm[i])) {
        job->pcm.resize(old_size);
        return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite audio sample", "audio");
      }
    }
    const size_t interval = job->last_started ? kSnapshotIntervalSamples : kFirstSnapshotSamples;
    if (job->pcm.size() - job->last_started >= interval)
      enqueue(job);
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::lock_guard lock(mutex_);
    const auto it = streams_.find(id);
    if (it == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown KittenASR stream");
    const auto& job = it->second;
    if (job->closed || job->cancellation != MM_OK)
      return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already closed", "audio");
    if (job->deadline > 0 && vc::monotonic_ns() >= job->deadline) {
      job->cancellation = MM_ERR_DEADLINE_EXCEEDED;
      enqueue(job);
      return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
    }
    if (job->pcm.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, "the stream carried no audio", "audio");
    job->closed = true;
    try {
      if (job->prioritize_final) enqueue_final(job);
      else enqueue(job);
    } catch (...) {
      job->closed = false;
      throw;
    }
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const int32_t status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancellation = status;
    if (active_upload_ && active_upload_->id == id) active_upload_->cancellation = status;
    for (const auto& job : queue_) {
      if (job->id != id) continue;
      job->cancellation = status;
      // A queued request that never started has no reader of its PCM.
      if (job != active_) std::vector<float>().swap(job->pcm);
    }
    for (const auto& job : upload_queue_) {
      if (job->id != id) continue;
      job->cancellation = status;
      if (job != active_upload_) std::vector<float>().swap(job->pcm);
    }
    if (const auto it = streams_.find(id); it != streams_.end()) {
      it->second->cancellation = status;
      if (it->second != active_) std::vector<float>().swap(it->second->pcm);
      enqueue(it->second);
    }
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      if (active_) active_->cancellation = MM_ERR_CANCELLED;
      if (active_upload_) active_upload_->cancellation = MM_ERR_CANCELLED;
      for (const auto& job : queue_) job->cancellation = MM_ERR_CANCELLED;
      for (const auto& job : upload_queue_) job->cancellation = MM_ERR_CANCELLED;
      for (const auto& [id, job] : streams_) {
        job->cancellation = MM_ERR_CANCELLED;
        enqueue(job);
      }
    }
    ready_.notify_all();
    worker_.join();
    if (upload_worker_.joinable()) upload_worker_.join();
  }

 private:
  Status validate_request(const mm_asr_params& req) const {
    if (req.task != MM_ASR_TRANSCRIBE || req.timestamps > MM_TIMESTAMPS_SEGMENT ||
        req.temperature != 0 || req.beam_size > 1)
      return unsupported("KittenASR options other than greedy transcription and segment timestamps");
    if (req.input != MM_AUDIO_IN_PCM_F32) return unsupported("KittenASR input other than mono float32 PCM");
    return Status::Ok();
  }

  void wake() {
    if (cooperative_upload_) ready_.notify_all();
    else ready_.notify_one();
  }

  void dispatch_upload(std::function<void()> call) {
    std::future<void> complete;
    {
      std::lock_guard lock(mutex_);
      complete = sdk_commands_.submit(std::move(call), stopping_);
    }
    wake();
    complete.get();
  }

  // All callers hold mutex_. Coalesce pending updates; the worker takes the newest audio snapshot.
  void enqueue(const std::shared_ptr<Job>& job) {
    if (job->queued || job->finished) return;
    auto& queue = cooperative_upload_ && !job->streaming ? upload_queue_ : queue_;
    queue.push_back(job);
    job->queued = true;
    wake();
  }

  // Committed audio supersedes speculative snapshots. Keep complete uploads and earlier commits in their order.
  void enqueue_final(const std::shared_ptr<Job>& job) {
    if (job->queued) {
      const auto current = std::find(queue_.begin(), queue_.end(), job);
      if (current == queue_.end()) throw std::logic_error("queued KittenASR stream missing from queue");
      std::rotate(current, std::next(current), queue_.end());
    } else {
      queue_.push_back(job);
      job->queued = true;
    }
    const auto speculative = [](const auto& pending) {
      return pending->streaming && !pending->closed && pending->cancellation == MM_OK;
    };
    // Stable, in-place partition avoids allocating another queue or losing a queued stream on allocation failure.
    auto first_snapshot = std::find_if(queue_.begin(), queue_.end(), speculative);
    for (auto it = first_snapshot; it != queue_.end(); ++it) {
      if (speculative(*it)) continue;
      std::rotate(first_snapshot, it, std::next(it));
      ++first_snapshot;
    }
    wake();
  }

  Status transcribe(Job& job, const std::vector<float>& pcm, bool final, vc::EventRecord* transcript,
                    bool* superseded, bool* yielded) {
    std::string emitted;
    const auto append = [&](const std::string& text) {
      if (!text.starts_with(emitted) || text.size() == emitted.size()) return;
      vc::EventRecord delta;
      delta.kind = MM_EVENT_TRANSCRIPT;
      delta.text = text.substr(emitted.size());
      delta.segment_index = 0;
      delta.is_final = 0;
      sink_->publish(job.id, std::move(delta));
      emitted = text;
    };
    std::function<void(const std::string&)> partial;
    if (job.partial) partial = append;
    auto result = runtime_->transcribe(pcm, job.rate, job.language, job.prompt, job.max_chunk_sec, [&] {
      std::lock_guard lock(mutex_);
      if (job.cancellation != MM_OK || (job.deadline > 0 && vc::monotonic_ns() >= job.deadline)) return true;
      // Finishing a stale speculative decode is unnecessary once the complete, strictly larger window is queued.
      if (job.prioritize_final && !final && job.closed && job.pcm.size() != pcm.size()) {
        *superseded = true;
        return true;
      }
      // Give queued complete work a chance at the next safe inference boundary. A new stream
      // must receive its first partial before it can yield; a closed stream can finish normally.
      if (job.preempt_snapshot && !final && !job.closed && job.has_snapshot &&
          ((cooperative_upload_ && (!upload_queue_.empty() || !sdk_commands_.empty())) ||
           std::any_of(queue_.begin(), queue_.end(), [](const auto& waiting) {
             return !waiting->finished && waiting->cancellation == MM_OK && (!waiting->streaming || waiting->closed);
           }))) {
        *yielded = true;
        return true;
      }
      return false;
    }, job.streaming ? static_cast<int64_t>(job.id) : 0, partial, job.reuse_draft ? &job.draft : nullptr);
    if (const auto* error = result.get("error"); error && error->is_string()) {
      if (result.bool_or("invalid_language", false))
        return Status::Error(MM_ERR_INVALID_LANGUAGE, error->str, "language");
      return Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error->str);
    }
    const auto* text = result.get("text");
    if (!text || !text->is_string()) throw std::runtime_error("KittenASR runtime returned no transcript field");
    if (job.partial && !emitted.empty()) {
      if (text->str.starts_with(emitted)) {
        append(text->str);
      } else {
        // Final normalization of a pathological repetition can revise an earlier hypothesis.
        // A correction is replacement text, never an append-only delta.
        vc::EventRecord correction;
        correction.kind = MM_EVENT_TRANSCRIPT;
        correction.is_final = 0;
        correction.t1_ms = static_cast<int64_t>(pcm.size()) * 1000 / job.rate;
        vc::json::Value fields;
        fields.type = vc::json::Value::Type::Object;
        fields.obj.push_back({"partial_snapshot", result});
        correction.fields_json = vc::json::dump(fields);
        sink_->publish(job.id, std::move(correction));
      }
    }
    transcript->kind = MM_EVENT_TRANSCRIPT;
    transcript->text = text->str;
    transcript->is_final = final;
    transcript->segment_index = 0;
    transcript->t0_ms = 0;
    transcript->t1_ms = static_cast<int64_t>(pcm.size()) * 1000 / job.rate;
    transcript->fields_json = vc::json::dump(result);
    return Status::Ok();
  }

  void work(bool upload) {
    auto& queue = upload ? upload_queue_ : queue_;
    auto& active = upload ? active_upload_ : active_;
    for (;;) {
      std::unique_lock lock(mutex_);
      if (upload) {
        ready_.wait(lock, [&] { return stopping_ || !queue.empty(); });
      } else {
        while (!stopping_) {
          const int64_t now = vc::monotonic_ns();
          int64_t next = 0;
          for (const auto& [id, stream] : streams_) {
            if (stream->deadline <= 0 || stream->cancellation != MM_OK) continue;
            if (stream->deadline <= now) {
              stream->cancellation = MM_ERR_DEADLINE_EXCEEDED;
              enqueue(stream);
            } else if (!next || stream->deadline < next) {
              next = stream->deadline;
            }
          }
          if (!queue.empty() || !sdk_commands_.empty()) break;
          if (next) ready_.wait_for(lock, std::chrono::nanoseconds(next - now));
          else ready_.wait(lock);
        }
      }
      const bool terminal_ready = !queue.empty() && (queue.front()->closed || queue.front()->cancellation != MM_OK ||
          (queue.front()->deadline > 0 && vc::monotonic_ns() >= queue.front()->deadline));
      if (!upload && sdk_commands_.should_run(!queue.empty(), terminal_ready)) {
        auto command = sdk_commands_.take();
        lock.unlock();
        command();
        continue;
      }
      if (queue.empty()) return;
      auto job = std::move(queue.front());
      queue.pop_front();
      job->queued = false;
      if (job->finished) continue;
      if (!upload) sdk_commands_.took_realtime(terminal_ready);
      active = job;
      const auto expired = [&] { return job->deadline > 0 && vc::monotonic_ns() >= job->deadline; };
      const bool run = job->cancellation == MM_OK && !expired();
      bool final = !job->streaming || job->closed;
      bool superseded = false;
      bool yielded = false;
      Status status = Status::Ok();
      vc::EventRecord transcript;
      std::vector<float> snapshot;
      const bool cached_final = run && final && job->streaming && job->cache_snapshot &&
          job->last_completed > 0 && job->last_completed == job->pcm.size();
      if (run && job->streaming) {
        try {
          if (cached_final) {
            transcript = std::move(job->last_transcript);
            transcript.is_final = 1;
            std::vector<float>().swap(job->pcm);
          } else {
            snapshot = final ? std::move(job->pcm) : job->pcm;
            job->last_started = snapshot.size();
          }
        } catch (const std::exception& error) {
          status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
        }
      }
      lock.unlock();
      if (run && status.ok() && !cached_final) {
        try {
          status = transcribe(*job, job->streaming ? snapshot : job->pcm, final, &transcript, &superseded, &yielded);
        } catch (const std::exception& error) {
          status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
        }
      }

      lock.lock();
      active.reset();
      if (job->cancellation != MM_OK) status = Status::Error(job->cancellation, "transcription cancelled");
      else if (expired()) status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
      else if (superseded) continue;  // finalize() already queued the complete window
      else if (yielded) {
        // Feed/finalize may already have queued the newer work. Otherwise resume at the end of
        // the queue after the committed request(s), taking the latest append-only PCM.
        try {
          enqueue_final(job);
          continue;
        } catch (const std::exception& error) {
          status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
        }
      }

      if ((job->prioritize_final || job->cache_snapshot) && !final && status.ok() && job->closed &&
          snapshot.size() == job->pcm.size()) {
        // Audio is append-only and the closed stream has exactly the samples we just decoded. Publish that
        // authoritative result instead of decoding an identical window again.
        final = true;
        transcript.is_final = 1;
        std::vector<float>().swap(job->pcm);
      }

      if (!final && status.ok()) {
        if (job->cache_snapshot) {
          // Commit may arrive after a completed snapshot. Its PCM is append-only, making an
          // equal-count snapshot authoritative without a second expensive whole-clip pass.
          try {
            job->last_transcript = transcript;
            job->last_completed = snapshot.size();
          } catch (const std::bad_alloc&) {
            job->last_completed = 0;
          }
        }
        // Growing audio may revise earlier words. Publish replacement snapshots separately from
        // append-only text deltas. A commit queued during inference supersedes this partial.
        if (!job->closed && (!transcript.text.empty() || job->has_snapshot)) {
          job->has_snapshot = true;
          transcript.text.clear();
          transcript.fields_json = "{\"partial_snapshot\":" + transcript.fields_json + "}";
          sink_->publish(job->id, std::move(transcript));
        }
        continue;
      }

      job->finished = true;
      if (job->streaming) {
        runtime_->release_stream(static_cast<int64_t>(job->id));
        streams_.erase(job->id);
      }
      if (status.ok()) sink_->publish(job->id, std::move(transcript));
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
  std::unique_ptr<vc::kitten_asr::Runtime> runtime_;
  const bool cooperative_upload_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::deque<std::shared_ptr<Job>> upload_queue_;
  vc::kitten_asr::UploadCommands sdk_commands_;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> streams_;
  std::shared_ptr<Job> active_;
  std::shared_ptr<Job> active_upload_;
  bool stopping_ = false;
  std::thread worker_;
  std::thread upload_worker_;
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
    bool cooperative_upload = false;
    if (const auto* option = options.get("upload_cooperative")) {
      if (std::string_view(name_) != "kitten-asr-medium-enhanced" || !option->is_bool())
        return Status::Error(MM_ERR_INVALID_ARGUMENT,
                             "upload_cooperative requires Medium Enhanced and a boolean", "options");
      cooperative_upload = option->b;
    }
    try {
      auto runtime = std::make_unique<vc::kitten_asr::Runtime>(*ctx.desc, name_, ctx.device_kind, enriched_, options);
      *out = std::make_unique<Instance>(ctx.sink, std::move(runtime), cooperative_upload);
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
  registry.add(&tiny);
  registry.add(&small);
  registry.add(&medium);
}
