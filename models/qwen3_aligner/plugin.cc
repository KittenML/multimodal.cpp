// The Qwen3-ForcedAligner plugin. A request's features and tokens are made on the caller's thread. One thread then takes the
// recordings that are waiting, those of similar length together, through the model.
#include "model.h"
#include "timing.h"
#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using vc::Status;
using namespace mm_qwen3_aligner;

constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_WORD_TIMESTAMPS;
constexpr int kGpuBatch = 64;  // recordings taken through the model together; a CPU takes them one by one, with all its threads
constexpr int kBatchTokens = 4096;            // of all prompts of a batch, padding included; more at once are not faster

constexpr struct {
  const char *code, *name;
  Splitter splitter;
} kLanguages[] = {{"zh", "chinese", Splitter::kSpaces},    {"yue", "cantonese", Splitter::kSpaces}, {"en", "english", Splitter::kSpaces},
                  {"de", "german", Splitter::kSpaces},     {"es", "spanish", Splitter::kSpaces},    {"fr", "french", Splitter::kSpaces},
                  {"it", "italian", Splitter::kSpaces},    {"pt", "portuguese", Splitter::kSpaces}, {"ru", "russian", Splitter::kSpaces},
                  {"ko", "korean", Splitter::kKorean},     {"ja", "japanese", Splitter::kJapanese}};

struct Job {
  uint64_t id = 0;
  int64_t deadline = 0;
  int32_t cancellation = MM_OK;
  std::string text, language;
  std::vector<std::u32string> words;
  std::vector<int32_t> tokens;
  std::vector<float> mel;
  int frames = 0;
  double seconds = 0;
  Clip clip() const { return {mel, frames, tokens}; }
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, int batch, ggml_backend_t backend)
      : sink_(sink), model_(path, threads, backend), batch_(model_.gpu() ? batch : 1), worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = kCaps;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) || params.beam_size > 1) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "Qwen3-ForcedAligner only times the words of align_text");
    }
    auto job = std::make_shared<Job>();
    job->id = handle.id;
    job->deadline = params.deadline_ns;
    Splitter splitter = Splitter::kSpaces;
    if (Status s = read_text(params, job.get(), &splitter); !s.ok()) return s;

    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Qwen3-ForcedAligner accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
      if (!std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x); })) {
        return Status::Error(MM_ERR_INVALID_AUDIO, "the audio contains nonfinite samples", "audio");
      }
    } else if (!mm_nemotron::append_pcm(params.input, params.audio, params.audio_len, &pcm).ok()) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Qwen3-ForcedAligner expects whole, finite samples of mono PCM", "audio");
    }
    if (rate < 8000 || rate > 48000 || pcm.empty()) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Qwen3-ForcedAligner expects audio at 8 to 48 kHz", "audio");
    }
    const auto too_long = [] { return Status::Error(MM_ERR_AUDIO_TOO_LONG, "the recording and its text are longer than the model can take at once", "audio"); };
    if (pcm.size() > static_cast<size_t>(rate) * kLongestSeconds) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG,
                           "the recording is longer than 5 minutes, the longest the model can time; cut it and its text into parts",
                           "audio");
    }
    if (rate != kSampleRate) pcm = vc::resample(pcm, rate, kSampleRate);
    float peak = 0;
    for (const float x : pcm) peak = std::max(peak, std::abs(x));
    if (peak > 1) {
      for (float& x : pcm) x /= peak;
    }
    job->seconds = static_cast<double>(pcm.size()) / kSampleRate;
    job->frames = Frontend::frames(pcm.size());

    job->words = model_.text().words(from_utf8(job->text), splitter);
    if (job->words.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "align_text has no words", "align_text");
    for (const auto& word : job->words) {
      model_.text().tokenize(word, &job->tokens);
      job->tokens.insert(job->tokens.end(), 2, kMarker);
    }
    if (job->clip().length() > kLongestPrompt) return too_long();
    job->mel = model_.frontend().features(std::move(pcm));
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Qwen3-ForcedAligner is shutting down");
      waiting_.push_back(std::move(job));
    }
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    {
      std::lock_guard lock(mutex_);
      for (auto* jobs : {&waiting_, &running_}) {
        for (auto& job : *jobs) {
          if (job->id == id) job->cancellation = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
        }
      }
    }
    ready_.notify_one();
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      for (auto* jobs : {&waiting_, &running_}) {
        for (auto& job : *jobs) job->cancellation = MM_ERR_CANCELLED;
      }
    }
    ready_.notify_one();
    worker_.join();
  }

 private:
  using Jobs = std::vector<std::shared_ptr<Job>>;

  // The transcript, and how its language is cut into words.
  static Status read_text(const mm_asr_params& params, Job* job, Splitter* splitter) {
    vc::json::Value control;
    std::string error;
    if (params.control_json && *params.control_json && (!vc::json::parse(params.control_json, &control, &error) || !control.is_object())) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "control must be a JSON object", "control");
    }
    for (const auto& [name, value] : control.obj) {
      if (name != "align_text") return Status::Error(MM_ERR_INVALID_REQUEST, "Qwen3-ForcedAligner has no control " + name, name);
      if (value.is_string()) job->text = value.str;
    }
    if (job->text.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "Qwen3-ForcedAligner needs the transcript in align_text", "align_text");
    std::string asked = params.language ? params.language : "";
    std::transform(asked.begin(), asked.end(), asked.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c; });
    if (asked.empty()) return Status::Ok();
    std::string list;
    for (const auto& language : kLanguages) {
      if (asked == language.code || asked == language.name) {
        job->language = language.code;
        *splitter = language.splitter;
        return Status::Ok();
      }
      list += (list.empty() ? "" : ", ") + std::string(language.code);
    }
    return Status::Error(MM_ERR_INVALID_LANGUAGE, "Qwen3-ForcedAligner's languages are " + list, "language");
  }

  // Takes out cancelled and late requests. With the lock held.
  Jobs sweep(Jobs& jobs) {
    const int64_t now = vc::monotonic_ns();
    Jobs over;
    std::erase_if(jobs, [&](const auto& job) {
      if (job->cancellation == MM_OK && job->deadline > 0 && now >= job->deadline) job->cancellation = MM_ERR_DEADLINE_EXCEEDED;
      if (job->cancellation == MM_OK) return false;
      over.push_back(job);
      return true;
    });
    return over;
  }

  // The oldest waiting request and those closest to it in length: the less padding, the less wasted work.
  Jobs next_batch() {
    if (waiting_.empty()) return {};
    const int oldest = waiting_.front()->clip().length();
    std::stable_sort(waiting_.begin() + 1, waiting_.end(), [&](const auto& a, const auto& b) {
      return std::abs(a->clip().length() - oldest) < std::abs(b->clip().length() - oldest);
    });
    size_t count = 0;
    for (int longest = 0; count < waiting_.size() && static_cast<int>(count) < batch_; ++count) {
      longest = std::max(longest, waiting_[count]->clip().length());
      if (count > 0 && static_cast<int>(count + 1) * longest > kBatchTokens) break;
    }
    const auto end = waiting_.begin() + static_cast<std::ptrdiff_t>(count);
    Jobs batch(waiting_.begin(), end);
    waiting_.erase(waiting_.begin(), end);
    std::stable_sort(waiting_.begin(), waiting_.end(), [](const auto& a, const auto& b) { return a->id < b->id; });  // as they came
    return batch;
  }

  void work() {
    std::unique_lock lock(mutex_);
    for (;;) {
      if (const Jobs over = sweep(waiting_); !over.empty()) {
        lock.unlock();
        for (const auto& job : over) cancelled(*job);
        lock.lock();
        continue;
      }
      running_ = next_batch();
      if (running_.empty()) {
        if (stopping_) return;
        ready_.wait_for(lock, std::chrono::milliseconds(200));  // wakes for deadlines
        continue;
      }
      const Jobs batch = running_;
      lock.unlock();
      align(batch);
      lock.lock();
      running_.clear();
    }
  }

  void align(const Jobs& batch) {
    try {
      std::vector<Clip> clips;
      for (const auto& job : batch) clips.push_back(job->clip());
      const auto times = model_.align(clips);
      std::unique_lock lock(mutex_);
      const Jobs over = sweep(running_);  // cancelled meanwhile
      lock.unlock();
      for (const auto& job : over) cancelled(*job);
      for (size_t i = 0; i < batch.size(); ++i) {
        if (std::find(over.begin(), over.end(), batch[i]) == over.end()) publish(*batch[i], times[i]);
      }
    } catch (const std::bad_alloc&) {
      if (batch.size() < 2) return done(*batch[0], Status::Error(MM_ERR_TRANSCRIPTION_FAILED, "not enough memory for this recording"));
      std::lock_guard lock(mutex_);  // the device is shared: go on with smaller batches
      batch_ = static_cast<int>(batch.size()) / 2;
      waiting_.insert(waiting_.begin(), batch.begin(), batch.end());
    } catch (const std::exception& error) {
      for (const auto& job : batch) done(*job, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what()));
    }
  }

  void publish(const Job& job, std::vector<int32_t> times) {
    for (int32_t& time : times) time *= kStep;
    times = repair(std::move(times));
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.text = job.text;
    event.is_final = 1;
    event.t0_ms = times.front();
    event.t1_ms = times.back();
    event.fields_json = job.language.empty() ? "{\"words\":[" : "{\"language\":" + vc::json::quote(job.language) + ",\"words\":[";
    for (size_t i = 0; i < job.words.size(); ++i) {
      char span[80];
      std::snprintf(span, sizeof(span), ",\"start\":%.3f,\"end\":%.3f}", times[2 * i] / 1000.0, times[2 * i + 1] / 1000.0);
      event.fields_json += (i ? ",{\"word\":" : "{\"word\":") + vc::json::quote(to_utf8(job.words[i])) + span;
    }
    event.fields_json += "]}";
    sink_->publish(job.id, std::move(event));
    done(job, Status::Ok());
  }

  void cancelled(const Job& job) { done(job, Status::Error(job.cancellation, "Qwen3-ForcedAligner request cancelled")); }

  void done(const Job& job, const Status& status) {
    vc::EventRecord event;
    event.kind = MM_EVENT_DONE;
    event.status = status.code;
    if (!status.ok()) {
      event.has_error = true;
      vc::fill_error(status, &event.error);
    }
    sink_->publish(job.id, std::move(event));
  }

  vc::EventSink* sink_;
  Model model_;
  int batch_;
  std::mutex mutex_;
  std::condition_variable ready_;
  Jobs waiting_, running_;  // waiting: in order of arrival
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "qwen3-forced-aligner"; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      case MM_DEVICE_VULKAN: wanted = "Vulkan"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported Qwen3-ForcedAligner device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Qwen3-ForcedAligner GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Qwen3-ForcedAligner options must be a JSON object", "options");
    }
    int threads = std::min(8, mm_nemotron::default_threads()), batch = kGpuBatch;
    for (const auto& [name, value] : options.obj) {
      int* option = name == "threads" ? &threads : name == "batch" ? &batch : nullptr;
      if (!option) return Status::Error(MM_ERR_INVALID_ARGUMENT, "Qwen3-ForcedAligner supports the options threads and batch", "options");
      if (!value.is_number() || value.num < 1 || value.num > 256 || std::floor(value.num) != value.num) {
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "Qwen3-ForcedAligner " + name + " must be a whole number from 1 to 256", name);
      }
      *option = static_cast<int>(value.num);
    }

#ifndef _WIN32
    // One queue of commands is all this uses, and each of ROCm's takes about 45 MB of the card. Read when HIP starts.
    if (ctx.device_kind == MM_DEVICE_HIP) setenv("GPU_MAX_HW_QUEUES", "1", 0);
#endif
    ggml_backend_t backend = nullptr;
    if (wanted) {
      mm_cohere_asr::load_backends();  // packaged builds ship each ggml backend, CUDA too, as a module
      const auto registry = ggml_backend_reg_by_name(wanted);
      if (registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
        backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
      }
    } else {
      backend = mm_cohere_asr::init_cpu_backend();
    }
    if (!backend) {
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("Qwen3-ForcedAligner cannot use ") + (wanted ? wanted : "CPU") + " device " + std::to_string(ctx.device) +
                               ". Check the driver or use --device-kind cpu.",
                           "backend");
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)), threads, batch, backend);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the Qwen3-ForcedAligner weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(qwen3_aligner) {
  static Plugin plugin;
  registry.add(&plugin);
}
