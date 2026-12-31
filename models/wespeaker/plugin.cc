// The wespeaker-resnet34-lm plugin: speech in, one speaker embedding out, through the transcription API. The
// transcript text is the embedding as a JSON array and the segment carries it as `embedding`. With the control
// `diarization` the answer is who speaks when instead: one segment per speaker turn, with a "speaker" field.
#include "diarize.h"
#include "fbank.h"
#include "model.h"
#include "cpu.h"
#include "../cohere_asr/cpu_backend.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/cpu_features.h"
#include "vc/platform/usable_cpus.h"
#include "vc/registry.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using vc::Status;
using mm_wespeaker::kSampleRate;

struct Request {
  uint64_t id = 0;
  int64_t deadline = 0, duration_ms = 0;
  std::vector<float> pcm{};  // 16 kHz
  int32_t cancellation = MM_OK;
  bool diarization = false;
  std::vector<std::pair<double, double>> speech{};  // the [begin, end] seconds with speech
  mm_wespeaker::Settings settings{};                // of diarization
};

// The controls: similarity (false; the server takes true off a several-file request), diarization and its settings, and
// the speech times, which the server finds with Silero for diarization and for vad.
bool read_controls(const char* json, Request* job) {
  vc::json::Value control;
  std::string error;
  if (!vc::json::parse(json, &control, &error) || !control.is_object()) return false;
  const auto* similarity = control.get("similarity");
  const auto* diarization = control.get("diarization");
  const auto* speech = control.get("speech");
  size_t known = (similarity != nullptr) + (diarization != nullptr) + (speech != nullptr);
  if ((similarity && (!similarity->is_bool() || similarity->b)) || (diarization && !diarization->is_bool()) ||
      (speech && !speech->is_array())) {
    return false;
  }
  job->diarization = diarization && diarization->b;
  mm_wespeaker::Settings& settings = job->settings;
  struct Range {
    const char* name;
    double* value;
    double low, high;
  };
  for (const Range& range : {Range{"diar_min_duration", &settings.min_duration, 0, 10},
                             Range{"diar_window_secs", &settings.window_secs, 0.2, 10},
                             Range{"diar_period_secs", &settings.period_secs, 0.1, 10}}) {
    const auto* given = control.get(range.name);
    if (!given) continue;
    if (!given->is_number() || !(given->num >= range.low && given->num <= range.high)) return false;
    *range.value = given->num;
    ++known;
  }
  if (const auto* cmn = control.get("diar_subseg_cmn")) {
    if (!cmn->is_bool()) return false;
    settings.subseg_cmn = cmn->b;
    ++known;
  }
  // `multimodal run` sends the defaults with every request; only diarization takes other values.
  const mm_wespeaker::Settings standard;
  if (control.obj.size() != known ||
      (!job->diarization && (settings.min_duration != standard.min_duration || settings.window_secs != standard.window_secs ||
                             settings.period_secs != standard.period_secs || settings.subseg_cmn != standard.subseg_cmn))) {
    return false;
  }
  if (!speech) return !job->diarization;
  double latest = 0;
  for (const auto& pair : speech->arr) {
    if (!pair.is_array() || pair.arr.size() != 2 || !pair.arr[0].is_number() || !pair.arr[1].is_number() ||
        pair.arr[0].num < latest || pair.arr[1].num < pair.arr[0].num) {
      return false;
    }
    latest = pair.arr[1].num;
    job->speech.emplace_back(pair.arr[0].num, pair.arr[1].num);
  }
  return job->diarization || !speech->arr.empty();  // for vad, no times at all would mean the whole recording
}

bool load_module(const char* name) {
  std::error_code error;
  const auto executable = std::filesystem::read_symlink("/proc/self/exe", error);  // Linux; elsewhere an error
  const auto module = executable.parent_path() / name;
  return !error && std::filesystem::exists(module) && ggml_backend_load(module.string().c_str());
}

// The stretches with speech, joined into one recording (the publisher's --vad).
std::vector<float> spoken(const std::vector<float>& pcm, const std::vector<std::pair<double, double>>& speech) {
  std::vector<float> joined;
  const double end = static_cast<double>(pcm.size());  // a time past it may not even fit a size_t
  for (const auto& [from, to] : speech) {
    const auto first = static_cast<size_t>(std::min(end, from * kSampleRate));
    const auto last = static_cast<size_t>(std::min(end, to * kSampleRate));
    joined.insert(joined.end(), pcm.begin() + static_cast<ptrdiff_t>(first), pcm.begin() + static_cast<ptrdiff_t>(last));
  }
  return joined;
}

class Instance final : public vc::ModelInstance {
 public:
  // Each worker takes one request. On the CPU they share the model's thread pool: a lone request gets every
  // thread, and `threads` requests each get one. With a ggml backend they compute features side by side (a few are
  // enough to keep the device fed) and take turns on it.
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, ggml_backend_t backend)
      : sink_(sink), model_(path, backend, threads), threads_(threads) {
    for (int i = 0; i < (backend ? std::min(threads, 4) : threads); ++i) workers_.emplace_back([this] { work(); });
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = MM_CAP_ASR;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        (params.language && *params.language) || params.beam_size != 0 || (params.flags & MM_REQ_PARTIAL_TEXT) ||
        params.timestamps == MM_TIMESTAMPS_WORD) {
      return unsupported("Speaker embedding with a language, prompt, temperature, beam, streaming or word times");
    }
    Request job{handle.id, params.deadline_ns};
    if (params.control_json && *params.control_json && !read_controls(params.control_json, &job)) {
      return Status::Error(MM_ERR_INVALID_REQUEST,
                           "WeSpeaker takes the controls similarity, which compares two or more files, and diarization, "
                           "which needs the server to find the speech; with diarization diar_min_duration (0 to 10 s), "
                           "diar_window_secs (0.2 to 10 s), diar_period_secs (0.1 to 10 s) and diar_subseg_cmn",
                           "control");
    }
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WeSpeaker accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else {
      const bool f32 = params.input == MM_AUDIO_IN_PCM_F32;
      const size_t bytes = f32 ? sizeof(float) : sizeof(int16_t);
      if (!params.audio || params.audio_len % bytes) {
        return Status::Error(MM_ERR_INVALID_AUDIO, "WeSpeaker expects whole mono PCM samples", "audio");
      }
      pcm.resize(params.audio_len / bytes);
      if (f32) {
        std::memcpy(pcm.data(), params.audio, params.audio_len);
      } else {
        const auto* data = static_cast<const uint8_t*>(params.audio);
        for (size_t i = 0; i < pcm.size(); ++i) {
          pcm[i] = static_cast<float>(static_cast<int16_t>(data[2 * i] | (data[2 * i + 1] << 8))) / 32768.f;
        }
      }
    }
    if (rate < 8000 || rate > 48000) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "WeSpeaker expects audio at 8 to 48 kHz", "audio");
    }
    // An embedding's memory grows with the length; diarization embeds short windows. Not info().max_audio_s: the
    // server would split the recording instead.
    if (!job.diarization && pcm.size() > static_cast<size_t>(rate) * mm_wespeaker::kMaxSeconds) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "WeSpeaker takes at most 10 minutes of audio", "audio");
    }
    if (!std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "WeSpeaker audio contains nonfinite samples", "audio");
    }
    job.duration_ms = static_cast<int64_t>(pcm.size()) * 1000 / rate;
    job.pcm = rate == kSampleRate ? std::move(pcm) : vc::resample(pcm, rate, kSampleRate);
    // --vad embeds the stretches with speech, joined.
    if (!job.diarization && !job.speech.empty()) job.pcm = spoken(job.pcm, job.speech);
    if (!job.diarization && mm_wespeaker::frame_count(job.pcm.size()) < mm_wespeaker::kMinFrames) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "WeSpeaker needs at least 105 milliseconds of audio", "audio");
    }
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "WeSpeaker is shutting down");
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    for (auto* job : active_) if (job->id == id) job->cancellation = status;
    for (auto& job : queue_) if (job.id == id) job.cancellation = status;
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      for (auto* job : active_) job->cancellation = MM_ERR_CANCELLED;
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    for (auto& worker : workers_) worker.join();
  }

 private:
  void work() {
    for (;;) {
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;
      Request job = std::move(queue_.front());
      queue_.pop_front();
      if (job.cancellation == MM_OK && job.deadline > 0 && vc::monotonic_ns() >= job.deadline) {
        job.cancellation = MM_ERR_DEADLINE_EXCEEDED;
      }
      const bool run = job.cancellation == MM_OK;
      active_.push_back(&job);
      lock.unlock();

      Status status = Status::Ok();
      std::vector<float> embedding;
      std::vector<mm_wespeaker::Turn> turns;
      try {
        if (run && !job.diarization) embedding = model_.embed(model_.features(job.pcm));
        if (run && job.diarization) {
          turns = mm_wespeaker::diarize(model_, job.pcm, job.speech, job.settings, threads_,
                                        [&] { return stopped(job); });
        }
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }

      lock.lock();
      std::erase(active_, &job);
      lock.unlock();
      if (job.cancellation != MM_OK) status = Status::Error(job.cancellation, "WeSpeaker request cancelled");
      else if (status.ok() && job.diarization) publish(job, turns);
      else if (status.ok()) publish(job, embedding);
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

  // Cancelled, or past its deadline.
  bool stopped(Request& job) {
    std::lock_guard lock(mutex_);
    if (job.cancellation == MM_OK && job.deadline > 0 && vc::monotonic_ns() >= job.deadline) {
      job.cancellation = MM_ERR_DEADLINE_EXCEEDED;
    }
    return job.cancellation != MM_OK;
  }

  void publish(const Request& job, const std::vector<mm_wespeaker::Turn>& turns) {
    for (size_t i = 0; i < turns.size(); ++i) {
      const std::string speaker = "speaker_" + std::to_string(turns[i].speaker);
      vc::EventRecord event;
      event.kind = MM_EVENT_TRANSCRIPT;
      event.fields_json = "{\"speaker\":\"" + speaker + "\"}";
      event.text = speaker;
      event.segment_index = static_cast<int32_t>(i);
      event.is_final = 1;
      event.t0_ms = static_cast<int64_t>(std::llround(turns[i].begin * 1000));
      event.t1_ms = static_cast<int64_t>(std::llround(turns[i].end * 1000));
      sink_->publish(job.id, std::move(event));
    }
  }

  void publish(const Request& job, const std::vector<float>& embedding) {
    std::string array = "[";
    for (const float value : embedding) {
      char text[32];
      const auto end = std::to_chars(text, text + sizeof(text), value).ptr;  // shortest form that reads back exactly
      if (array.size() > 1) array += ',';
      array.append(text, end);
    }
    array += ']';
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.fields_json = "{\"embedding\":" + array + "}";
    event.text = std::move(array);
    event.segment_index = 0;
    event.is_final = 1;
    event.t0_ms = 0;
    event.t1_ms = job.duration_ms;
    sink_->publish(job.id, std::move(event));
  }

  vc::EventSink* sink_;
  mm_wespeaker::Model model_;
  const int threads_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  std::vector<Request*> active_;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "wespeaker-resnet34-lm"; }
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
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported WeSpeaker device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A WeSpeaker GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "WeSpeaker options must be a JSON object", "options");
    }
    int threads = static_cast<int>(std::clamp<size_t>(
        std::min<size_t>(vc::platform::cpu_topology().cores.size(), std::thread::hardware_concurrency()), 1, 64));
    threads = vc::platform::within_cpu_limit(threads);
    const auto* count = options.get("threads");
    if (options.obj.size() != static_cast<size_t>(count != nullptr)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "WeSpeaker supports the option threads", "options");
    }
    if (count) {
      if (!count->is_number() || count->num < 1 || count->num > 64 || std::floor(count->num) != count->num) {
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "WeSpeaker threads must be a whole number from 1 to 64",
                             "threads");
      }
      threads = static_cast<int>(count->num);
    }

    ggml_backend_t backend = nullptr;
    const bool own_kernels = !wanted && mm_wespeaker::cpu_kernels();
    if (!own_kernels) {
      // A GPU start needs only ggml's GPU module: loading the others too cost a CUDA start 130 ms (OpenBLAS, for one,
      // starts a thread per core). Where the module is not found beside the executable, load them all.
      const char* module = ctx.device_kind == MM_DEVICE_CUDA  ? "libggml-cuda.so"
                           : ctx.device_kind == MM_DEVICE_HIP ? "libggml-hip.so"
                                                              : nullptr;
      if (!module || !load_module(module)) mm_cohere_asr::load_backends();
      if (!wanted) {
        backend = mm_cohere_asr::init_cpu_backend();
        if (backend) {
          const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(
              ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)), "ggml_backend_set_n_threads"));
          if (set_threads) set_threads(backend, threads);
        }
      } else if (const auto registry = ggml_backend_reg_by_name(wanted);
                 registry && ctx.device >= 0 &&
                 static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
        backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
      }
      if (!backend) {
        return Status::Error(MM_ERR_NO_BACKEND,
                             std::string("WeSpeaker cannot use ") + (wanted ? wanted : "CPU") + " device " +
                                 std::to_string(ctx.device) + ". Check the driver or "
                                 "run on the CPU (multimodal: --device cpu).",
                             "backend");
      }
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, backend);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the WeSpeaker weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(wespeaker) {
  static Plugin plugin;
  registry.add(&plugin);
}
