// The pyannote-community-1 plugin: speech in, who speaks when out, through the transcription API. The answer is one
// segment per speaker turn, with a "speaker" field, numbered in the order the speakers are first heard. The controls are
// the publisher's num_speakers, min_speakers and max_speakers, `exclusive` for its exclusive_speaker_diarization, and
// `speaker_embeddings`, which puts each speaker's embedding on that speaker's first turn.
#include "pipeline.h"

#include "../cohere_asr/cpu_backend.h"
#include "../wespeaker/cpu.h"
#include "../wespeaker/model.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/cpu_features.h"
#include "vc/platform/usable_cpus.h"
#include "vc/registry.h"

#include <gguf.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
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
constexpr int kRate = 16000;
constexpr int kMostSpeakers = 100;

// The PLDA model's matrices, which the pack holds in F64.
mm_pyannote::Plda read_plda(const std::filesystem::path& path) {
  const auto utf8 = path.u8string();
  ggml_context* data = nullptr;
  std::unique_ptr<gguf_context, void (*)(gguf_context*)> gguf(
      gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {false, &data}), gguf_free);
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(data, ggml_free);
  if (!gguf) throw std::runtime_error("pyannote pack: not a GGUF file");
  const auto get = [&](const char* name, size_t values) {
    const ggml_tensor* t = ggml_get_tensor(data, name);
    if (!t || t->type != GGML_TYPE_F64 || static_cast<size_t>(ggml_nelements(t)) != values) {
      throw std::runtime_error(std::string("pyannote pack: tensor ") + name + " is missing or has the wrong type or size");
    }
    const auto* p = static_cast<const double*>(t->data);
    return std::vector<double>(p, p + values);
  };
  constexpr size_t d = mm_pyannote::kDimension, k = mm_pyannote::kPlda;
  return {get("plda.mean1", d), get("plda.mean2", k), get("plda.lda", d * k),
          get("plda.mean", k), get("plda.axes", k * k), get("plda.phi", k)};
}

struct Request {
  uint64_t id = 0;
  int64_t deadline = 0;
  std::vector<float> pcm{};  // 16 kHz
  int32_t cancellation = MM_OK;
  mm_pyannote::Settings settings{};
  bool voices = false;  // speaker_embeddings
};

bool read_controls(const char* json, Request* job) {
  vc::json::Value control;
  std::string error;
  if (!vc::json::parse(json, &control, &error) || !control.is_object()) return false;
  size_t known = 0;
  mm_pyannote::Settings& settings = job->settings;
  struct Count {
    const char* name;
    int* value;
  };
  for (const Count& count : {Count{"num_speakers", &settings.num_speakers}, Count{"min_speakers", &settings.min_speakers},
                             Count{"max_speakers", &settings.max_speakers}}) {
    const auto* given = control.get(count.name);
    if (!given) continue;
    if (!given->is_number() || !(given->num >= 0 && given->num <= kMostSpeakers) || std::floor(given->num) != given->num) {
      return false;
    }
    *count.value = static_cast<int>(given->num);
    ++known;
  }
  struct Flag {
    const char* name;
    bool* value;
  };
  for (const Flag& flag : {Flag{"exclusive", &settings.exclusive}, Flag{"speaker_embeddings", &job->voices}}) {
    const auto* given = control.get(flag.name);
    if (!given) continue;
    if (!given->is_bool()) return false;
    *flag.value = given->b;
    ++known;
  }
  return control.obj.size() == known &&
         !(settings.min_speakers && settings.max_speakers && settings.min_speakers > settings.max_speakers);
}

bool load_module(const char* name) {
  std::error_code error;
  const auto executable = std::filesystem::read_symlink("/proc/self/exe", error);  // Linux; elsewhere an error
  const auto module = executable.parent_path() / name;
  return !error && std::filesystem::exists(module) && ggml_backend_load(module.string().c_str());
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, int batch, ggml_backend_t backend)
      : sink_(sink),
        embedding_(path, backend, threads, "pyannote_diarization"),
        segmentation_(path),
        plda_(read_plda(path)),
        threads_(threads),
        batch_(batch) {
    for (int i = 0; i < std::min(threads, 4); ++i) workers_.emplace_back([this] { work(); });
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kRate;
    out->caps = MM_CAP_ASR;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        (params.language && *params.language) || params.beam_size != 0 || (params.flags & MM_REQ_PARTIAL_TEXT) ||
        params.timestamps == MM_TIMESTAMPS_WORD) {
      return unsupported("Speaker diarization with a language, prompt, temperature, beam, streaming or word times");
    }
    Request job{handle.id, params.deadline_ns};
    if (params.control_json && *params.control_json && !read_controls(params.control_json, &job)) {
      return Status::Error(MM_ERR_INVALID_REQUEST,
                           "pyannote takes the controls num_speakers, min_speakers and max_speakers (0 to 100, 0 leaves "
                           "it open, min_speakers not above max_speakers), exclusive and speaker_embeddings",
                           "control");
    }
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "pyannote accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else {
      const bool f32 = params.input == MM_AUDIO_IN_PCM_F32;
      const size_t bytes = f32 ? sizeof(float) : sizeof(int16_t);
      if (!params.audio || params.audio_len % bytes) {
        return Status::Error(MM_ERR_INVALID_AUDIO, "pyannote expects whole mono PCM samples", "audio");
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
      return Status::Error(MM_ERR_INVALID_AUDIO, "pyannote expects audio at 8 to 48 kHz", "audio");
    }
    if (!std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "pyannote audio contains nonfinite samples", "audio");
    }
    job.pcm = rate == kRate ? std::move(pcm) : vc::resample(pcm, rate, kRate);
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "pyannote is shutting down");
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
      mm_pyannote::Result result;
      try {
        if (run) {
          mm_pyannote::Times times;
          result = mm_pyannote::diarize({segmentation_, embedding_, plda_, threads_, batch_}, job.pcm, job.settings,
                                        [&] { return stopped(job); }, &times);
          if (std::getenv("MM_PYANNOTE_TIMES")) {
            std::fprintf(stderr, "pyannote %.1f s of audio: segmentation %.3f, features %.3f, embeddings %.3f, "
                                 "clustering %.3f, total %.3f s\n", job.pcm.size() / double(kRate), times.segmentation,
                         times.front_end, times.embedding, times.clustering, times.total);
          }
        }
      } catch (const std::bad_alloc&) {
        status = Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for this recording");
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }

      lock.lock();
      std::erase(active_, &job);
      lock.unlock();
      if (job.cancellation != MM_OK) status = Status::Error(job.cancellation, "pyannote request cancelled");
      else if (status.ok()) publish(job, result);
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

  void publish(const Request& job, const mm_pyannote::Result& result) {
    std::vector<char> named(result.voice.size(), 0);
    for (size_t i = 0; i < result.turns.size(); ++i) {
      const mm_pyannote::Turn& turn = result.turns[i];
      const std::string speaker = "speaker_" + std::to_string(turn.speaker);
      vc::EventRecord event;
      event.kind = MM_EVENT_TRANSCRIPT;
      event.fields_json = "{\"speaker\":\"" + speaker + "\"";
      if (job.voices && !named[turn.speaker]) {
        named[turn.speaker] = 1;
        event.fields_json += ",\"embedding\":[";
        for (size_t d = 0; d < result.voice[turn.speaker].size(); ++d) {
          char text[32];
          const auto end = std::to_chars(text, text + sizeof(text), result.voice[turn.speaker][d]).ptr;
          if (d) event.fields_json += ',';
          event.fields_json.append(text, end);
        }
        event.fields_json += ']';
      }
      event.fields_json += '}';
      event.text = speaker;
      event.segment_index = static_cast<int32_t>(i);
      event.is_final = 1;
      event.t0_ms = static_cast<int64_t>(std::llround(turn.begin * 1000));
      event.t1_ms = static_cast<int64_t>(std::llround(turn.end * 1000));
      sink_->publish(job.id, std::move(event));
    }
  }

  vc::EventSink* sink_;
  mm_wespeaker::Model embedding_;
  const mm_pyannote::Segmentation segmentation_;
  const mm_pyannote::Plda plda_;
  const int threads_, batch_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  std::vector<Request*> active_;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "pyannote-community-1"; }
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
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported pyannote device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A pyannote GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "pyannote options must be a JSON object", "options");
    }
    int threads = static_cast<int>(std::clamp<size_t>(
        std::min<size_t>(vc::platform::cpu_topology().cores.size(), std::thread::hardware_concurrency()), 1, 64));
    threads = vc::platform::within_cpu_limit(threads);
    int batch = 8;  // chunks in one graph on a GPU
    size_t known = 0;
    const auto whole = [&](const char* name, int high, int* value) {
      const auto* given = options.get(name);
      if (!given) return true;
      ++known;
      if (!given->is_number() || given->num < 1 || given->num > high || std::floor(given->num) != given->num) return false;
      *value = static_cast<int>(given->num);
      return true;
    };
    if (!whole("threads", 64, &threads) || !whole("batch", 64, &batch) || options.obj.size() != known) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "pyannote supports the options threads and batch, 1 to 64", "options");
    }

    ggml_backend_t backend = nullptr;
    const bool own_kernels = !wanted && mm_wespeaker::cpu_kernels();
    if (!own_kernels) {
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
                             std::string("pyannote cannot use ") + (wanted ? wanted : "CPU") + " device " +
                                 std::to_string(ctx.device) + ". Check the driver or "
                                 "run on the CPU (multimodal: --device cpu).",
                             "backend");
      }
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, batch, backend);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the pyannote weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(pyannote) {
  static Plugin plugin;
  registry.add(&plugin);
}
