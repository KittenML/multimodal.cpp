// The ast-audioset plugin: audio in, sound-event labels out, through the transcription API. The transcript text is
// the ranked labels and the segment carries each label's index, score and logit.
#include "ast.h"
#include "frontend.h"
#include "../cohere_asr/cpu_backend.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/cpu_features.h"
#include "vc/registry.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

// One thread per physical core this process may run on, up to 16. Many cloud and ARM CPUs have one thread per core,
// where half the logical count would leave half of them idle. shortcut: a cgroup CPU quota without a CPU set is not
// read; set the threads option there.
int default_threads() {
  int threads = static_cast<int>(std::thread::hardware_concurrency() / 2);
#ifdef __linux__
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
    const std::vector<int>& core_of = vc::platform::cpu_topology().core_of;
    std::set<int> cores;
    int listed = 0;
    for (int cpu = 0; cpu < static_cast<int>(core_of.size()); ++cpu) {
      if (!CPU_ISSET(cpu, &cpus)) continue;
      cores.insert(core_of[cpu]);
      ++listed;
    }
    // A container that reports its own CPU count can allow CPUs the topology does not list.
    threads = listed == CPU_COUNT(&cpus) ? static_cast<int>(cores.size()) : std::min(threads, CPU_COUNT(&cpus));
  }
#endif
  return std::clamp(threads, 1, 16);
}

using vc::Status;
using mm_ast::kSampleRate;
constexpr int kTopK = 5;      // the publisher pipeline's default

enum class Function { softmax, sigmoid, none };

struct Request {
  uint64_t id;
  int64_t deadline;
  int top_k = kTopK;
  Function function = Function::softmax;  // the publisher pipeline's default for this checkpoint
  bool exact_attention = false;           // the load option attention, unless control.attention says otherwise
  bool apple_cpu_sgemm = true;
  int64_t duration_ms = 0;
  std::vector<float> patches;
  int32_t cancellation = MM_OK;
};

std::string parse_control(const char* text, int classes, Request* job) {
  if (!text || !*text) return {};
  vc::json::Value value;
  std::string error;
  if (!vc::json::parse(text, &value, &error) || !value.is_object()) return "control must be a JSON object";
  size_t known = 0;
  if (const auto* k = value.get("top_k")) {
    ++known;
    double n = 0;
    if (k->is_number()) n = k->num;
    else if (std::sscanf(k->is_string() ? k->str.c_str() : "", "%lf", &n) != 1) n = 0;
    if (n < 1 || n > classes || std::floor(n) != n) return "top_k must be a whole number from 1 to 527";
    job->top_k = static_cast<int>(n);
  }
  if (const auto* f = value.get("function_to_apply")) {
    ++known;
    if (f->is_string() && f->str == "softmax") job->function = Function::softmax;
    else if (f->is_string() && f->str == "sigmoid") job->function = Function::sigmoid;
    else if (f->is_string() && f->str == "none") job->function = Function::none;
    else return "function_to_apply must be softmax, sigmoid or none";
  }
  if (const auto* a = value.get("attention")) {
    ++known;
    if (!a->is_string() || (a->str != "flash" && a->str != "exact")) return "attention must be flash or exact";
    job->exact_attention = a->str == "exact";
  }
  if (const auto* sgemm = value.get("apple_cpu_sgemm")) {
    ++known;
    if (!sgemm->is_bool()) return "apple_cpu_sgemm must be a boolean";
    job->apple_cpu_sgemm = sgemm->b;
  }
  if (value.obj.size() != known) return "AST accepts top_k, function_to_apply, attention and apple_cpu_sgemm";
  return {};
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, bool exact_attention,
           ggml_backend_t backend, bool apple_cpu_sgemm)
      : sink_(sink), exact_attention_(exact_attention), apple_cpu_sgemm_(apple_cpu_sgemm), model_(path, threads, backend),
        worker_([this] { work(); }) {}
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
      return unsupported("Sound classification with a language, prompt, temperature, beam, streaming or word times");
    }
    Request job{handle.id, params.deadline_ns};
    job.exact_attention = exact_attention_;
    job.apple_cpu_sgemm = apple_cpu_sgemm_;
    if (const auto error = parse_control(params.control_json, static_cast<int>(model_.labels().size()), &job);
        !error.empty()) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error, "control");
    }
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "AST accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else {
      const bool f32 = params.input == MM_AUDIO_IN_PCM_F32;
      const size_t bytes = f32 ? sizeof(float) : sizeof(int16_t);
      if (!params.audio || params.audio_len % bytes) {
        return Status::Error(MM_ERR_INVALID_AUDIO, "AST expects whole mono PCM samples", "audio");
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
    if (rate < 8000 || rate > 48000 || pcm.size() * 40 < static_cast<size_t>(rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "AST expects at least 25 milliseconds at 8 to 48 kHz", "audio");
    }
    if (!std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "AST audio contains nonfinite samples", "audio");
    }
    job.duration_ms = static_cast<int64_t>(pcm.size()) * 1000 / rate;
    // Only the first 10.24 s are read, so do not resample what follows.
    pcm.resize(std::min(pcm.size(), static_cast<size_t>(rate) * 11));
    job.patches.resize(static_cast<size_t>(mm_ast::kPatches) * mm_ast::kPatch * mm_ast::kPatch);
    mm_ast::patches(mm_ast::resample_16k(pcm, rate), model_.mean(), model_.std(), job.patches.data());
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "AST is shutting down");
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
      active_ = std::move(queue_.front());
      queue_.pop_front();
      if (active_->cancellation == MM_OK && active_->deadline > 0 && vc::monotonic_ns() >= active_->deadline) {
        active_->cancellation = MM_ERR_DEADLINE_EXCEEDED;
      }
      const bool run = active_->cancellation == MM_OK;
      lock.unlock();

      Status status = Status::Ok();
      std::vector<float> logits;
      try {
        if (run) logits = model_.run(active_->patches, active_->exact_attention, active_->apple_cpu_sgemm);
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }

      lock.lock();
      const Request job = std::move(*active_);
      active_.reset();
      lock.unlock();
      if (job.cancellation != MM_OK) status = Status::Error(job.cancellation, "AST request cancelled");
      else if (status.ok()) publish_labels(job, logits.data());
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

  void publish_labels(const Request& job, const float* logits) {
    const auto& labels = model_.labels();
    std::vector<int> order(labels.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + job.top_k, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
    float peak = -INFINITY, total = 0;
    for (size_t i = 0; i < labels.size(); ++i) peak = std::max(peak, logits[i]);
    for (size_t i = 0; i < labels.size(); ++i) total += std::exp(logits[i] - peak);

    std::string text, json = "{\"labels\":[";
    for (int rank = 0; rank < job.top_k; ++rank) {
      const int i = order[rank];
      const float score = job.function == Function::softmax   ? std::exp(logits[i] - peak) / total
                          : job.function == Function::sigmoid ? 1.f / (1.f + std::exp(-logits[i]))
                                                              : logits[i];
      char value[32], logit[32];
      std::snprintf(value, sizeof(value), "%.6f", score);
      std::snprintf(logit, sizeof(logit), "%.6f", logits[i]);
      text += (rank ? "; " : "") + labels[i] + " (" + value + ")";
      json += std::string(rank ? "," : "") + "{\"index\":" + std::to_string(i) +
              ",\"label\":" + vc::json::quote(labels[i]) + ",\"score\":" + value + ",\"logit\":" + logit + '}';
    }
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.text = std::move(text);
    event.fields_json = json + "]}";
    event.segment_index = 0;
    event.is_final = 1;
    event.t0_ms = 0;
    event.t1_ms = std::min<int64_t>(job.duration_ms, mm_ast::kFrames * 10);  // later audio is not read
    sink_->publish(job.id, std::move(event));
  }

  vc::EventSink* sink_;
  const bool exact_attention_;
  const bool apple_cpu_sgemm_;
  mm_ast::Model model_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  std::optional<Request> active_;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "ast-audioset"; }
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
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported AST device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "An AST GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "AST options must be a JSON object", "options");
    }
    int threads = default_threads();
    const auto* count = options.get("threads");
    const auto* attention = options.get("attention");
    const auto* apple_cpu_sgemm = options.get("apple_cpu_sgemm");
    if (options.obj.size() != static_cast<size_t>((count != nullptr) + (attention != nullptr) +
                                                  (apple_cpu_sgemm != nullptr))) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "AST supports threads, attention and apple_cpu_sgemm", "options");
    }
    if (count && (!count->is_number() || count->num < 1 || count->num > 256 || std::floor(count->num) != count->num)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "AST threads must be a whole number from 1 to 256", "threads");
    }
    if (attention && !(attention->is_string() && (attention->str == "flash" || attention->str == "exact"))) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "AST attention must be flash or exact", "attention");
    }
    if (apple_cpu_sgemm && !apple_cpu_sgemm->is_bool()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "AST apple_cpu_sgemm must be a boolean", "options");
    }
    if (count) threads = static_cast<int>(count->num);

    ggml_backend_t backend = nullptr;
    mm_cohere_asr::load_backends();  // packaged builds ship each ggml backend, CUDA too, as a module
    if (!wanted) {
      backend = mm_cohere_asr::init_cpu_backend();
    } else if (const auto registry = ggml_backend_reg_by_name(wanted);
               registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
      backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
    }
    if (!backend) {
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("AST cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or "
                               "run on the CPU (multimodal: --device cpu).",
                           "backend");
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, attention && attention->str == "exact", backend,
                                        !apple_cpu_sgemm || apple_cpu_sgemm->b);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the AST weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(ast_audioset) {
  static Plugin plugin;
  registry.add(&plugin);
}
