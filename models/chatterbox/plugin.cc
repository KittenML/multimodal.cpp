// Multimodal.cpp model plugin "chatterbox": Resemble AI's Chatterbox and Chatterbox Multilingual text to speech (MIT)
// on the shared ggml, on the CPU, CUDA, ROCm or Metal. desc.pack is a GGUF of tools/convert_chatterbox_gguf.py (one
// file: the backbone, S3Gen, the reference encoders, the tokenizer and the watermark), options_json:
//   {"threads": CPU threads, "watermark": true (false only on a lab engine)}
// Requests: voice "default" (the publisher's built-in voice), control_json {"reference_audio_b64": WAV} to clone a
// clip and {"exaggeration": 0.5}, language (multilingual, default en), seed, temperature, top_p, min_p,
// repetition_penalty, max_new_tokens, cfg_scale (the publisher's cfg_weight, default 0.5). Long text is cut into
// sentences by the server; one worker thread runs one request at a time.
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "../cohere_asr/cpu_backend.h"
#include "../ggml_tts/perth.h"
#include "../nemotron_asr/host.h"
#include "model.h"
#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace mm_chatterbox {
namespace {

using vc::Status;

constexpr const char* kRevision = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18";
constexpr const char* kLanguages[] = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
                                      "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"};

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The CPU threads a request uses when none are asked for. ggml's threads meet at a barrier after every op, so one
// slow core holds up all of them. shortcut: fast cores are told apart by Linux's cpu_capacity; elsewhere it is one
// thread per physical core.
int default_threads() {
  std::vector<long> capacity;
  for (long value = 0;; capacity.push_back(value)) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(capacity.size()) + "/cpu_capacity");
    if (!(file >> value)) break;
  }
  const int cores = mm_nemotron::default_threads();
  if (capacity.empty()) return cores;
  const long top = *std::max_element(capacity.begin(), capacity.end());
  const auto fast = std::count_if(capacity.begin(), capacity.end(), [top](long value) { return value * 5 >= top * 4; });
  return std::clamp(static_cast<int>(fast), 1, cores);
}

std::array<uint8_t, 44> wav_header(uint32_t bytes) {
  std::array<uint8_t, 44> h{};
  const auto put = [&h](size_t at, uint32_t v, int n) {
    for (int i = 0; i < n; ++i) h[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
  };
  std::memcpy(h.data(), "RIFF", 4);
  put(4, bytes + 36, 4);
  std::memcpy(h.data() + 8, "WAVEfmt ", 8);
  put(16, 16, 4);
  put(20, 1, 2);
  put(22, 1, 2);
  put(24, kSampleRate, 4);
  put(28, kSampleRate * 2, 4);
  put(32, 2, 2);
  put(34, 16, 2);
  std::memcpy(h.data() + 36, "data", 4);
  put(40, bytes, 4);
  return h;
}

struct Job {
  uint64_t id = 0;
  std::string text, language = "en";
  std::string reference;  // the WAV bytes to clone, or empty
  int format = MM_FORMAT_PCM;
  bool metrics = false, watermark = true;
  uint64_t seed = 0;
  Sampling sampling;
  int64_t deadline_ns = 0, submitted_ns = 0;
  std::atomic<int> cancelled{0};
};

Status stopped(const Job& job) {
  if (const int reason = job.cancelled.load()) return Status::Error(reason, "Chatterbox synthesis cancelled");
  if (job.deadline_ns && now_ns() >= job.deadline_ns)
    return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "Chatterbox deadline exceeded");
  return Status::Ok();
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(const vc::LoadContext& ctx, ggml_backend_t backend, const std::string& pack, int threads, bool watermark)
      : sink_(ctx.sink), backend_(backend), threads_(threads), lab_(ctx.engine_flags & MM_CFG_LAB) {
    // the Chinese word segmenter, a file that only Chinese requests need, lies beside the pack
    segmenter_ = std::filesystem::path(reinterpret_cast<const char8_t*>(pack.c_str())).parent_path() / "pkuseg-zh.gguf";
    pack_ = std::make_unique<Pack>(std::filesystem::path(reinterpret_cast<const char8_t*>(pack.c_str())), backend);
    const std::string precision = pack_->string("chatterbox.precision");
    // the F32 pack keeps attention and the KV cache in F32, the publisher's default precision
    const bool exact = precision == "f32";
    text_ = std::make_unique<Text>(*pack_);
    t3_ = std::make_unique<T3>(*pack_, backend, exact, exact);
    s3gen_ = std::make_unique<S3Gen>(*pack_, backend, exact);
    builtin_ = builtin_voice(*pack_);
    std::string error;
    if (!perth_.load(pack, &error) && !error.empty()) throw std::runtime_error(error);
    watermark_ = watermark && perth_.loaded();
    worker_ = std::thread([this] { work(); });
  }

  ~Instance() override {
    shutdown();
    s3gen_.reset();
    t3_.reset();
    pack_.reset();
    ggml_backend_free(backend_);
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_TTS_REFERENCE_AUDIO | (watermark_ ? MM_CAP_MARKING : 0u);
    out->sample_rate = kSampleRate;
    out->precision_tier = MM_TIER_P;
    std::snprintf(out->revision, sizeof out->revision, "%s", kRevision);
  }

  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& p) override {
    try {
      if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && p.format != MM_FORMAT_WAV)
        return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "chatterbox emits pcm, f32 or wav; the server encodes others",
                             "response_format");
      if (!p.text || p.text_len == 0 || p.text_len > 16384)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must be 1 to 16384 bytes", "input");
      if (p.speed != 0 && p.speed != 1)
        return Status::Error(MM_ERR_UNSUPPORTED, "Chatterbox has no speed control", "speed");
      if (p.voice != MM_INVALID_ID && p.voice != 1) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
      auto job = std::make_shared<Job>();
      job->id = handle.id;
      job->text.assign(p.text, p.text_len);
      if (job->text.find_first_not_of(" \t\r\n") == std::string::npos)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
      std::string language = p.language ? p.language : "";
      for (char& c : language) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (!language.empty() && language != "auto") {
        const bool known = std::find(std::begin(kLanguages), std::end(kLanguages), language) != std::end(kLanguages);
        if (!known || (!text_->multilingual() && language != "en"))
          return Status::Error(MM_ERR_INVALID_INPUT,
                               text_->multilingual() ? "unsupported language" : "this model speaks English only",
                               "language");
        std::error_code missing;
        if (language == "zh" && !std::filesystem::exists(segmenter_, missing))
          return Status::Error(MM_ERR_INVALID_INPUT,
                               "Chinese needs its word segmenter: multimodal pull chatterbox-multilingual --set language=zh",
                               "language");
        job->language = language;
      }
      if (p.marking == MM_MARKING_WATERMARK && !watermark_)
        return Status::Error(MM_ERR_UNSUPPORTED, "watermarking is not loaded", "marking");
      if (p.marking == MM_MARKING_NONE && watermark_ && !lab_)
        return Status::Error(MM_ERR_UNSUPPORTED, "unmarked speech is a lab-only setting", "marking");
      job->watermark = watermark_ && p.marking != MM_MARKING_NONE;
      job->format = p.format;
      job->metrics = p.flags & MM_REQ_METRICS;
      job->seed = (p.flags & MM_REQ_SEED) ? p.seed : std::random_device{}();
      job->deadline_ns = p.deadline_ns;
      job->submitted_ns = now_ns();
      const Status sampled = set_sampler(p.sampler, *job);
      if (!sampled.ok()) return sampled;
      const Status controlled = set_controls(p.control_json, *job);
      if (!controlled.ok()) return controlled;
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_CANCELLED, "model is shutting down");
      queued_.push_back(job);
      jobs_.emplace(job->id, job);
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_OVERLOADED, "Chatterbox cannot allocate request memory");
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input");
    }
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (std::string_view(name) != "default")
      return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
    *out = 1;
    return Status::Ok();
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v != 1) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "default");
    std::snprintf(out->language, sizeof out->language, "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = "[{\"name\":\"default\",\"language\":\"en\",\"kind\":0}]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::lock_guard lock(mutex_);
    const auto item = jobs_.find(id);
    if (item != jobs_.end()) item->second->cancelled.store(reason ? reason : MM_ERR_CANCELLED);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      for (const auto& [id, job] : jobs_) job->cancelled.store(MM_ERR_CANCELLED);
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

 private:
  static Status set_sampler(const mm_sampler& s, Job& job) {
    constexpr uint32_t supported = MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_P | MM_SAMPLER_HAS_MIN_P |
                                   MM_SAMPLER_HAS_MAX_NEW_TOKENS | MM_SAMPLER_HAS_REPETITION_PENALTY |
                                   MM_SAMPLER_HAS_CFG_SCALE;
    if (s.present & ~supported) return Status::Error(MM_ERR_UNSUPPORTED, "unsupported sampler option", "sampler");
    Sampling& out = job.sampling;
    const auto take = [&](uint32_t bit, double value, double low, double high, float& into) {
      if (!(s.present & bit)) return true;
      if (!(value >= low && value <= high)) return false;
      into = static_cast<float>(value);
      return true;
    };
    if (!take(MM_SAMPLER_HAS_TEMPERATURE, s.temperature, 0, 100, out.temperature))
      return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "temperature");
    if (!take(MM_SAMPLER_HAS_TOP_P, s.top_p, 0, 1, out.top_p) || ((s.present & MM_SAMPLER_HAS_TOP_P) && !(out.top_p > 0)))
      return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "top_p");
    if (!take(MM_SAMPLER_HAS_MIN_P, s.min_p, 0, 1, out.min_p))
      return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "min_p");
    if (!take(MM_SAMPLER_HAS_REPETITION_PENALTY, s.repetition_penalty, 1, 100, out.repetition_penalty))
      return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "repetition_penalty");
    if (!take(MM_SAMPLER_HAS_CFG_SCALE, s.cfg_scale, 0, 100, out.cfg_weight))
      return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "cfg_scale");
    if (s.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) {
      if (s.max_new_tokens < 1) return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "max_new_tokens");
      out.max_new_tokens = static_cast<int>(std::min<int64_t>(s.max_new_tokens, kMaxSpeechTokens));
    }
    return Status::Ok();
  }

  static Status set_controls(const char* json, Job& job) {
    if (!json || !*json) return Status::Ok();
    vc::json::Value controls;
    std::string error;
    if (!vc::json::parse(json, &controls, &error) || !controls.is_object())
      return Status::Error(MM_ERR_INVALID_REQUEST, "control_json is not a JSON object", "control_json");
    for (const auto& [key, value] : controls.obj) {
      if (key == "exaggeration" && value.is_number()) {
        if (!(value.num >= 0 && value.num <= 10))
          return Status::Error(MM_ERR_INVALID_INPUT, "exaggeration must be between 0 and 10", "exaggeration");
        job.sampling.exaggeration = static_cast<float>(value.num);
      } else if (key == "reference_audio_b64" && value.is_string()) {
        if (value.str.size() > 16u << 20 || !vc::decode_reference_base64(value.str, job.reference))
          return Status::Error(MM_ERR_INVALID_INPUT, "the reference must be a base64 WAV of at most 12 MB",
                               "reference_audio_b64");
      } else {
        return Status::Error(MM_ERR_UNSUPPORTED, "unknown control " + key, "control_json");
      }
    }
    return Status::Ok();
  }

  // The server sends the same reference with every sentence of a long text, so the last voice is kept.
  const Voice& voice(const Job& job) {
    if (job.reference.empty()) return builtin_;
    if (job.reference != reference_) {
      std::vector<float> pcm;
      int rate = 0;
      std::string error;
      if (!vc::decode_wav(job.reference, &pcm, &rate, &error) || !error.empty() || rate < 8000 || rate > 192000 ||
          pcm.size() > static_cast<size_t>(rate) * 60)
        throw std::invalid_argument("the reference must be a PCM WAV of at most 60 seconds");
      cloned_ = encode_reference(*pack_, backend_, pcm, rate, nullptr);
      reference_ = job.reference;
    }
    return cloned_;
  }

  void done(const Job& job, const Status& status) {
    {
      std::lock_guard lock(mutex_);
      jobs_.erase(job.id);
    }
    vc::EventRecord d;
    d.kind = MM_EVENT_DONE;
    d.status = status.code;
    if (!status.ok()) {
      d.has_error = true;
      vc::fill_error(status, &d.error);
    }
    sink_->publish(job.id, std::move(d));
  }

  void run(const Job& job) {
    const auto elapsed = [](int64_t from) { return (now_ns() - from) / 1e6; };
    const auto stop = [&job] { return !stopped(job).ok(); };
    int64_t start = now_ns();
    if (job.language == "zh" && !text_->chinese_loaded()) text_->load_chinese(*pack_, segmenter_);
    const std::vector<int32_t> ids = text_->encode(job.text, job.language);
    const Voice& speaker = voice(job);
    const double voice_ms = elapsed(start);
    std::mt19937_64 rng(job.seed);
    start = now_ns();
    const std::vector<int32_t> tokens = t3_->generate(speaker, ids, job.sampling, rng, stop);
    const double t3_ms = elapsed(start);
    if (const Status s = stopped(job); !s.ok()) return done(job, s);
    if (tokens.empty())
      return done(job, Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, "Chatterbox produced no audio"));
    double flow_ms = 0, vocoder_ms = 0;
    std::vector<float> pcm = s3gen_->synthesize(speaker, tokens, rng, stop, &flow_ms, &vocoder_ms);
    if (const Status s = stopped(job); !s.ok()) return done(job, s);
    // the multilingual model's last token decodes to noise: the publisher drops its audio
    if (text_->multilingual())
      pcm.resize(std::min(pcm.size(), (std::max<size_t>(tokens.size(), 2) - 1) * size_t(kSamplesPerToken)));
    start = now_ns();
    if (job.watermark) {
      std::vector<float> marked;
      perth_.apply(pcm, &marked, threads_);
      pcm.swap(marked);
    }
    const double watermark_ms = elapsed(start);

    vc::EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kSampleRate;
    ev.sample_begin = 0;
    ev.samples = static_cast<int32_t>(pcm.size());
    ev.chunk_index = 0;
    ev.is_final = 1;
    if (job.format == MM_FORMAT_F32) {
      ev.data.resize(pcm.size() * 4);
      std::memcpy(ev.data.data(), pcm.data(), ev.data.size());
    } else {
      ev.data.resize(pcm.size() * 2);
      for (size_t i = 0; i < pcm.size(); ++i) {
        const auto v = static_cast<int16_t>(std::clamp(std::lround(pcm[i] * 32768.0f), -32768L, 32767L));
        std::memcpy(ev.data.data() + i * 2, &v, 2);
      }
      if (job.format == MM_FORMAT_WAV) {
        const auto header = wav_header(static_cast<uint32_t>(ev.data.size()));
        ev.data.insert(ev.data.begin(), header.begin(), header.end());
      }
    }
    sink_->publish(job.id, std::move(ev));
    if (job.metrics) {
      vc::EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "chatterbox_request";
      m.fields_json = "{\"speech_tokens\":" + std::to_string(tokens.size()) + ",\"text_tokens\":" +
                      std::to_string(ids.size()) + ",\"audio_seconds\":" +
                      std::to_string(static_cast<double>(pcm.size()) / kSampleRate) + ",\"voice_ms\":" +
                      std::to_string(voice_ms) + ",\"t3_ms\":" + std::to_string(t3_ms) + ",\"flow_ms\":" +
                      std::to_string(flow_ms) + ",\"vocoder_ms\":" + std::to_string(vocoder_ms) +
                      ",\"watermark_ms\":" + std::to_string(watermark_ms) + ",\"total_ms\":" +
                      std::to_string(elapsed(job.submitted_ns)) + "}";
      sink_->publish(job.id, std::move(m));
    }
    done(job, Status::Ok());
  }

  // shortcut: one request at a time; batch T3 across requests if concurrent load matters.
  void work() {
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queued_.empty(); });
        if (queued_.empty()) return;
        job = std::move(queued_.front());
        queued_.pop_front();
      }
      try {
        if (const Status s = stopped(*job); !s.ok()) done(*job, s);
        else run(*job);
      } catch (const std::invalid_argument& error) {
        done(*job, Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input"));
      } catch (const std::bad_alloc&) {
        done(*job, Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for this request"));
      } catch (const std::exception& error) {
        done(*job, Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what()));
      }
    }
  }

  vc::EventSink* sink_;
  ggml_backend_t backend_;
  const int threads_;
  const bool lab_;
  bool watermark_ = false;
  std::unique_ptr<Pack> pack_;
  std::unique_ptr<Text> text_;
  std::unique_ptr<T3> t3_;
  std::unique_ptr<S3Gen> s3gen_;
  std::filesystem::path segmenter_;
  vc::ggml_tts::Perth perth_;
  Voice builtin_, cloned_;  // cloned_ and reference_ belong to the worker
  std::string reference_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> queued_;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::thread worker_;
  bool stopping_ = false;
};

class Plugin final : public vc::ModelPlugin {
 public:
  explicit Plugin(const char* name) : name_(name) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS | MM_CAP_TTS_REFERENCE_AUDIO; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;  // the ggml registry of the GPU asked for
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Chatterbox runs on the CPU, CUDA, ROCm or Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Chatterbox GGUF is required", "pack");
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &options, &error) || !options.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Chatterbox options must be a JSON object", "options");
    int threads = 0;
    bool watermark = true;
    for (const auto& [key, value] : options.obj) {
      if (key == "threads" && value.is_number() && value.num >= 1 && value.num <= 512) {
        threads = static_cast<int>(value.num);
      } else if (key == "watermark" && value.is_bool()) {
        watermark = value.b;
      } else {
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "Chatterbox takes threads and watermark", "options");
      }
    }
    if (!watermark && !(ctx.engine_flags & MM_CFG_LAB))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "watermark off is a lab-only setting", "options");
    if (!threads) threads = default_threads();

    mm_cohere_asr::load_backends();  // release packages build ggml with its backends as modules
    ggml_backend_t backend = nullptr;
    if (!wanted) {
      backend = mm_cohere_asr::init_cpu_backend();
      if (backend) {
        auto* device = ggml_backend_get_device(backend);
        auto* set = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
        if (set) set(backend, threads);
      }
    } else if (const auto registry = ggml_backend_reg_by_name(wanted);
               registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
      backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
    }
    if (!backend)
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("Chatterbox cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or run on the CPU.",
                           "backend");
    try {
      *out = std::make_unique<Instance>(ctx, backend, ctx.desc->pack, threads, watermark);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for Chatterbox", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }

 private:
  const char* name_;
};

}  // namespace
}  // namespace mm_chatterbox

// Two names so that the original and the multilingual model can be loaded side by side.
MM_DECLARE_PLUGINS(chatterbox) {
  static mm_chatterbox::Plugin original("chatterbox");
  static mm_chatterbox::Plugin multilingual("chatterbox-multilingual");
  registry.add(&original);
  registry.add(&multilingual);
}
