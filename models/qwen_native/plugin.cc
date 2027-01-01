#include <qwen.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

#include "../../core/src/registry/json_lite.h"
#include "reference_cache.h"
#include "vc/audio.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/usable_cpus.h"
#include "vc/registry.h"

namespace {
using vc::Status;
constexpr int kSampleRate = 24000;
constexpr size_t kMaxSamples = kSampleRate * 600;
// One token is one codec frame of 80 ms. Speech of max_new_tokens frames did not end by itself: the limit cut it.
constexpr size_t kSamplesPerToken = 1920;

std::string lowercase(std::string_view value) {
  std::string result(value);
  for (auto& character : result) character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
  return result;
}

std::string language_name(const char* language) {
  if (!language || !*language) return "auto";
  auto name = lowercase(language);
  auto code = name.substr(0, name.find('-'));
  constexpr std::pair<std::string_view, std::string_view> languages[] = {
      {"en", "english"}, {"zh", "chinese"}, {"fr", "french"}, {"de", "german"}, {"it", "italian"},
      {"ja", "japanese"}, {"ko", "korean"}, {"pt", "portuguese"}, {"ru", "russian"}, {"es", "spanish"}};
  for (const auto& [short_name, full_name] : languages) {
    if (code == short_name) return std::string(full_name);
  }
  return name;
}

vc::json::Value parse_object(std::string_view input) {
  vc::json::Value result;
  std::string error;
  if (!vc::json::parse(input, &result, &error)) throw std::invalid_argument(error);
  if (!result.is_object()) throw std::invalid_argument("expected a JSON object");
  return result;
}

struct Job {
  uint64_t id;
  int64_t deadline;
  int32_t format;
  bool streaming;
  std::string text;
  std::string language;
  std::string speaker;
  std::string instructions;
  std::string transcript;
  std::vector<float> reference;
  qt_tts_params synthesis{};
  std::atomic<int32_t> cancelled{0};
};

bool expired(const Job& job) {
  return job.deadline > 0 && vc::monotonic_ns() >= job.deadline;
}

Status invalid(std::string message, const char* field) {
  return Status::Error(MM_ERR_INVALID_REQUEST, std::move(message), field);
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(const vc::LoadContext& ctx, std::string_view type) : sink_(ctx.sink), type_(type) {
    const auto options = parse_object(ctx.options_json);
    const std::filesystem::path talker(ctx.desc->pack);
    auto codec = options.string_or("codec", (talker.parent_path() / "qwen-tokenizer-12hz-F32.gguf").string());
#if defined(__APPLE__) && TARGET_OS_IPHONE
    // The iOS build grows the talker KV cache on demand, so a second decode lane
    // costs ~30 MiB and lets two requests share each weight read.
    constexpr double kDefaultBatch = 2;
#else
    constexpr double kDefaultBatch = 1;
#endif
    const double workers = options.number_or("max_batch", kDefaultBatch);
    if (workers < 1 || workers > 32 || workers != std::trunc(workers))
      throw std::invalid_argument("max_batch must be an integer in 1–32");
    std::string device = "CPU";
    if (ctx.device_kind == MM_DEVICE_METAL) device = "MTL" + std::to_string(ctx.device);
    else if (ctx.device_kind == MM_DEVICE_CUDA) device = "CUDA" + std::to_string(ctx.device);
    else if (ctx.device_kind == MM_DEVICE_HIP) device = "ROCm" + std::to_string(ctx.device);
    const auto talker_path = talker.string();
    qt_init_params init{};
    qt_init_default_params(&init);
    init.talker_path = talker_path.c_str();
    init.codec_path = codec.c_str();
    init.device = device.c_str();
    init.max_batch = static_cast<int>(workers);
    // CUDA FlashAttention can generate incorrect speech on newer NVIDIA devices.
    if (const auto* flash = options.get("flash_attention"); flash && !flash->is_bool())
      throw std::invalid_argument("flash_attention must be a boolean");
    const bool default_flash = ctx.device_kind != MM_DEVICE_CUDA && init.use_fa;
    init.use_fa = options.bool_or("flash_attention", default_flash);
    if (const auto* clamp = options.get("clamp_fp16"); clamp && !clamp->is_bool())
      throw std::invalid_argument("clamp_fp16 must be a boolean");
    init.clamp_fp16 = options.bool_or("clamp_fp16", init.clamp_fp16);
#if QT_ABI_VERSION >= 7
    const auto cp_quant = options.string_or("cp_quant", "");
    init.cp_quant = cp_quant.empty() ? nullptr : cp_quant.c_str();
    // `threads` is the CLI's --threads (and serve's per-model threads); the specific keys override it.
    const double common_threads = options.number_or("threads", 0);
    for (const auto& [key, field] : {std::pair{"codec_threads", &init.codec_threads}, std::pair{"cpu_threads", &init.cpu_threads}}) {
      const double threads = options.number_or(key, common_threads);
      if (threads < 0 || threads > 256 || threads != std::trunc(threads))
        throw std::invalid_argument(std::string(key) + " must be an integer in 0–256");
      *field = static_cast<int>(threads);
    }
#endif
    // The SDK takes half of the processors it sees; a CPU quota hides none of them.
    if (ctx.device_kind == MM_DEVICE_CPU) {
      const int own = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);
      if (const int threads = vc::platform::within_cpu_limit(own); threads < own) {
#if QT_ABI_VERSION >= 7
        if (!init.cpu_threads) init.cpu_threads = threads;
#elif defined(__linux__)
        // This build has no option for it; --threads has none here either, so it goes the same way.
        const int chosen = static_cast<int>(options.number_or("threads", threads));
        setenv("MM_QWEN_TTS_CPU_THREADS", std::to_string(chosen).c_str(), 0);
#endif
      }
    }
    model_.reset(qt_init(&init));
    if (!model_) throw std::runtime_error(qt_last_error());
    if (std::string_view(qt_model_type(model_.get())) != type_) throw std::invalid_argument("checkpoint is for a different Qwen TTS mode");
    for (int i = 0; i < qt_n_speakers(model_.get()); ++i) speakers_.emplace_back(qt_speaker_name(model_.get(), i));
    for (int i = 0; i < qt_n_languages(model_.get()); ++i) languages_.emplace_back(qt_language_name(model_.get(), i));
    try {
      for (int i = 0; i < init.max_batch; ++i) workers_.emplace_back([this] { work(); });
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~Instance() override { shutdown(); }

  void info(mm_model_info* info) const override {
    info->task = MM_TASK_TTS;
    info->sample_rate = kSampleRate;
    info->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT;
    if (type_ == "base") info->caps |= MM_CAP_TTS_REFERENCE_AUDIO;
  }

  Status voice_lookup(const char* voice, uint64_t* id) override {
    const auto name = lowercase(voice ? voice : "");
    if (name.empty() || name == "default") {
      *id = 1;
      return Status::Ok();
    }
    const auto item = std::find_if(speakers_.begin(), speakers_.end(),
                                  [&](const auto& value) { return lowercase(value) == name; });
    if (item == speakers_.end()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    *id = static_cast<uint64_t>(item - speakers_.begin()) + 1;
    return Status::Ok();
  }

  Status voice_info(uint64_t id, mm_voice_info* info) override {
    if (id == 0 || id > std::max<size_t>(1, speakers_.size()))
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    std::snprintf(info->name, sizeof(info->name), "%s", speakers_.empty() ? "default" : speakers_[id - 1].c_str());
    return Status::Ok();
  }

  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& params) override {
    if (params.format != MM_FORMAT_PCM && params.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "Qwen TTS supports PCM16 and float32", "response_format");
    if (!params.text || !params.text_len || std::memchr(params.text, '\0', params.text_len))
      return Status::Error(MM_ERR_INVALID_INPUT, "expected nonempty text without NUL", "input");
    if (params.speed != 0 && params.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "Qwen3-TTS supports speed 1.0 only", "speed");
    if (params.marking == MM_MARKING_WATERMARK) return unsupported("watermark");
    const auto voice = params.voice ? params.voice : 1;
    if (voice > std::max<size_t>(1, speakers_.size())) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    const auto language = language_name(params.language);
    if (language != "auto" && std::none_of(languages_.begin(), languages_.end(),
                                           [&](const auto& value) { return lowercase(value) == language; }))
    {
      std::string known = "auto";
      for (const auto& value : languages_)
        if (lowercase(value) != "auto") known += ", " + value;
      return invalid("unsupported language: use one of " + known, "language");
    }
    try {
      auto job = std::make_shared<Job>();
      job->id = handle.id;
      job->deadline = params.deadline_ns;
      job->format = params.format;
      job->streaming = params.output == MM_OUTPUT_STREAM;
      job->text.assign(params.text, params.text_len);
      job->language = language;
      if (type_ == "custom_voice" && voice <= speakers_.size()) job->speaker = speakers_[voice - 1];
      qt_tts_default_params(&job->synthesis);
      if (params.flags & MM_REQ_SEED) {
        if (params.seed > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return invalid("seed is outside the int64 range", "seed");
        job->synthesis.seed = static_cast<int64_t>(params.seed);
      }
      const auto parsed = parse_controls(params.control_json, *job);
      if (!parsed.ok()) return parsed;
      const auto sampled = set_sampler(params.sampler, job->synthesis);
      if (!sampled.ok()) return sampled;
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_CANCELLED, "model is shutting down");
      queued_.push_back(job);
      try {
        jobs_.emplace(job->id, job);
      } catch (...) {
        queued_.pop_back();
        throw;
      }
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_OVERLOADED, "Qwen TTS cannot allocate request memory");
    } catch (const std::exception& error) {
      return invalid(error.what(), "control");
    }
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
    for (auto& worker : workers_) if (worker.joinable()) worker.join();
  }

 private:
  Status parse_controls(const char* json, Job& job) {
    const auto controls = parse_object(json ? json : "{}");
    // VoiceDesign takes no recording from a client. The server sends a long text in parts, and each later part goes on
    // from the sound and the words of the first, so that it keeps the voice.
    const bool design = type_ == "voice_design";
    const char* wav_key = design ? "continue_audio_b64" : "reference_audio_b64";
    const char* text_key = design ? "continue_text" : "reference_text";
    const auto* wav = controls.get(wav_key);
    const auto* text = controls.get(text_key);
    const auto* instruction = controls.get("instructions");
    const auto* embedding = controls.get("x_vector_only_mode");
    const auto* token_limit = controls.get("max_tokens");
    const auto* subtalker_do_sample = controls.get("subtalker_do_sample");
    for (const auto& [key, value] : controls.obj)
      if (key != wav_key && key != text_key && key != "instructions" &&
          key != "x_vector_only_mode" && key != "max_tokens" && key != "subtalker_do_sample")
        return invalid("unsupported Qwen TTS control", key.c_str());
    if (subtalker_do_sample) {
      if (!subtalker_do_sample->is_bool()) return invalid("expected a boolean", "subtalker_do_sample");
      if (!subtalker_do_sample->b) job.synthesis.subtalker_temperature = 0.0f;
    }
    if (token_limit) {
      if (!token_limit->is_number() || token_limit->num < 1 || token_limit->num > std::numeric_limits<int>::max() ||
          token_limit->num != std::trunc(token_limit->num))
        return invalid("max_tokens must be a positive int", "max_tokens");
      job.synthesis.max_new_tokens = static_cast<int>(token_limit->num);
    }
    if (instruction) {
      if (type_ == "base" || !instruction->is_string())
        return invalid("style instructions require CustomVoice or VoiceDesign", "instructions");
      job.instructions = instruction->str;
    }
    if (design && job.instructions.empty()) return invalid("VoiceDesign requires instructions", "instructions");
    if (!wav && !text && !embedding) return Status::Ok();
    if ((type_ != "base" && !design) || !wav || !wav->is_string())
      return invalid(design ? "VoiceDesign continuation requires WAV audio" : "a WAV reference is required for Base-model voice cloning",
                     wav_key);
    if (design && embedding) return invalid("VoiceDesign continuation requires a transcript", "x_vector_only_mode");
    if (embedding && !embedding->is_bool()) return invalid("expected a boolean", "x_vector_only_mode");
    const bool embedding_only = embedding && embedding->b;
    if (!embedding_only && (!text || !text->is_string() || text->str.empty()))
      return invalid(design ? "VoiceDesign continuation requires a transcript"
                            : "a reference transcript is required for in-context cloning", text_key);
    std::string raw;
    std::string error;
    int rate = 0;
    std::vector<float> pcm;
    const size_t seconds = design ? 180 : 60;  // a first part is this long at most
    if (!vc::decode_reference_base64(wav->str, raw) || !vc::decode_wav(raw, &pcm, &rate, &error) ||
        pcm.empty() || rate <= 0 || pcm.size() > static_cast<size_t>(rate) * seconds)
      return invalid(design ? "continuation must be a valid PCM WAV of at most 180 seconds"
                            : "reference must be a valid PCM WAV of at most 60 seconds", wav_key);
    job.reference = vc::resample(pcm, rate, kSampleRate);
    // 1920 samples are one codec frame (80 ms); on much shorter clips the speaker encoder's padding aborts the process.
    if (job.reference.size() < kSamplesPerToken) return invalid("reference must be at least 80 ms of audio", wav_key);
    if (!embedding_only) job.transcript = text->str;
    return Status::Ok();
  }

  Status set_sampler(const mm_sampler& sampler, qt_tts_params& options) {
    constexpr uint32_t supported = MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_K | MM_SAMPLER_HAS_TOP_P |
                                   MM_SAMPLER_HAS_MAX_NEW_TOKENS | MM_SAMPLER_HAS_REPETITION_PENALTY;
    if (sampler.present & ~supported) return unsupported("sampler option");
    if (sampler.present & MM_SAMPLER_HAS_TEMPERATURE) {
      if (!std::isfinite(sampler.temperature) || sampler.temperature < 0) return invalid("temperature must be finite and nonnegative", "temperature");
      options.temperature = static_cast<float>(sampler.temperature);
    }
    if (sampler.present & MM_SAMPLER_HAS_TOP_K) {
      if (sampler.top_k < 0 || sampler.top_k > std::numeric_limits<int>::max()) return invalid("top_k is outside the supported range", "top_k");
      options.top_k = static_cast<int>(sampler.top_k);
    }
    if (sampler.present & MM_SAMPLER_HAS_TOP_P) {
      if (!std::isfinite(sampler.top_p) || sampler.top_p <= 0 || sampler.top_p > 1) return invalid("top_p must be in (0, 1]", "top_p");
      options.top_p = static_cast<float>(sampler.top_p);
    }
    if (sampler.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) {
      if (sampler.max_new_tokens < 1 || sampler.max_new_tokens > std::numeric_limits<int>::max())
        return invalid("maximum new tokens is outside the supported range", "max_new_tokens");
      options.max_new_tokens = static_cast<int>(sampler.max_new_tokens);
    }
    if (sampler.present & MM_SAMPLER_HAS_REPETITION_PENALTY) {
      if (!std::isfinite(sampler.repetition_penalty) || sampler.repetition_penalty <= 0)
        return invalid("repetition penalty must be positive", "repetition_penalty");
      options.repetition_penalty = static_cast<float>(sampler.repetition_penalty);
    }
    return Status::Ok();
  }

  void announce_audio(const Job& job, const float* samples, size_t count, size_t offset, int index, bool last) {
    if (!samples || count == 0 || offset > kMaxSamples || count > kMaxSamples - offset)
      throw std::runtime_error("invalid Qwen TTS output length");
    vc::EventRecord event;
    event.kind = MM_EVENT_AUDIO;
    event.sample_rate = kSampleRate;
    event.sample_begin = offset;
    event.samples = static_cast<int32_t>(count);
    event.chunk_index = index;
    event.is_final = last;
    const int width = job.format == MM_FORMAT_F32 ? 4 : 2;
    event.data.resize(count * width);
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(samples[i])) throw std::runtime_error("nonfinite Qwen TTS sample");
      uint32_t bits;
      if (width == 4) std::memcpy(&bits, &samples[i], sizeof(bits));
      else bits = static_cast<uint16_t>(std::clamp(std::lround(std::clamp(samples[i], -1.0f, 1.0f) * 32768), -32768L, 32767L));
      for (int byte = 0; byte < width; ++byte) event.data[i * width + byte] = static_cast<uint8_t>(bits >> (8 * byte));
    }
    sink_->publish(job.id, std::move(event));
  }

  Status synthesize(Job& job) {
    struct Stream {
      Instance& model;
      Job& job;
      size_t offset = 0;
      int index = 0;
      std::exception_ptr error;
      std::vector<float> pcm;
    } stream{*this, job, 0, 0, {}, {}};
    auto& options = job.synthesis;
    options.text = job.text.c_str();
    options.lang = job.language.c_str();
    if (!job.speaker.empty()) options.speaker = job.speaker.c_str();
    if (!job.instructions.empty()) options.instruct = job.instructions.c_str();
    std::shared_ptr<qt_voice_ref> encoded;
    // qt_extract_voice_ref also wants the speaker encoder, which VoiceDesign lacks: its part is encoded inline.
    if (!job.reference.empty() && type_ != "voice_design" && (encoded = voice_ref(job.reference))) {
      options.ref_spk_emb = encoded->ref_spk_emb;
      options.ref_spk_dim = encoded->ref_spk_dim;
      if (!job.transcript.empty()) {
        options.ref_codes = encoded->ref_codes;
        options.ref_T = encoded->ref_T;
        options.ref_text = job.transcript.c_str();
      }
    } else if (!job.reference.empty()) {
      options.ref_audio_24k = job.reference.data();
      options.ref_n_samples = static_cast<int>(job.reference.size());
      options.ref_text = job.transcript.empty() ? nullptr : job.transcript.c_str();
    }
    options.cancel = [](void* opaque) {
      const auto& pending = *static_cast<Job*>(opaque);
      return pending.cancelled.load() || expired(pending);
    };
    options.cancel_user_data = &job;
    if (job.streaming) {
      options.on_chunk = [](const float* pcm, int count, void* opaque) noexcept {
        auto& pending = *static_cast<Stream*>(opaque);
        if (pending.job.cancelled.load() || expired(pending.job)) return false;
        try {
          pending.model.announce_audio(pending.job, pcm, count, pending.offset, pending.index++, false);
          pending.offset += count;
          return true;
        } catch (...) {
          pending.error = std::current_exception();
          return false;
        }
      };
      options.on_chunk_user_data = &stream;
    } else if (!offline_decode_) {
      // Buffered requests decode through the stateful stream codec too: it restores the cached primed state of an ICL
      // reference instead of re-decoding the reference codes on every request (exact: the codec decoder is causal).
      options.on_chunk = [](const float* pcm, int count, void* opaque) noexcept {
        auto& pending = *static_cast<Stream*>(opaque);
        if (pending.job.cancelled.load() || expired(pending.job)) return false;
        try {
          if (count < 0 || pending.pcm.size() + static_cast<size_t>(count) > kMaxSamples)
            throw std::runtime_error("invalid Qwen TTS output length");
          pending.pcm.insert(pending.pcm.end(), pcm, pcm + count);
          return true;
        } catch (...) {
          pending.error = std::current_exception();
          return false;
        }
      };
      options.on_chunk_user_data = &stream;
    }
    qt_audio audio{};
    const auto rc = qt_synthesize(model_.get(), &options, &audio);
    const std::unique_ptr<qt_audio, decltype(&qt_audio_free)> release(&audio, &qt_audio_free);
    if (stream.error) std::rethrow_exception(stream.error);
    if (expired(job)) return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "Qwen TTS deadline exceeded");
    if (const auto cancellation = job.cancelled.load()) return Status::Error(cancellation, "Qwen TTS synthesis cancelled");
    if (rc != QT_STATUS_OK) return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, qt_last_error());
    const size_t made = job.streaming ? stream.offset : !offline_decode_ ? stream.pcm.size() : static_cast<size_t>(audio.n_samples);
    // Not a server error: the same request would stop at the same place again.
    if (made >= static_cast<size_t>(options.max_new_tokens) * kSamplesPerToken)
      return Status::Error(MM_ERR_INVALID_INPUT,
                           "the speech reached max_tokens (" + std::to_string(options.max_new_tokens) +
                               ") before it ended, so it is not complete; use a shorter text or raise max_tokens",
                           "max_tokens");
    if (job.streaming) {
      if (!stream.offset) return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, "Qwen TTS produced no audio");
    } else if (!offline_decode_) {
      if (stream.pcm.empty()) return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, "Qwen TTS produced no audio");
      announce_audio(job, stream.pcm.data(), stream.pcm.size(), 0, 0, true);
    } else {
      if (audio.sample_rate != kSampleRate || audio.channels != 1)
        return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, "unexpected Qwen TTS audio format");
      announce_audio(job, audio.samples, audio.n_samples, 0, 0, true);
    }
    return Status::Ok();
  }

  // Reuses the encoded reference when a request repeats a recent clip; null falls back to inline encoding.
  std::shared_ptr<qt_voice_ref> voice_ref(const std::vector<float>& pcm) {
    return references_.get(pcm, [&]() -> std::shared_ptr<qt_voice_ref> {
      std::shared_ptr<qt_voice_ref> encoded(new qt_voice_ref{}, [](qt_voice_ref* ref) {
        qt_voice_ref_free(ref);
        delete ref;
      });
      if (qt_extract_voice_ref(model_.get(), pcm.data(), static_cast<int>(pcm.size()), encoded.get()) != QT_STATUS_OK)
        return nullptr;
      return encoded;
    });
  }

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
      Status status;
      try {
        if (const auto cancelled = job->cancelled.load()) status = Status::Error(cancelled, "Qwen TTS synthesis cancelled");
        else if (expired(*job)) status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "Qwen TTS deadline exceeded");
        else status = synthesize(*job);
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
      }
      {
        std::lock_guard lock(mutex_);
        jobs_.erase(job->id);
      }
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
  std::string type_;
  std::unique_ptr<qt_context, decltype(&qt_free)> model_{nullptr, &qt_free};
  std::vector<std::string> speakers_;
  std::vector<std::string> languages_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> queued_;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
  // The last 16 voices (serve speaks up to 8 at once), at most six minutes of reference audio together: about 33 MiB of
  // host memory, nearly all of it the PCM key (96 KB per second of reference).
  vc::qwen_native::ReferenceCache<qt_voice_ref> references_{16, kSampleRate * 360};
  // A/B switch only: restores the old buffered path (one-shot chunked decode that re-decodes the reference codes).
  // Only Base has an ICL reference to restore. CustomVoice and VoiceDesign keep the one-shot decode: with two
  // concurrent requests the batched stream codec took ~1.05 s per request on iPhone 17 Pro (vs ~0.1 s one-shot).
  const bool offline_decode_ = type_ != "base" || std::getenv("MM_QWEN_BUFFERED_OFFLINE_DECODE") != nullptr;
};

class Plugin final : public vc::ModelPlugin {
 public:
  Plugin(const char* name, const char* type) : name_(name), type_(type) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT; }
  bool supports_metal() const override { return true; }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const auto device = ctx.device_kind;
    if (device != MM_DEVICE_CPU && device != MM_DEVICE_CUDA && device != MM_DEVICE_HIP &&
        device != MM_DEVICE_METAL)
      return Status::Error(MM_ERR_NO_BACKEND, "Select CPU, CUDA, ROCm or Metal for native Qwen3-TTS.", "device_kind");
    if (!ctx.desc->pack || !*ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "Qwen TTS requires the talker checkpoint");
    try { *out = std::make_unique<Instance>(ctx, type_); }
    catch (const std::exception& error) { return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack"); }
    return Status::Ok();
  }

 private:
  const char* name_;
  const char* type_;
};
}

MM_DECLARE_PLUGINS(qwen_native) {
  static Plugin models[] = {{"qwen3-tts-base-native", "base"}, {"qwen3-tts-custom-native", "custom_voice"},
                            {"qwen3-tts-design-native", "voice_design"}};
  for (auto& model : models) registry.add(&model);
}
