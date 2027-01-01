#include <algorithm>
#include <cmath>
#if defined(__ANDROID__) || defined(MM_QWEN_ROCM)
#include <chrono>
#endif
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#if defined(MM_SHERPA_SPEECH_CPP)
#include <unordered_set>
#endif

#if defined(MM_SHERPA_SPEECH_CPP)
#include <speech.h>
#if defined(SPEECH_HAS_BUFFERED_TDT)
#define MM_PARAKEET_STREAM 1
#endif
#endif

#if defined(MM_NEMO_ROCM)
#include <nemo_speech/asr.h>
#endif
#if defined(MM_QWEN_ROCM)
extern "C" {
#include <qwen_asr.h>
}
#if defined(QWEN_LIVE_ASR_CANCELLATION)
#define MM_QWEN_ROCM_LIVE 1
#endif
#endif

#include "../../core/src/registry/json_lite.h"
#include "vc/gguf_fallback.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/openmp_team.h"
#include "vc/registry.h"
#include "missed_speech.h"

namespace {
namespace fs = std::filesystem;
using vc::Status;
constexpr int kSampleRate = 16000;
constexpr size_t kMaxSamples = 60 * kSampleRate;
// Seconds of silence before and after a recording, in the order in which they find the most missed speech.
constexpr std::pair<double, double> kSilences[] = {{0.25, 0.5}, {0.1, 0.25}};


// Silence that was put before a recording is taken out of the times.
struct Recording {
  double silence = 0;  // seconds
  double length = double(kMaxSamples) / kSampleRate + 1;
  double at(double seconds) const { return std::clamp(seconds - silence, 0.0, length); }
};

struct TimedWord {
  std::string text;
  int64_t start;
  int64_t end;
  int32_t first_token;
  int32_t last_token;
};


#if defined(MM_QWEN_ROCM)
using NativeQwen = std::unique_ptr<qwen_ctx_t, decltype(&qwen_free)>;

NativeQwen open_native_qwen(const vc::LoadContext& ctx, bool enabled) {
  NativeQwen native(enabled ? qwen_load(ctx.desc->pack) : nullptr, qwen_free);
  if (enabled && (!native || !native->rocm))
    throw std::runtime_error("native Qwen3-ASR could not initialize the ROCm model");
  return native;
}
#endif

#if defined(MM_QWEN_ROCM_LIVE)
class LiveQwenAudio {
 public:
  LiveQwenAudio() {
    if (pthread_mutex_init(&input.mutex, nullptr) != 0) throw std::runtime_error("could not initialize live ASR mutex");
    if (pthread_cond_init(&input.cond, nullptr) != 0) {
      pthread_mutex_destroy(&input.mutex);
      throw std::runtime_error("could not initialize live ASR condition");
    }
  }

  ~LiveQwenAudio() {
    pthread_cond_destroy(&input.cond);
    pthread_mutex_destroy(&input.mutex);
  }

  Status feed(const void* pcm, size_t bytes) {
    if (bytes % sizeof(float) || (!pcm && bytes))
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected complete float32 samples", "audio");
    pthread_mutex_lock(&input.mutex);
    const std::unique_ptr<pthread_mutex_t, decltype(&pthread_mutex_unlock)> unlock(&input.mutex, pthread_mutex_unlock);
    if (input.eof) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already closed", "audio");
    const size_t count = bytes / sizeof(float);
    const size_t unread = static_cast<size_t>(input.n_samples);
    if (count > kMaxSamples - static_cast<size_t>(input.sample_offset) - unread)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum stream duration is 60 seconds", "audio");
    if (count == 0) return Status::Ok();
    // The SDK resets n_samples after copying its unread samples. Keep only that prefix when adding a chunk.
    samples_.resize(unread + count);
    input.samples = samples_.data();
    input.capacity = static_cast<int64_t>(samples_.size());
    std::memcpy(samples_.data() + unread, pcm, bytes);
    for (size_t index = unread; index < samples_.size(); ++index) {
      if (!std::isfinite(samples_[index])) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite audio sample", "audio");
    }
    input.n_samples = static_cast<int64_t>(samples_.size());
    pthread_cond_signal(&input.cond);
    return Status::Ok();
  }

  Status finish(bool discard = false) {
    if (discard) {
      qwen_live_audio_cancel(&input);
      return Status::Ok();
    }
    pthread_mutex_lock(&input.mutex);
    const std::unique_ptr<pthread_mutex_t, decltype(&pthread_mutex_unlock)> unlock(&input.mutex, pthread_mutex_unlock);
    if (input.eof) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already closed", "audio");
    input.eof = 1;
    pthread_cond_signal(&input.cond);
    return Status::Ok();
  }

  qwen_live_audio_t input{};

 private:
  std::vector<float> samples_;
};

// The decoder can emit a UTF-8 scalar across more than one token. Keep only the unfinished tail.
size_t complete_utf8_prefix(std::string_view text) {
  size_t offset = 0;
  while (offset < text.size()) {
    const auto lead = static_cast<unsigned char>(text[offset]);
    const size_t width = lead < 0x80 ? 1 : lead >= 0xc2 && lead <= 0xdf ? 2 :
        lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
    if (width == 0) throw std::runtime_error("invalid UTF-8 in live Qwen3-ASR output");
    if (width > text.size() - offset) break;
    for (size_t index = 1; index < width; ++index) {
      const auto byte = static_cast<unsigned char>(text[offset + index]);
      if (byte < 0x80 || byte > 0xbf ||
          (index == 1 && ((lead == 0xe0 && byte < 0xa0) || (lead == 0xed && byte > 0x9f) ||
                          (lead == 0xf0 && byte < 0x90) || (lead == 0xf4 && byte > 0x8f))))
        throw std::runtime_error("invalid UTF-8 in live Qwen3-ASR output");
    }
    offset += width;
  }
  return offset;
}
#endif

#if defined(MM_NEMO_ROCM)
using NativeNeMo = std::unique_ptr<nemo_speech_asr_recognizer, decltype(&nemo_speech_asr_destroy)>;
using NeMoResult = std::unique_ptr<nemo_speech_asr_result, decltype(&nemo_speech_asr_result_destroy)>;

NativeNeMo open_native_nemo(const vc::LoadContext& ctx, bool enabled) {
  nemo_speech_asr_recognizer* handle = nullptr;
  if (!enabled) return NativeNeMo(handle, nemo_speech_asr_destroy);
  const nemo_speech_asr_backend_config backend{sizeof(backend), ctx.device};
  const nemo_speech_asr_model_config model{sizeof(model), ctx.desc->pack, nullptr};
  nemo_speech_asr_recognizer_config config{};
  config.size = sizeof(config);
  config.backend = &backend;
  config.model = &model;
  const auto status = nemo_speech_asr_create(&config, &handle);
  NativeNeMo recognizer(handle, nemo_speech_asr_destroy);
  if (status != NEMO_SPEECH_ASR_OK || !recognizer)
    throw std::runtime_error(std::string("NeMo Speech could not load Parakeet: ") + nemo_speech_asr_last_error());
  return recognizer;
}

std::vector<vc::EventRecord> nemo_parakeet_segments(const nemo_speech_asr_result* result, std::string_view transcript,
                                                    bool want_words, const Recording& recording) {
  if (transcript.empty()) return {};
  const size_t count = nemo_speech_asr_result_word_count(result, 0);
  if (!count) throw std::runtime_error("NeMo Parakeet returned no word timings");
  vc::EventRecord segment;
  segment.text = transcript;
  const auto at = [&](int32_t ms) { return std::llround(recording.at(ms / 1000.0) * 1000); };
  segment.t0_ms = at(nemo_speech_asr_result_word_start_time(result, 0, 0));
  segment.t1_ms = 0;
  std::string words = "[";
  for (size_t index = 0; index < count; ++index) {
    const char* word = nemo_speech_asr_result_word_text(result, 0, index);
    const int64_t start = at(nemo_speech_asr_result_word_start_time(result, 0, index));
    const int64_t end = at(nemo_speech_asr_result_word_end_time(result, 0, index));
    if (!word || !*word || start < 0 || end < start || end > (kMaxSamples / kSampleRate + 1) * 1000)
      throw std::runtime_error("NeMo Parakeet returned invalid word timings");
    if (end > segment.t1_ms) segment.t1_ms = end;
    if (want_words) {
      if (index) words += ',';
      words += "{\"word\":" + vc::json::quote(word) + ",\"start\":" + std::to_string(start / 1000.0) +
               ",\"end\":" + std::to_string(end / 1000.0) + '}';
    }
  }
  if (want_words) segment.fields_json = "{\"words\":" + words + "]}";
  std::vector<vc::EventRecord> segments;
  segments.push_back(std::move(segment));
  return segments;
}
#endif

enum class Runtime { Sherpa, SpeechCpp, QwenRocm, NeMoRocm };

struct Options {
  int32_t threads;
  Runtime runtime;
  std::string weights;
  bool decode_on_cpu;
  bool warmup;  // speech.cpp: run a recognition before the model is ready
#if defined(__ANDROID__)
  int speech_cpp_group_window_ms = 0;
#endif
};

Options read_options(const vc::LoadContext& ctx, [[maybe_unused]] bool qwen) {
  vc::json::Value options;
  std::string error;
  if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object())
    throw std::invalid_argument("expected a JSON object in options");
  const double threads = options.number_or("threads", 2);
  if (threads < 1 || threads > 128 || threads != std::floor(threads))
    throw std::invalid_argument("threads must be an integer between 1 and 128");
  const auto selected = options.string_or("runtime", "speech_cpp");
  static const std::unordered_map<std::string_view, Runtime> runtimes{
      {"sherpa", Runtime::Sherpa}, {"speech_cpp", Runtime::SpeechCpp},
      {"antirez-rocm", Runtime::QwenRocm}, {"nemo-rocm", Runtime::NeMoRocm}};
  const auto runtime = runtimes.find(selected);
  if (runtime == runtimes.end()) throw std::invalid_argument("unknown ASR runtime");
  if (const auto* decode = options.get("decode_on_cpu"); decode && !decode->is_bool())
    throw std::invalid_argument("decode_on_cpu must be a boolean");
  auto chosen = runtime->second;
  if (chosen == Runtime::NeMoRocm) {
    // NeMo-Speech reads F32, F16 and Q8_0 tensors; any other type (BF16, Q4_K, ...) goes through the speech.cpp graph route.
    for (const uint32_t type : vc::gguf_tensor_types(ctx.desc->pack)) {
      if (type == 0 || type == 1 || type == 8) continue;
      std::fprintf(stderr, "{\"event\":\"route_fallback\",\"model\":\"parakeet\",\"detail\":\"GGUF holds ggml type %u that "
                           "the nemo-rocm runtime does not read; using the speech.cpp graph route\"}\n", type);
      chosen = Runtime::SpeechCpp;
      break;
    }
  }
  // A GPU compiles its kernels in the warm-up. On a CPU it only delays Qwen3-ASR; Parakeet's first request is faster with it.
  Options result{static_cast<int32_t>(threads), chosen, options.string_or("weights", ""), options.bool_or("decode_on_cpu", true),
                 options.bool_or("warmup", !qwen || ctx.device_kind != MM_DEVICE_CPU)};
#if defined(__ANDROID__) && defined(MM_SHERPA_SPEECH_CPP)
  if (!qwen && chosen == Runtime::SpeechCpp && ctx.device_kind == MM_DEVICE_CPU) {
    const auto* enabled = options.get("group_arrivals");
    if (enabled && !enabled->is_bool())
      throw std::invalid_argument("group_arrivals must be a boolean");
    const auto* window = options.get("group_window_ms");
    if (window && (!window->is_number() || (window->num != 1 && window->num != 4)))
      throw std::invalid_argument("group_window_ms must be 1 or 4");
    if (enabled && enabled->b)
      result.speech_cpp_group_window_ms = window ? static_cast<int>(window->num) : 1;
  }
#endif
  return result;
}


#if defined(MM_SHERPA_SPEECH_CPP)
using SpeechModel = std::unique_ptr<speech_model, decltype(&speech_model_free)>;
using SpeechInfo = std::unique_ptr<speech_model_info, decltype(&speech_model_info_free)>;
using SpeechRequest = std::unique_ptr<speech_request, decltype(&speech_request_free)>;
using SpeechLoad = std::unique_ptr<speech_load_params, decltype(&speech_load_params_free)>;

void check_speech(speech_status status) {
  if (status == SPEECH_OK) return;
  const char* error = speech_last_error();
  if (!error || !*error) error = speech_status_name(status);
  throw std::runtime_error(error ? error : "speech.cpp ASR failed");
}

std::vector<vc::EventRecord> speech_parakeet_segments(const speech_result* result, bool want_words,
                                                      const Recording& recording = {}) {
  if (const char* reason = speech_result_untimed(result); reason && *reason)
    throw std::runtime_error(reason);
  auto check_time = [&](double& start, double& end) {
    if (!std::isfinite(start) || !std::isfinite(end) || start < 0 || end < start ||
        end > kMaxSamples / kSampleRate + 2)
      throw std::runtime_error("Parakeet TDT returned invalid timings");
    start = recording.at(start);
    end = recording.at(end);
  };
  constexpr std::string_view spaces = " \t\r\n";
  std::vector<vc::EventRecord> segments;
  const size_t segment_count = speech_result_segment_count(result);
  const size_t token_count = speech_result_token_count(result);
  size_t token_index = 0;
  segments.reserve(segment_count);
  for (size_t index = 0; index < segment_count; ++index) {
    const char* text = nullptr;
    double start = 0, end = 0;
    check_speech(speech_result_segment(result, index, &start, &end, &text));
    check_time(start, end);
    if (!text) throw std::runtime_error("Parakeet TDT returned a missing segment");
    vc::EventRecord segment;
    segment.segment_index = static_cast<int32_t>(index);
    segment.t0_ms = std::llround(start * 1000);
    segment.t1_ms = std::llround(end * 1000);
    segment.text = text;
    if (want_words) {
      std::string words = "[", tokens = "[", word;
      double word_start = 0, word_end = 0;
      auto finish_word = [&] {
        if (word.empty()) return;
        if (words.size() > 1) words += ',';
        words += "{\"word\":" + vc::json::quote(word) + ",\"start\":" + std::to_string(word_start) +
                 ",\"end\":" + std::to_string(word_end) + '}';
        word.clear();
      };
      std::string_view remaining(segment.text);
      while (!remaining.empty() && token_index < token_count) {
        const char* piece = nullptr;
        check_speech(speech_result_token(result, token_index++, &start, &end, &piece));
        check_time(start, end);
        if (!piece || !remaining.starts_with(piece))
          throw std::runtime_error("Parakeet TDT tokens do not reconstruct the segment");
        std::string_view token(piece);
        remaining.remove_prefix(token.size());
        if (tokens.size() > 1) tokens += ',';
        tokens += "{\"token\":" + vc::json::quote(token) + ",\"start\":" + std::to_string(start) +
                  ",\"end\":" + std::to_string(end) + '}';
        while (!token.empty()) {
          const size_t boundary = token.find_first_of(spaces);
          if (boundary != 0) {
            if (word.empty()) word_start = start;
            word_end = end;
            word.append(token.substr(0, boundary));
          }
          if (boundary == std::string_view::npos) break;
          finish_word();
          token.remove_prefix(boundary + 1);
        }
      }
      if (!remaining.empty()) throw std::runtime_error("Parakeet TDT returned incomplete token timings");
      finish_word();
      segment.fields_json = "{\"words\":" + words + "],\"tokens\":" + tokens + "]}";
    }
    segments.push_back(std::move(segment));
  }
  return segments;
}

SpeechModel open_speech(const vc::LoadContext& ctx, bool qwen, int32_t threads, bool warmup,
                        std::unordered_set<std::string>& languages, bool& supports_prompt) {
  const char* prefix = ctx.device_kind == MM_DEVICE_METAL ? "MTL" : ctx.device_kind == MM_DEVICE_HIP ? "ROCm" : "CUDA";
  const std::string device = ctx.device_kind == MM_DEVICE_CPU ? "CPU" : prefix + std::to_string(ctx.device);
  const char* repository = nullptr;
  const char* revision = nullptr;
  speech_model_info* raw_info = nullptr;
  check_speech(speech_model_info_open(ctx.desc->pack, &raw_info));
  SpeechInfo info(raw_info, speech_model_info_free);
  check_speech(speech_model_info_source(info.get(), &repository, &revision));
  const std::string_view expected = qwen ? "https://huggingface.co/Qwen/Qwen3-ASR-0.6B" :
      "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3";
  if (!repository || repository != expected || speech_model_info_task(info.get()) != SPEECH_TASK_RECOGNITION)
    throw std::invalid_argument("the speech.cpp pack does not match the requested ASR model");
  if (qwen && ctx.device_kind == MM_DEVICE_CUDA) {
    const char* precision = std::getenv("GGML_CUDA_MMQ_PREC");
    if (!precision || std::string_view(precision) != "q8")
      throw std::invalid_argument("speech.cpp v0.11.3 CUDA Qwen3-ASR requires GGML_CUDA_MMQ_PREC=q8");
  }
  speech_load_params* raw_params = nullptr;
  check_speech(speech_load_params_new(&raw_params));
  SpeechLoad params(raw_params, speech_load_params_free);
  check_speech(speech_load_params_set_device(params.get(), device.c_str()));
  check_speech(speech_load_params_set_threads(params.get(), threads));
  check_speech(speech_load_params_set_warmup(params.get(), warmup ? 1 : 0));
  speech_model* raw_model = nullptr;
  check_speech(speech_model_load(ctx.desc->pack, params.get(), &raw_model));
  SpeechModel model(raw_model, speech_model_free);
#if defined(__aarch64__)
  // The warm-up computed on this thread. Requests compute on the worker thread, with an OpenMP team of its own, and two
  // teams are more threads than CPUs. Parakeet only: Qwen3-ASR uses half the CPUs, and was slower without its team.
  // ARM64 only: an 8-core x86-64 machine gained 7 % idle and lost up to 11 % busy.
  if (!qwen && ctx.device_kind == MM_DEVICE_CPU) vc::platform::release_openmp_team();
#endif
  raw_info = nullptr;
  check_speech(speech_model_get_info(model.get(), &raw_info));
  info.reset(raw_info);
  const char* actual_device = speech_model_info_device(info.get());
  if (!actual_device || actual_device != device)
    throw std::runtime_error("speech.cpp did not select the configured device " + device);
  if (qwen) {
    supports_prompt = speech_model_info_takes(info.get(), SPEECH_OPT_PROMPT);
    for (std::size_t index = 0; index < speech_model_info_language_count(info.get()); ++index)
      languages.emplace(speech_model_info_language(info.get(), index));
  }
  return model;
}
#endif

#if defined(MM_PARAKEET_STREAM)
struct ParakeetStream {
  explicit ParakeetStream(int rate)
      // The resampling filter adds at most 9 ms of lookahead over the supported input rates.
      : next_batch(4 * rate + (rate == kSampleRate ? 0 : rate / 100)) {}

  std::vector<float> pending;
  size_t received = 0;
  size_t next_batch;
  bool queued = false;
  bool closed = false;
  int cancellation = MM_OK;
  std::unique_ptr<speech_recognition_stream, decltype(&speech_recognition_free)> recognizer{nullptr, speech_recognition_free};
  std::string published;
};
#endif

struct Job {
  uint64_t id;
  int64_t deadline;
  int rate;
  std::string language;
  std::vector<float> pcm;
  int32_t timestamps = MM_TIMESTAMPS_NONE;
  int cancellation = MM_OK;
  Recording recording{};
#if defined(MM_SHERPA_SPEECH_CPP) || defined(MM_QWEN_ROCM)
  std::string prompt{};
#endif
#if defined(MM_QWEN_ROCM_LIVE)
  std::unique_ptr<LiveQwenAudio> live{};
#endif
#if defined(MM_PARAKEET_STREAM)
  std::shared_ptr<ParakeetStream> parakeet{};
#endif
#if defined(__ANDROID__)
  std::chrono::steady_clock::time_point enqueued_at{};
#endif
};

class Instance final : public vc::ModelInstance {
 public:
  explicit Instance(const vc::LoadContext& ctx, bool qwen, const Options& options)
      : sink_(ctx.sink), qwen_(qwen), decode_on_cpu_(options.decode_on_cpu),
#if defined(__ANDROID__)
        group_arrivals_(!qwen && options.runtime == Runtime::Sherpa && ctx.device_kind == MM_DEVICE_CPU),
        speech_cpp_group_window_ms_(options.speech_cpp_group_window_ms),
#endif
#if defined(MM_SHERPA_SPEECH_CPP)
        speech_(options.runtime == Runtime::SpeechCpp
                    ? open_speech(ctx, qwen, options.threads, options.warmup, speech_languages_, speech_supports_prompt_)
                    : SpeechModel(nullptr, speech_model_free)),
#endif
#if defined(MM_QWEN_ROCM)
        native_qwen_(open_native_qwen(ctx, options.runtime == Runtime::QwenRocm)),
#endif
#if defined(MM_NEMO_ROCM)
        native_nemo_(open_native_nemo(ctx, options.runtime == Runtime::NeMoRocm)),
#endif
        worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR;
    if (has_parakeet_timestamps()) out->caps |= MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_WORD_TIMESTAMPS;
#if defined(MM_SHERPA_SPEECH_CPP)
    if (qwen_ && speech_) out->caps |= MM_CAP_LANGUAGE_DETECT;
    if (speech_) out->caps |= MM_CAP_AUDIO_STREAM_IN;
#endif
#if defined(MM_QWEN_ROCM_LIVE)
    if (native_qwen_) out->caps |= MM_CAP_AUDIO_STREAM_IN;
#endif
    out->sample_rate = kSampleRate;
    out->max_audio_s = kMaxSamples / kSampleRate;
  }
  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& request) override {
    return submit(handle, request, false);
  }

#if defined(MM_QWEN_ROCM_LIVE) || defined(MM_SHERPA_SPEECH_CPP)
  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& request) override {
    if (!streams_input()) return unsupported("ASR stream");
    return submit(handle, request, true);
  }

  Status asr_stream_feed(uint64_t id, const void* pcm, size_t bytes) override {
    if (!streams_input()) return unsupported("ASR stream");
    std::lock_guard lock(mutex_);
#if defined(MM_SHERPA_SPEECH_CPP)
    if (speech_) {
      auto stream = streams_.find(id);
      if (stream == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown ASR stream");
#if defined(MM_PARAKEET_STREAM)
      if (auto& live = stream->second.parakeet) {
        if (live->closed || live->cancellation != MM_OK)
          return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already closed", "audio");
        auto status = append_stream(live->pending, live->received, stream->second.rate, pcm, bytes);
        if (!status.ok()) return status;
        live->received += bytes / sizeof(float);
        queue_parakeet(stream->second);
        return Status::Ok();
      }
#endif
      return append_stream(stream->second.pcm, stream->second.pcm.size(), stream->second.rate, pcm, bytes);
    }
#endif
#if defined(MM_QWEN_ROCM_LIVE)
    auto* live = find_live(id);
    if (!live) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown ASR stream");
    return live->feed(pcm, bytes);
#else
    return Status::Error(MM_ERR_INVALID_HANDLE, "unknown ASR stream");
#endif
  }

  Status asr_stream_finalize(uint64_t id) override {
    if (!streams_input()) return unsupported("ASR stream");
    std::lock_guard lock(mutex_);
#if defined(MM_SHERPA_SPEECH_CPP)
    if (speech_) {
      auto stream = streams_.find(id);
      if (stream == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown ASR stream");
#if defined(MM_PARAKEET_STREAM)
      if (auto& live = stream->second.parakeet) {
        if (live->closed || live->cancellation != MM_OK)
          return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already closed", "audio");
        if (live->received == 0) return Status::Error(MM_ERR_INVALID_AUDIO, "the stream carried no audio", "audio");
        if (Status status = long_enough(live->received, stream->second.rate); !status.ok()) return status;
        live->closed = true;
        queue_parakeet(stream->second);
        return Status::Ok();
      }
#endif
      if (stream->second.pcm.empty())
        return Status::Error(MM_ERR_INVALID_AUDIO, "the stream carried no audio", "audio");
      if (Status status = long_enough(stream->second.pcm.size(), stream->second.rate); !status.ok()) return status;
      queue_.push_back(std::move(stream->second));
      streams_.erase(stream);
      ready_.notify_one();
      return Status::Ok();
    }
#endif
#if defined(MM_QWEN_ROCM_LIVE)
    auto* live = find_live(id);
    if (!live) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown ASR stream");
    return live->finish();
#else
    return Status::Error(MM_ERR_INVALID_HANDLE, "unknown ASR stream");
#endif
  }
#endif

 private:
  // Parakeet's library refuses under 20 ms, and its error reads as a server failure.
  Status long_enough(size_t samples, int rate) const {
    if (qwen_ || samples * 50 >= static_cast<size_t>(rate)) return Status::Ok();
    return Status::Error(MM_ERR_INVALID_AUDIO, "Parakeet needs at least 20 milliseconds of audio", "audio");
  }

  bool streams_input() const {
#if defined(MM_SHERPA_SPEECH_CPP)
    if (speech_) return true;
#endif
#if defined(MM_QWEN_ROCM_LIVE)
    if (native_qwen_) return true;
#endif
    return false;
  }

#if defined(MM_SHERPA_SPEECH_CPP)
  Status append_stream(std::vector<float>& pending, size_t received, int rate, const void* pcm, size_t bytes) {
    if (bytes % sizeof(float) || (!pcm && bytes))
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected complete float32 samples", "audio");
    const size_t count = bytes / sizeof(float);
    if (count > kMaxSamples * static_cast<size_t>(rate) / kSampleRate - received)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum stream duration is 60 seconds", "audio");
    const auto* samples = static_cast<const float*>(pcm);
    for (size_t index = 0; index < count; ++index)
      if (!std::isfinite(samples[index])) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite audio sample", "audio");
    if (count > 0) pending.insert(pending.end(), samples, samples + count);
    return Status::Ok();
  }
#endif

  bool has_parakeet_timestamps() const {
    if (qwen_) return false;
#if defined(MM_SHERPA_SPEECH_CPP)
    if (speech_) return true;
#endif
#if defined(MM_NEMO_ROCM)
    if (native_nemo_) return true;
#endif
    return false;
  }

  Status submit(const vc::RequestHandle& handle, const mm_asr_params& request, bool stream) {
    if (request.task != MM_ASR_TRANSCRIBE || request.temperature != 0 || request.beam_size > 1 || request.control_json)
      return unsupported("ASR options other than greedy transcription");
    const bool wants_prompt = request.prompt && *request.prompt;
    bool supports_prompt = false;
#if defined(MM_SHERPA_SPEECH_CPP)
    supports_prompt = speech_supports_prompt_;
#endif
#if defined(MM_QWEN_ROCM)
    supports_prompt = supports_prompt || native_qwen_ != nullptr;
#endif
    if (wants_prompt && !supports_prompt) return unsupported("initial prompt");
    if (request.timestamps != MM_TIMESTAMPS_NONE &&
        (!has_parakeet_timestamps() ||
         (request.timestamps != MM_TIMESTAMPS_SEGMENT && request.timestamps != MM_TIMESTAMPS_WORD)))
      return unsupported("requested timestamp granularity");
    if (request.input != MM_AUDIO_IN_PCM_F32)
      return unsupported("audio input other than mono float32 PCM");
    if (request.sample_rate < 8000 || request.sample_rate > 48000 ||
        (!stream && (!request.audio || !request.audio_len || request.audio_len % sizeof(float))))
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected mono float32 PCM at 8–48 kHz", "audio");
    const size_t samples = stream ? 0 : request.audio_len / sizeof(float);
    if (samples > kMaxSamples * request.sample_rate / kSampleRate)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum duration is 60 seconds", "audio");
    if (!stream)
      if (Status status = long_enough(samples, request.sample_rate); !status.ok()) return status;
#if defined(MM_QWEN_ROCM)
    if (native_qwen_ && request.sample_rate != kSampleRate)
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "native Qwen3-ASR expects 16 kHz PCM", "audio");
#endif
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    Job job{handle.id, request.deadline_ns, request.sample_rate, {}, std::vector<float>(samples)};
    job.timestamps = request.timestamps;
#if defined(MM_SHERPA_SPEECH_CPP) || defined(MM_QWEN_ROCM)
    if (wants_prompt) job.prompt = request.prompt;
#endif
    if (qwen_ && request.language && *request.language) {
      static const std::unordered_map<std::string_view, const char*> names{
          {"ar", "Arabic"}, {"ca", "Catalan"}, {"cs", "Czech"}, {"da", "Danish"}, {"de", "German"},
          {"el", "Greek"}, {"en", "English"}, {"es", "Spanish"}, {"fa", "Persian"}, {"fi", "Finnish"},
          {"fr", "French"}, {"hi", "Hindi"}, {"hu", "Hungarian"}, {"id", "Indonesian"}, {"it", "Italian"},
          {"ja", "Japanese"}, {"ko", "Korean"}, {"mk", "Macedonian"}, {"ms", "Malay"}, {"nl", "Dutch"},
          {"pl", "Polish"}, {"pt", "Portuguese"}, {"ro", "Romanian"}, {"ru", "Russian"}, {"sv", "Swedish"},
          {"th", "Thai"}, {"tr", "Turkish"}, {"vi", "Vietnamese"}, {"yue", "Cantonese"}, {"zh", "Chinese"}};
#if defined(MM_SHERPA_SPEECH_CPP)
      if (speech_) {
        const std::string_view language = request.language;
        if (language != "auto" && !speech_languages_.contains(request.language))
          return Status::Error(MM_ERR_INVALID_LANGUAGE, "unknown Qwen3-ASR language", "language");
        if (language != "auto") job.language = request.language;
      } else
#endif
      {
        auto match = names.find(request.language);
        if (match == names.end()) return Status::Error(MM_ERR_INVALID_LANGUAGE, "unknown Qwen3-ASR language", "language");
        job.language = match->second;
      }
    }
#if defined(MM_SHERPA_SPEECH_CPP)
    if (stream && speech_) {
#if defined(MM_PARAKEET_STREAM)
      if (!qwen_) job.parakeet = std::make_shared<ParakeetStream>(job.rate);
#endif
      streams_.emplace(job.id, std::move(job));
      return Status::Ok();
    }
#endif
#if defined(MM_QWEN_ROCM_LIVE)
    if (stream) job.live = std::make_unique<LiveQwenAudio>();
#endif
    if (!stream) {
      std::memcpy(job.pcm.data(), request.audio, request.audio_len);
      for (float sample : job.pcm) {
        if (!std::isfinite(sample)) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite audio sample", "audio");
      }
    }
#if defined(__ANDROID__)
    if (group_arrivals_ || (speech_cpp_group_window_ms_ && !stream && job.deadline == 0))
      job.enqueued_at = std::chrono::steady_clock::now();
#endif
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

 public:
  Status cancel(uint64_t id, int32_t reason) override {
    const int status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::unique_lock lock(mutex_);
    if (active_ && active_->id == id) {
      cancel_active(status);
      return Status::Ok();
    }
#if defined(SPEECH_HAS_TRANSCRIBE_QUEUE)
    for (auto& [request, running] : running_) {
      if (running.job.id != id) continue;
      running.job.cancellation = status;
      speech_request_cancel(request);
      return Status::Ok();
    }
#endif
#if defined(MM_SHERPA_SPEECH_CPP)
#if defined(MM_PARAKEET_STREAM)
    if (auto stream = streams_.find(id); stream != streams_.end() && stream->second.parakeet) {
      stream->second.parakeet->cancellation = status;
      queue_parakeet(stream->second);
      return Status::Ok();
    }
#endif
    if (streams_.erase(id)) {
      lock.unlock();
      publish_done(id, Status::Error(status, "transcription cancelled"));
      return Status::Ok();
    }
#endif
    for (auto it = queue_.begin(); it != queue_.end(); ++it) {
      if (it->id != id) continue;
#if defined(MM_QWEN_ROCM_LIVE)
      if (it->live) {
        queue_.erase(it);
        lock.unlock();
        publish_done(id, Status::Error(status, "transcription cancelled"));
        return Status::Ok();
      }
#endif
      it->cancellation = status;
      break;
    }
    return Status::Ok();
  }
  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      if (active_) cancel_active(MM_ERR_CANCELLED);
#if defined(SPEECH_HAS_TRANSCRIBE_QUEUE)
      for (auto& [request, running] : running_) {
        running.job.cancellation = MM_ERR_CANCELLED;
        speech_request_cancel(request);
      }
#endif
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
#if defined(MM_SHERPA_SPEECH_CPP)
      for (auto& stream : streams_) {
#if defined(MM_PARAKEET_STREAM)
        if (auto& live = stream.second.parakeet) {
          live->cancellation = MM_ERR_CANCELLED;
          queue_parakeet(stream.second);
          continue;
        }
#endif
        stream.second.cancellation = MM_ERR_CANCELLED;
        queue_.push_back(std::move(stream.second));  // the worker publishes their cancelled DONE
      }
      streams_.clear();
#endif
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
#if defined(MM_PARAKEET_STREAM)
  // The model worker processes one available window, so an idle stream does not hold up other requests.
  void queue_parakeet(const Job& stream) {
    auto& live = *stream.parakeet;
    if (live.queued || (!live.closed && live.cancellation == MM_OK && live.pending.size() < live.next_batch)) return;
    Job next{stream.id, stream.deadline, stream.rate, {}, {}};
    next.timestamps = stream.timestamps;
    next.parakeet = stream.parakeet;
    queue_.push_back(std::move(next));
    live.queued = true;
    ready_.notify_one();
  }

  void run_parakeet(Job& job) {
    auto& stream = *job.parakeet;
    Status status;
    bool end = false;
    const auto check_cancelled = [&] {
      if (stream.cancellation != MM_OK) return Status::Error(stream.cancellation, "transcription cancelled");
      if (job.deadline > 0 && vc::monotonic_ns() >= job.deadline)
        return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
      return Status::Ok();
    };
    {
      std::lock_guard lock(mutex_);
      status = check_cancelled();
      if (status.ok()) {
        const size_t take = std::min(stream.pending.size(), stream.next_batch);
        end = stream.closed && take == stream.pending.size();
        job.pcm.assign(stream.pending.begin(), stream.pending.begin() + take);
        stream.pending.erase(stream.pending.begin(), stream.pending.begin() + take);
        stream.next_batch = 2 * job.rate;
      }
    }

    std::vector<vc::EventRecord> segments;
    vc::EventRecord text;
    if (status.ok()) {
      try {
        if (!stream.recognizer) {
          speech_request* raw_request = nullptr;
          check_speech(speech_request_new(speech_.get(), &raw_request));
          SpeechRequest request(raw_request, speech_request_free);
          if (!decode_on_cpu_) check_speech(speech_request_set_bool(request.get(), SPEECH_OPT_DECODE_ON_CPU, 0));
          if (job.timestamps != MM_TIMESTAMPS_NONE)
            check_speech(speech_request_set_bool(request.get(), SPEECH_OPT_TIMESTAMPS, 1));
          speech_recognition_stream* raw_stream = nullptr;
          check_speech(speech_recognition_start(request.get(), job.rate, &raw_stream));
          stream.recognizer.reset(raw_stream);
        }
        if (!job.pcm.empty())
          check_speech(speech_recognition_push(stream.recognizer.get(), job.pcm.data(), job.pcm.size()));
        if (end) check_speech(speech_recognition_end(stream.recognizer.get()));
        const speech_result* result = nullptr;
        check_speech(speech_recognition_result(stream.recognizer.get(), &result));
        const auto* transcript = speech_result_text(result);
        if (!transcript) throw std::runtime_error("speech.cpp returned no transcript");
        if (end) {
          text.text = transcript;
          if (job.timestamps != MM_TIMESTAMPS_NONE)
            segments = speech_parakeet_segments(result, job.timestamps == MM_TIMESTAMPS_WORD);
        } else {
          std::string_view current(transcript);
          if (!current.starts_with(stream.published)) throw std::runtime_error("Parakeet revised published tokens");
          text.text = current.substr(stream.published.size());
          stream.published = current;
        }
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }
    }

    {
      std::lock_guard lock(mutex_);
      if (auto cancelled = check_cancelled(); !cancelled.ok()) status = cancelled;
      if (end || !status.ok()) streams_.erase(job.id);
      else {
        stream.queued = false;
        if (auto waiting = streams_.find(job.id); waiting != streams_.end()) queue_parakeet(waiting->second);
      }
    }
    if (status.ok()) {
      if (segments.empty() && (end || !text.text.empty())) segments.push_back(std::move(text));
      for (auto& segment : segments) {
        segment.kind = MM_EVENT_TRANSCRIPT;
        segment.is_final = end;
        sink_->publish(job.id, std::move(segment));
      }
    }
    if (end || !status.ok()) publish_done(job.id, status);
  }
#endif

#if defined(MM_QWEN_ROCM_LIVE)
  LiveQwenAudio* find_live(uint64_t id) {
    if (active_ && active_->id == id) return active_->live.get();
    for (auto& job : queue_) if (job.id == id) return job.live.get();
    return nullptr;
  }

  std::string run_live_qwen(const Job& job) {
    std::jthread deadline;
    if (job.deadline > 0) {
      deadline = std::jthread([this, &job](std::stop_token stop) {
        std::unique_lock lock(mutex_);
        std::condition_variable_any wake;
        const auto remaining = std::chrono::nanoseconds(job.deadline - vc::monotonic_ns());
        wake.wait_for(lock, stop, remaining, [] { return false; });
        if (!stop.stop_requested() && job.cancellation == MM_OK) cancel_active(MM_ERR_DEADLINE_EXCEEDED);
      });
    }
    struct Tokens {
      Instance& instance;
      const Job& job;
      std::string pending{};
      std::exception_ptr failure{};
    } tokens{*this, job};
    qwen_set_token_callback(native_qwen_.get(), [](const char* piece, void* context) {
      auto& stream = *static_cast<Tokens*>(context);
      if (stream.failure) return;
      try {
        std::lock_guard lock(stream.instance.mutex_);
        if (stream.job.cancellation != MM_OK) return;
        stream.pending += piece;
        size_t bytes = complete_utf8_prefix(stream.pending);
        if (bytes == 0) return;
        vc::EventRecord event;
        event.kind = MM_EVENT_TRANSCRIPT;
        event.text = stream.pending.substr(0, bytes);
        stream.pending.erase(0, bytes);
        stream.instance.sink_->publish(stream.job.id, std::move(event));
      } catch (...) {
        stream.failure = std::current_exception();
        stream.job.live->finish(true);
      }
    }, &tokens);
    // Match the upstream CLI's live default and preserve buffered decoding settings.
    const int previous_conditioning = native_qwen_->past_text_conditioning;
    native_qwen_->past_text_conditioning = 1;
    std::unique_ptr<char, decltype(&std::free)> result(
        qwen_transcribe_stream_live(native_qwen_.get(), &job.live->input), std::free);
    native_qwen_->past_text_conditioning = previous_conditioning;
    qwen_set_token_callback(native_qwen_.get(), nullptr, nullptr);
    if (tokens.failure) std::rethrow_exception(tokens.failure);
    if (!tokens.pending.empty()) throw std::runtime_error("truncated UTF-8 in live Qwen3-ASR output");
    if (!result) throw std::runtime_error("native Qwen3-ASR returned no live transcript");
    return result.get();
  }
#endif

  void cancel_active(int status) {
    active_->cancellation = status;
#if defined(MM_QWEN_ROCM_LIVE)
    if (active_->live) active_->live->finish(true);
#endif
#if defined(MM_SHERPA_SPEECH_CPP)
    if (active_speech_) speech_request_cancel(active_speech_);
#endif
  }

#if defined(MM_SHERPA_SPEECH_CPP)
  SpeechRequest speech_request_of(const Job& job) const {
    speech_request* raw_request = nullptr;
    check_speech(speech_request_new(speech_.get(), &raw_request));
    SpeechRequest request(raw_request, speech_request_free);
    check_speech(speech_request_set_audio(request.get(), job.pcm.data(), job.pcm.size(), job.rate));
    if (!decode_on_cpu_) check_speech(speech_request_set_bool(request.get(), SPEECH_OPT_DECODE_ON_CPU, 0));
    if (!qwen_) check_speech(speech_request_set_bool(request.get(), SPEECH_OPT_TIMESTAMPS, 1));
    if (!job.language.empty())
      check_speech(speech_request_set_string(request.get(), SPEECH_OPT_LANGUAGE, job.language.c_str()));
    if (!job.prompt.empty())
      check_speech(speech_request_set_string(request.get(), SPEECH_OPT_PROMPT, job.prompt.c_str()));
    return request;
  }

  // The transcript of a request that has run, with its segments, language fields and the times of its words.
  std::string text_of(const Job& job, const speech_request* request, std::vector<vc::EventRecord>& segments,
                      std::string& fields, Moments& words) const {
    const speech_result* result = speech_request_result(request);
    const char* text = result ? speech_result_text(result) : nullptr;
    if (!text) throw std::runtime_error("speech.cpp returned no transcript");
    if (job.timestamps != MM_TIMESTAMPS_NONE)
      segments = speech_parakeet_segments(result, job.timestamps == MM_TIMESTAMPS_WORD, job.recording);
    for (size_t i = 0; !qwen_ && i < speech_result_token_count(result); ++i) {
      const char* piece = nullptr;
      double start = 0, end = 0;
      check_speech(speech_result_token(result, i, &start, &end, &piece));
      words.emplace_back(job.recording.at(start), job.recording.at(end));
    }
    if (qwen_) fields = language_fields(result);
    return text;
  }

  static std::string language_fields(const speech_result* result) {
    std::string languages;
    std::string first_language;
    for (size_t i = 0; i < speech_result_language_count(result); ++i) {
      const char* language = speech_result_language(result, i);
      if (!language || !*language) continue;
      std::string quoted_language = vc::json::quote(language);
      if (first_language.empty()) first_language = quoted_language;
      if (!languages.empty()) languages += ',';
      languages += quoted_language;
    }
    if (first_language.empty()) return {};
    return "{\"language\":" + first_language + ",\"languages\":[" + languages + "]}";
  }
#endif

#if defined(SPEECH_HAS_TRANSCRIBE_QUEUE)
  struct Running {
    Job job;
    SpeechRequest request;
    int64_t began;
    vc::EventRecord transcript{};
    std::vector<vc::EventRecord> segments{};
    Moments words{};
  };

  // The recordings that wait are decoded together, and those that arrive meanwhile join them.
  void run_queue() {
    const speech_status status = speech_transcribe_queue(
        speech_.get(), [](void* self, int) { return static_cast<Instance*>(self)->next_request(); },
        [](void* self, speech_request* request, speech_status done) { static_cast<Instance*>(self)->request_done(request, done); },
        this);
    for (speech_request* request : std::exchange(retries_, {})) {
      std::unique_lock lock(mutex_);
      auto node = running_.extract(request);
      Running& again = node.mapped();
      active_ = &again.job;
      lock.unlock();
      find_missed_speech(again.job, again.transcript.text, again.segments, again.words, vc::monotonic_ns() - again.began);
      lock.lock();
      active_ = nullptr;
      const int cancelled = again.job.cancellation;
      lock.unlock();
      finish(again.job, cancelled, Status::Ok(), std::move(again.transcript), std::move(again.segments));
    }
    if (status == SPEECH_OK) return;
    // It took nothing: the recordings stay queued and run one at a time from here on.
    batches_ = false;
    std::fprintf(stderr, "{\"event\":\"batch_off\",\"model\":\"%s\",\"detail\":%s}\n",
                 qwen_ ? "qwen3-asr" : "parakeet", vc::json::quote(speech_last_error()).c_str());
  }

  speech_request* next_request() {
    while (true) {
      Job job{};
      {
        std::lock_guard lock(mutex_);
        if (stopping_ || queue_.empty() || !retries_.empty()) return nullptr;
        job = std::move(queue_.front());
        queue_.pop_front();
        active_ = &job;  // cancel() and shutdown() reach it here until it joins running_
      }
      const uint64_t id = job.id;
      try {
        SpeechRequest request = speech_request_of(job);
        std::unique_lock lock(mutex_);
        active_ = nullptr;
        if (job.cancellation == MM_OK && !(job.deadline > 0 && vc::monotonic_ns() >= job.deadline)) {
          speech_request* raw = request.get();
          running_.emplace(raw, Running{std::move(job), std::move(request), vc::monotonic_ns()});
          return raw;
        }
        lock.unlock();
        finish(job, job.cancellation, Status::Ok(), {}, {});
      } catch (const std::exception& error) {
        {
          std::lock_guard lock(mutex_);
          active_ = nullptr;
        }
        publish_done(id, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what()));
      }
    }
  }

  void request_done(speech_request* request, speech_status done) {
    std::unique_lock lock(mutex_);
    auto found = running_.find(request);
    if (found == running_.end()) return;
    lock.unlock();  // only this thread changes running_
    Running& ran = found->second;
    Status status;
    if (done == SPEECH_OK) {
      try {
        ran.transcript.text = text_of(ran.job, request, ran.segments, ran.transcript.fields_json, ran.words);
        if (!qwen_ && missed_speech(ran.job.pcm, ran.job.rate, ran.words) > 1) {
          retries_.push_back(request);  // run_queue() tries it again once the model is free
          return;
        }
      } catch (const std::exception& error) {
        status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
      }
    } else if (done != SPEECH_CANCELLED) {
      status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, speech_last_error());
    }
    lock.lock();
    auto node = running_.extract(found);
    lock.unlock();
    Running& last = node.mapped();
    finish(last.job, last.job.cancellation, status, std::move(last.transcript), std::move(last.segments));
  }
#endif

  std::string transcribe(const Job& job, std::vector<vc::EventRecord>& segments, std::string& fields, Moments& words) {
#if defined(MM_SHERPA_SPEECH_CPP)
    if (speech_) {
      SpeechRequest request = speech_request_of(job);
      {
        std::lock_guard lock(mutex_);
        active_speech_ = request.get();
        if (job.cancellation != MM_OK) speech_request_cancel(active_speech_);
      }
      const speech_status status = speech_transcribe(request.get());
      {
        std::lock_guard lock(mutex_);
        active_speech_ = nullptr;
      }
      check_speech(status);
      return text_of(job, request.get(), segments, fields, words);
    }
#else
    (void)fields;
#endif
#if defined(MM_QWEN_ROCM)
    if (native_qwen_) {
      const char* language = job.language.empty() ? nullptr : job.language.c_str();
      if (qwen_set_force_language(native_qwen_.get(), language) != 0)
        throw std::runtime_error("native Qwen3-ASR refused the requested language");
      if (!job.prompt.empty() || native_qwen_->prompt) {
        const char* prompt = job.prompt.empty() ? nullptr : job.prompt.c_str();
        if (qwen_set_prompt(native_qwen_.get(), prompt) != 0)
          throw std::runtime_error("native Qwen3-ASR refused the initial prompt");
      }
#if defined(MM_QWEN_ROCM_LIVE)
      if (job.live) return run_live_qwen(job);
#endif
      std::unique_ptr<char, decltype(&std::free)> text(
          qwen_transcribe_audio(native_qwen_.get(), job.pcm.data(), static_cast<int>(job.pcm.size())), std::free);
      if (!text) throw std::runtime_error("native Qwen3-ASR returned no transcript");
      return text.get();
    }
#endif
#if defined(MM_NEMO_ROCM)
    if (native_nemo_) {
      auto options = nemo_speech_asr_recognition_options_default();
      options.enable_word_time_offsets = true;
      options.enable_automatic_punctuation = true;
      nemo_speech_asr_result* handle = nullptr;
      const auto status = nemo_speech_asr_recognize_f32(native_nemo_.get(), &options, job.pcm.data(),
                                                        job.pcm.size(), job.rate, &handle);
      NeMoResult result(handle, nemo_speech_asr_result_destroy);
      if (status != NEMO_SPEECH_ASR_OK || !result)
        throw std::runtime_error(std::string("NeMo Speech could not transcribe: ") + nemo_speech_asr_last_error());
      const char* text = nemo_speech_asr_result_transcript(result.get(), 0);
      if (!text) throw std::runtime_error("NeMo Speech returned no transcript");
      if (job.timestamps != MM_TIMESTAMPS_NONE)
        segments = nemo_parakeet_segments(result.get(), text, job.timestamps == MM_TIMESTAMPS_WORD, job.recording);
      for (size_t i = 0; i < nemo_speech_asr_result_word_count(result.get(), 0); ++i) {
        words.emplace_back(job.recording.at(nemo_speech_asr_result_word_start_time(result.get(), 0, i) / 1000.0),
                           job.recording.at(nemo_speech_asr_result_word_end_time(result.get(), 0, i) / 1000.0));
      }
      return text;
    }
#endif
    (void)job;
    (void)segments;
    (void)words;
    throw std::runtime_error("no ASR runtime for this request is enabled in this build");
  }

  // Tries a recording with a second or more of sound without words again, with silence around it, if the deadline leaves
  // time for a try twice as long as the first one, which `took` nanoseconds. A try that fails changes nothing.
  void find_missed_speech(Job& job, std::string& text, std::vector<vc::EventRecord>& segments, const Moments& words,
                          int64_t took) {
    double missed = missed_speech(job.pcm, job.rate, words);
    if (missed <= 1) return;
    const auto pcm = job.pcm;
    for (const auto& [before, after] : kSilences) {
      if (missed <= 1 || (job.deadline > 0 && vc::monotonic_ns() + 2 * took >= job.deadline)) return;
      {
        std::lock_guard lock(mutex_);
        if (job.cancellation) return;
      }
      job.recording = {before, double(pcm.size()) / job.rate};
      job.pcm.assign(size_t(before * job.rate), 0.0f);
      job.pcm.insert(job.pcm.end(), pcm.begin(), pcm.end());
      job.pcm.resize(job.pcm.size() + size_t(after * job.rate), 0.0f);
      std::vector<vc::EventRecord> found_segments;
      std::string fields;
      Moments found;
      std::string found_text;
      try {
        found_text = transcribe(job, found_segments, fields, found);
      } catch (const std::exception&) {
        return;
      }
      const double left = missed_speech(pcm, job.rate, found);
      if (left >= missed) continue;
      missed = left;
      text = std::move(found_text);
      segments = std::move(found_segments);
    }
  }

  void work() {
    while (true) {
      Job job{};
      int cancelled;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        auto next = queue_.begin();
#if defined(__ANDROID__)
        const auto eligible = [this](const Job& candidate) {
          return candidate.deadline == 0 && candidate.cancellation == MM_OK &&
                 (group_arrivals_ || candidate.enqueued_at != std::chrono::steady_clock::time_point{});
        };
        if (!stopping_ && eligible(*next)) {
          // Briefly group simultaneous arrivals to keep short clips out of a long clip's queue.
          const auto window = std::chrono::milliseconds(group_arrivals_ ? 1 : speech_cpp_group_window_ms_);
          const auto cutoff = next->enqueued_at + window;
          ready_.wait_until(lock, cutoff, [this] { return stopping_; });
          next = queue_.begin();
          if (!stopping_ && next->cancellation == MM_OK && (group_arrivals_ || eligible(*next))) {
            for (auto candidate = next + 1; candidate != queue_.end() && candidate->enqueued_at <= cutoff; ++candidate) {
              if (!eligible(*candidate)) break;
              if (uint64_t(candidate->pcm.size()) * next->rate < uint64_t(next->pcm.size()) * candidate->rate)
                next = candidate;
            }
          }
        }
#endif
        job = std::move(*next);
        queue_.erase(next);
#if defined(SPEECH_HAS_TRANSCRIBE_QUEUE)
        if (batches_ && speech_ && !queue_.empty() && !stopping_) {
          queue_.push_front(std::move(job));
          lock.unlock();
          run_queue();
          continue;
        }
#endif
#if defined(MM_PARAKEET_STREAM)
        if (job.parakeet) {
          lock.unlock();
          run_parakeet(job);
          continue;
        }
#endif
        active_ = &job;
        cancelled = job.cancellation;
      }
      const auto expired = [&] {
        return job.deadline > 0 && vc::monotonic_ns() >= job.deadline;
      };
      Status status;
      vc::EventRecord transcript;
      std::vector<vc::EventRecord> segments;
      if (!cancelled && !expired()) {
        try {
          Moments words;
          const int64_t began = vc::monotonic_ns();
          transcript.text = transcribe(job, segments, transcript.fields_json, words);
          if (!qwen_) find_missed_speech(job, transcript.text, segments, words, vc::monotonic_ns() - began);
        } catch (const std::exception& error) { status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what()); }
      }
      {
        std::lock_guard lock(mutex_);
        cancelled = job.cancellation;
        active_ = nullptr;
      }
      finish(job, cancelled, std::move(status), std::move(transcript), std::move(segments));
    }
  }

  void finish(const Job& job, int cancelled, Status status, vc::EventRecord transcript,
              std::vector<vc::EventRecord> segments) {
    if (cancelled) status = Status::Error(cancelled, "transcription cancelled");
    else if (job.deadline > 0 && vc::monotonic_ns() >= job.deadline)
      status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "transcription deadline exceeded");
    if (status.ok()) {
      if (segments.empty()) segments.push_back(std::move(transcript));
      for (auto& segment : segments) {
        segment.kind = MM_EVENT_TRANSCRIPT;
        segment.is_final = 1;
        sink_->publish(job.id, std::move(segment));
      }
    }
    publish_done(job.id, status);
  }

  void publish_done(uint64_t id, const Status& status) {
    vc::EventRecord done;
    done.kind = MM_EVENT_DONE;
    done.status = status.code;
    if (!status.ok()) {
      done.has_error = true;
      vc::fill_error(status, &done.error);
    }
    sink_->publish(id, std::move(done));
  }

  vc::EventSink* sink_;
  bool qwen_;
  bool decode_on_cpu_;
#if defined(__ANDROID__)
  bool group_arrivals_;
  int speech_cpp_group_window_ms_;
#endif
#if defined(MM_SHERPA_SPEECH_CPP)
  std::unordered_map<uint64_t, Job> streams_;
  std::unordered_set<std::string> speech_languages_;
  bool speech_supports_prompt_ = false;
  SpeechModel speech_;
  speech_request* active_speech_ = nullptr;
#if defined(SPEECH_HAS_TRANSCRIBE_QUEUE)
  std::unordered_map<speech_request*, Running> running_;
  std::vector<speech_request*> retries_;  // of running_, with a second or more of sound without words
#if defined(SPEECH_HAS_TDT_QUEUE) && !defined(MM_PARAKEET_STREAM)
  // shortcut: Parakeet has no batches in a build with its streams, whose audio run_queue() would have to skip
  bool batches_ = true;  // the worker's own; false once the library refuses
#else
  bool batches_ = qwen_;  // the worker's own; false once the library refuses
#endif
#endif
#endif
#if defined(MM_QWEN_ROCM)
  NativeQwen native_qwen_;
#endif
#if defined(MM_NEMO_ROCM)
  NativeNeMo native_nemo_;
#endif
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Job> queue_;
  Job* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  Plugin(const char* model_name, bool qwen) : name_(model_name), qwen_(qwen) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return MM_CAP_ASR; }
#if defined(__APPLE__) && defined(MM_SHERPA_SPEECH_CPP)
  bool supports_metal() const override { return true; }
#endif
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (!ctx.desc->pack || !*ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "model pack is required");
    Options options{};
    try { options = read_options(ctx, qwen_); }
    catch (const std::invalid_argument& error) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, error.what(), "options");
    }
    if (!options.decode_on_cpu && (options.runtime != Runtime::SpeechCpp || qwen_))
      return Status::Error(MM_ERR_UNSUPPORTED, "decode_on_cpu=false requires native Parakeet");
    if (options.runtime == Runtime::SpeechCpp) {
#if defined(MM_SHERPA_SPEECH_CPP)
      const bool supported = ctx.device_kind == MM_DEVICE_CPU || ctx.device_kind == MM_DEVICE_CUDA ||
                             ctx.device_kind == MM_DEVICE_METAL || ctx.device_kind == MM_DEVICE_HIP;
      if (!supported)
        return Status::Error(MM_ERR_UNSUPPORTED, "speech.cpp ASR does not support this model and device");
#else
      return Status::Error(MM_ERR_UNSUPPORTED, "speech.cpp ASR SDK support is disabled");
#endif
    } else if (options.runtime == Runtime::QwenRocm) {
#if defined(MM_QWEN_ROCM)
      if (!qwen_ || ctx.device_kind != MM_DEVICE_HIP || ctx.device != 0)
        return Status::Error(MM_ERR_UNSUPPORTED, "native Qwen3-ASR ROCm uses logical device 0");
      const char* setting = std::getenv("QWEN_ROCM_Q8");
      if (setting && std::strcmp(setting, "0") && std::strcmp(setting, "1"))
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "QWEN_ROCM_Q8 must be 0 or 1");
      const char* active = setting && *setting == '0' ? "fp16" : "q8";
      if (!options.weights.empty() && options.weights != active)
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "model weights disagree with QWEN_ROCM_Q8");
#else
      return Status::Error(MM_ERR_UNSUPPORTED, "native Qwen3-ASR ROCm SDK support is disabled");
#endif
    } else if (options.runtime == Runtime::NeMoRocm) {
#if defined(MM_NEMO_ROCM)
      if (qwen_ || ctx.device_kind != MM_DEVICE_HIP || ctx.device != 0)
        return Status::Error(MM_ERR_UNSUPPORTED, "native Parakeet ROCm uses logical device 0");
#else
      return Status::Error(MM_ERR_UNSUPPORTED, "native Parakeet ROCm SDK support is disabled");
#endif
    } else {
      return Status::Error(MM_ERR_UNSUPPORTED, "the sherpa-onnx runtime was removed; use the speech.cpp GGUF pack");
    }
    try { *out = std::make_unique<Instance>(ctx, qwen_, options); }
    catch (const std::exception& error) { return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack"); }
    return Status::Ok();
  }

 private:
  const char* name_;
  bool qwen_;
};
}  // namespace

MM_DECLARE_PLUGINS(sherpa) {
  static Plugin qwen("qwen3-asr", true);
  static Plugin parakeet("parakeet", false);
  registry.add(&qwen);
  registry.add(&parakeet);
}
