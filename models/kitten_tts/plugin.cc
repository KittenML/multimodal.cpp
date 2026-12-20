#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(MM_KITTEN_TEXT) || defined(MM_KITTEN_NATIVE)
#include <kitten_tts08.h>
#endif
#ifdef MM_KITTEN_TEXT
#include "legacy_espeak_helper.h"
#endif
#ifndef MM_KITTEN_NATIVE
#include <onnxruntime_cxx_api.h>
#endif

#include "../../core/src/registry/json_lite.h"
#include "vc/data_archive.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

namespace {
namespace fs = std::filesystem;
using vc::Status;
using vc::json::Value;
constexpr int kRate = 24000;
constexpr size_t kStyleSize = 256;
constexpr size_t kMaxTokens = 512;
#ifdef MM_KITTEN_TEXT
constexpr size_t kMaxTextBytes = 8192;
#endif

Value object(const std::string& input) {
  Value value;
  std::string error;
  if (!vc::json::parse(input, &value, &error) || !value.is_object())
    throw std::invalid_argument("expected a JSON object: " + error);
  return value;
}

Value read_object(const fs::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("could not open " + path.filename().string());
  return object(std::string(std::istreambuf_iterator<char>(stream), {}));
}

struct Voice {
  std::string name;
  double speed = 1.0;
  std::vector<float> styles;
};

struct Pack {
  explicit Pack(const fs::path& root) {
    const auto cfg = read_object(root / "kitten.json");
    if (cfg.number_or("version", 0) != 1) throw std::runtime_error("unsupported KittenTTS pack version");
    language = cfg.string_or("language", "en");
    tiny = cfg.bool_or("tiny", false);
    phonemizer = cfg.string_or("phonemizer", cfg.string_or("model", "") == "kitten-tts-2-mini" ? "v2" : "v1");
#ifdef MM_KITTEN_NATIVE
    const auto model = cfg.string_or("model", "");
    if (cfg.string_or("runtime", "") != "kitten_native" ||
        (tiny ?
        (model != "kitten-tts-2-mini" && model != "kitten-tts-2-nano" && model != "kitten-tts-2-pico")
              : model != "kitten-tts-mini-0.8") ||
        cfg.string_or("precision", "") != "fp32")
      throw std::runtime_error("Kitten native requires a Mini 0.8, Mini, Nano or Pico FP32 pack");
#endif
    const auto vocab = read_object(root / "vocab.json");
    for (const auto& item : vocab.obj) {
      if (!item.second.is_number() || item.second.num < 0 || item.second.num > 65535 ||
          std::floor(item.second.num) != item.second.num)
        throw std::runtime_error("invalid token ID in vocab.json");
      tokens.emplace(item.first, static_cast<int64_t>(item.second.num));
    }
    const auto* entries = cfg.get("voices");
    if (!entries || !entries->is_array() || entries->arr.empty()) throw std::runtime_error("pack has no voices");
    for (const auto& entry : entries->arr) {
      Voice voice;
      voice.name = entry.string_or("name", "");
      voice.speed = entry.number_or("speed", 1.0);
      const auto path = root / "voices" / (std::to_string(voices.size()) + ".f32");
      const auto size = fs::file_size(path);
      if (voice.name.empty() || !(voice.speed > 0 && voice.speed <= 4) || !size ||
          size % (kStyleSize * sizeof(float)) != 0 || size > kMaxTokens * kStyleSize * sizeof(float))
        throw std::runtime_error("invalid KittenTTS voice data");
      voice.styles.resize(size / sizeof(float));
      if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(voice.styles.data()), size))
        throw std::runtime_error("incomplete KittenTTS voice data");
      const uint64_t id = voices.size() + 1;
      add_name(voice.name, id);
      if (const auto* aliases = entry.get("aliases"); aliases && aliases->is_array())
        for (const auto& alias : aliases->arr) if (alias.is_string()) add_name(alias.str, id);
      voices.push_back(std::move(voice));
    }
  }

  static std::string lower(std::string name) {
    for (char& c : name) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return name;
  }
  void add_name(const std::string& name, uint64_t id) {
    auto [entry, inserted] = names.emplace(lower(name), id);
    if (!inserted && entry->second != id) throw std::runtime_error("duplicate KittenTTS voice alias");
  }
  std::vector<int64_t> tokenize(const std::string& phonemes) const {
    std::vector<int64_t> ids{0};
    for (size_t i = 0; i < phonemes.size();) {
      size_t end = i + 1;
      while (end < phonemes.size() && (static_cast<unsigned char>(phonemes[end]) & 0xc0) == 0x80) ++end;
      auto symbol = phonemes.substr(i, end - i);
      auto match = tokens.find(symbol);
      if (match == tokens.end() && tiny && (symbol == "(" || symbol == ")")) match = tokens.find(",");
      if (match != tokens.end()) ids.push_back(match->second);
      i = end;
    }
    if (ids.size() == 1 || ids.size() + 2 > kMaxTokens)
      throw std::invalid_argument("phoneme input must yield between 1 and 509 model tokens");
    ids.insert(ids.end(), {10, 0});
    return ids;
  }
  bool tiny = false;
  std::string language;
  std::string phonemizer;
  std::vector<Voice> voices;
  std::unordered_map<std::string, uint64_t> names;
  std::unordered_map<std::string, int64_t> tokens;
};

struct Chunk {
  std::vector<int64_t> ids;
  size_t style_row;
};

#ifdef MM_KITTEN_TEXT
class TextFrontend {
 public:
  TextFrontend(const Pack& pack, const fs::path& root, const fs::path& g2p_dir, const fs::path& data,
               bool legacy_native_parity, bool legacy_preserve_text_case, const std::string& legacy_espeak_helper,
               const std::string& legacy_espeak_data)
      : legacy_native_parity_(legacy_native_parity), legacy_preserve_text_case_(legacy_preserve_text_case) {
    if (pack.tiny) {
      const auto g2p = g2p_dir.string();
      const auto rules = data.string();
      kt08_tiny_frontend* frontend = nullptr;
      require(kt08_tiny_frontend_load(pack.phonemizer.c_str(), (root / "vocab.json").string().c_str(),
              pack.language == "en" ? g2p.c_str() : nullptr,
              pack.language == "en" ? nullptr : rules.c_str(), &frontend));
      tiny_.reset(frontend);
    } else if (!legacy_espeak_helper.empty()) {
      legacy_espeak_ = std::make_unique<mm_kitten::LegacyEspeakHelper>(legacy_espeak_helper, legacy_espeak_data);
    } else {
      kt08_phonemizer* frontend = nullptr;
      require(kt08_phonemizer_load((data / "en_rules").string().c_str(), (data / "en_list").string().c_str(),
                                  &frontend));
      legacy_.reset(frontend);
    }
  }

  template <class Stopped>
  std::vector<Chunk> chunks(const Pack& pack, const std::string& text, size_t style_rows, Stopped stopped) {
    std::unique_lock lock(mutex_, std::defer_lock);
    while (!lock.try_lock_for(std::chrono::milliseconds(5))) {
      if (stopped()) return {};
    }
    if (stopped()) return {};
    std::vector<Chunk> result;
    if (tiny_) {
      char* output = nullptr;
      require(kt08_tiny_text_to_phonemes(tiny_.get(), text.c_str(), pack.language.c_str(), &output));
      std::unique_ptr<char, decltype(&kt08_free)> phonemes(output, &kt08_free);
      for (const auto& line : lines(phonemes ? phonemes.get() : "")) {
        if (stopped()) return {};
        auto ids = pack.tokenize(line);
        const auto style = kt08_style_row_for_ids(ids.size(), style_rows);
        result.push_back({std::move(ids), style});
      }
    } else {
      const auto normalized = read_string([&](char* out, size_t capacity, size_t* size) {
        return legacy_text_chunks(text, out, capacity, size);
      });
      for (const auto& line : lines(normalized)) {
        if (stopped()) return {};
        std::string phonemes;
        if (legacy_espeak_) {
          auto output = legacy_espeak_->phonemize(line, stopped);
          if (!output) return {};
          phonemes = std::move(*output);
        } else {
          phonemes = read_string([&](char* out, size_t capacity, size_t* size) {
            return kt08_chunk_to_phonemes(legacy_.get(), line.c_str(), out, capacity, size);
          });
        }
        std::array<int32_t, kMaxTokens> ids{};
        size_t count = 0;
#ifdef KT08_LEGACY_NATIVE_PARITY_API
        if (legacy_native_parity_) {
          require(kt08_legacy_native_phonemes_to_ids(phonemes.c_str(), ids.data(), ids.size(), &count));
          if (count <= 2 || count > ids.size()) throw std::invalid_argument("KittenTTS text has no supported tokens");
          // The native Mini 0.8 source indexes its style by token count,
          // including the two pad tokens, rather than by text length.
          result.push_back({{ids.begin(), ids.begin() + count}, style_rows ? std::min(count, style_rows - 1) : 0});
          continue;
        }
#endif
        require(kt08_phonemes_to_ids(phonemes.c_str(), ids.data(), ids.size(), &count));
        if (count <= 3 || count > ids.size()) throw std::invalid_argument("KittenTTS text has no supported tokens");
        result.push_back({{ids.begin(), ids.begin() + count}, kt08_style_row_for_text(line.c_str(), style_rows)});
      }
    }
    return result;
  }

 private:
  static void require(kt08_status status) {
    if (status != KT08_OK) throw std::runtime_error(kt08_last_error());
  }

  template <class Read>
  static std::string read_string(Read&& read) {
    size_t size = 0;
    const auto status = read(nullptr, 0, &size);
    if (!size || (status != KT08_OK && status != KT08_ERR_ARGUMENT)) require(status);
    if (!size) throw std::runtime_error("KittenTTS frontend returned no text buffer");
    std::string text(size, '\0');
    require(read(text.data(), text.size(), &size));
    text.resize(size - 1);
    return text;
  }

  kt08_status legacy_text_chunks(const std::string& text, char* out, size_t capacity, size_t* size) const {
#ifdef KT08_LEGACY_TEXT_PRESERVE_CASE_API
    if (legacy_preserve_text_case_) return kt08_legacy_text_chunks_preserve_case(text.c_str(), out, capacity, size);
#endif
    return kt08_text_chunks(text.c_str(), out, capacity, size);
  }

  static std::vector<std::string> lines(std::string_view value) {
    std::vector<std::string> result;
    while (!value.empty()) {
      const auto end = value.find('\n');
      if (end != 0) result.emplace_back(value.substr(0, end));
      if (end == std::string_view::npos) break;
      value.remove_prefix(end + 1);
    }
    return result;
  }

  std::unique_ptr<kt08_tiny_frontend, decltype(&kt08_tiny_frontend_free)> tiny_{nullptr, &kt08_tiny_frontend_free};
  std::unique_ptr<kt08_phonemizer, decltype(&kt08_phonemizer_free)> legacy_{nullptr, &kt08_phonemizer_free};
  std::unique_ptr<mm_kitten::LegacyEspeakHelper> legacy_espeak_;
  bool legacy_native_parity_ = false;
  bool legacy_preserve_text_case_ = false;
  std::timed_mutex mutex_;
};
#endif

#ifdef MM_KITTEN_NATIVE
using NativeModel = std::unique_ptr<kt08_model, decltype(&kt08_model_free)>;

NativeModel open_native_model(const vc::LoadContext& ctx) {
  if (ctx.device_kind != MM_DEVICE_CPU)
    throw std::invalid_argument("Kitten native requires a CPU device");
  if (kt08_api_version() != KT08_API_VERSION)
    throw std::runtime_error("Kitten native SDK ABI does not match its headers");
  const auto config = object(ctx.options_json);
  if (config.number_or("workers", 1) != 1)
    throw std::invalid_argument("Kitten native supports one worker per loaded model");
  const double threads = config.number_or("threads", 2);
  if (!(threads >= 0 && threads <= 128 && std::floor(threads) == threads))
    throw std::invalid_argument("threads must be an integer between 0 and 128");
  kt08_options options;
  kt08_options_init(&options);
  options.threads = static_cast<int32_t>(threads);
  const fs::path root(vc::resolve_data_dir(ctx.desc->pack));
  kt08_model* handle = nullptr;
  const auto status = kt08_model_load((root / "arch.json").string().c_str(),
                                     (root / "weights.bin").string().c_str(), &options, &handle);
  NativeModel model(handle, &kt08_model_free);
  if (status != KT08_OK || !model) throw std::runtime_error(kt08_last_error());
  return model;
}
#else
Ort::Env& environment() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "multimodal-kitten");
  return env;
}

// Fails the load with the device's name when this runner's ONNX Runtime lacks the execution provider, instead of
// ONNX Runtime's own "not enabled in this build" text.
void require_provider(const char* provider, const char* device) {
  const auto available = Ort::GetAvailableProviders();
  if (std::find(available.begin(), available.end(), provider) == available.end())
    throw std::invalid_argument(std::string("this KittenTTS runner was built without ") + device +
                                " support (ONNX Runtime has no " + provider + "); use --device cpu");
}

Ort::Session open_session(const vc::LoadContext& ctx) {
  const auto config = object(ctx.options_json);
  const double threads = config.number_or("threads", 2);
  if (!(threads >= 0 && threads <= std::numeric_limits<int>::max() && std::floor(threads) == threads))
    throw std::invalid_argument("threads must be a nonnegative integer");
  auto& env = environment();
  Ort::SessionOptions options;
  if (threads) options.SetIntraOpNumThreads(static_cast<int>(threads));
  if (ctx.device_kind == MM_DEVICE_CUDA) {
    require_provider("CUDAExecutionProvider", "CUDA");
    OrtCUDAProviderOptions cuda{};
    cuda.device_id = ctx.device;
    // Every request has a new input length, and cuDNN setup for a new shape costs least with the default
    // algorithm: on an RTX 4090 it cut KittenTTS 2 Nano p95 from 56.5 ms (exhaustive) to 25.6 ms.
    const auto algorithm = config.string_or("cuda_conv_algo", "default");
    if (algorithm == "default") cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
    else if (algorithm == "heuristic") cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    else if (algorithm != "exhaustive")
      throw std::invalid_argument("cuda_conv_algo must be default, heuristic, or exhaustive");
    options.AppendExecutionProvider_CUDA(cuda);
  } else if (ctx.device_kind == MM_DEVICE_HIP) {
    // The legacy options overload quotes the default empty model cache path.
    options.AppendExecutionProvider("MIGraphX", {{"device_id", std::to_string(ctx.device)}});
  } else if (ctx.device_kind != MM_DEVICE_CPU) {
    throw std::invalid_argument("KittenTTS requires a CPU, CUDA, or ROCm device");
  }
  // "model": the ONNX graph; default <pack>/model.onnx (the pack may be a directory or a .tar).
  const auto model = config.string_or("model", "");
  const fs::path graph = model.empty() ? fs::path(vc::resolve_data_dir(ctx.desc->pack)) / "model.onnx" : fs::path(model);
  return Ort::Session(env, graph.c_str(), options);
}
#endif

struct Job {
  uint64_t id;
  size_t voice;
  float speed;
  int format;
  int64_t deadline;
  std::vector<Chunk> chunks;
  std::string text;
  size_t style_row = std::numeric_limits<size_t>::max();
  bool stream = false;
  int cancellation = MM_OK;
};

class Instance final : public vc::ModelInstance {
 public:
  explicit Instance(const vc::LoadContext& ctx)
      : sink_(ctx.sink), pack_(vc::resolve_data_dir(ctx.desc->pack)),
#ifdef MM_KITTEN_NATIVE
        model_(open_native_model(ctx)) {
#else
        session_(open_session(ctx)) {
    if (session_.GetInputCount() != 3 || session_.GetOutputCount() != 2)
      throw std::runtime_error("unexpected KittenTTS graph signature");
#endif
    const auto options = object(ctx.options_json);
    const auto legacy_espeak_helper = options.string_or("legacy_espeak_helper", "");
    const auto legacy_espeak_data = options.string_or("legacy_espeak_data", "");
    if (legacy_espeak_helper.empty() != legacy_espeak_data.empty())
      throw std::invalid_argument("legacy_espeak_helper and legacy_espeak_data must be configured together");
#ifdef MM_KITTEN_TEXT
    // "g2p" (tiny English) / "phonemizer_data" (0.8 and non-English): a directory or .tar, default inside the pack.
    const fs::path root(vc::resolve_data_dir(ctx.desc->pack));
    const bool tiny_english = pack_.tiny && pack_.language == "en";
    const auto text_dir = [&](const char* key, const char* fallback) {
      const auto value = options.string_or(key, "");
      return value.empty() ? root / fallback : fs::path(vc::resolve_data_dir(value));
    };
    const fs::path g2p_dir = tiny_english ? text_dir("g2p", "g2p") : root / "g2p";
    const fs::path data_dir = tiny_english ? root / "phonemizer-data" : text_dir("phonemizer_data", "phonemizer-data");
    const auto has_text_data = !legacy_espeak_helper.empty() || fs::exists(tiny_english ? g2p_dir : data_dir);
#else
    constexpr bool has_text_data = false;
#endif
    const auto input = options.string_or("input", has_text_data ? "text" : "phonemes");
    legacy_native_parity_ = options.bool_or("legacy_native_parity", false);
    if (legacy_native_parity_) {
#if !defined(MM_KITTEN_NATIVE) || !defined(KT08_LEGACY_NATIVE_PARITY_API)
      throw std::invalid_argument("legacy_native_parity requires a native SDK with the legacy parity API");
#else
      // The native pack loader permits only Mini 0.8 as a non-Tiny FP32 model.
      if (pack_.tiny || input != "text")
        throw std::invalid_argument("legacy_native_parity requires native Mini 0.8 text input");
#endif
    }
    const bool legacy_preserve_text_case = options.bool_or("legacy_preserve_text_case", false);
    if (legacy_preserve_text_case) {
#if !defined(MM_KITTEN_NATIVE) || !defined(KT08_LEGACY_TEXT_PRESERVE_CASE_API)
      throw std::invalid_argument("legacy_preserve_text_case requires a native SDK with the legacy text case API");
#else
      if (!legacy_native_parity_ || pack_.tiny || input != "text")
        throw std::invalid_argument("legacy_preserve_text_case requires native Mini 0.8 legacy_native_parity text input");
#endif
    }
    if (!legacy_espeak_helper.empty() && !legacy_native_parity_)
      throw std::invalid_argument("legacy_espeak_helper requires native Mini 0.8 legacy_native_parity text input");
    if (input == "text") {
#ifdef MM_KITTEN_TEXT
      frontend_ = std::make_unique<TextFrontend>(pack_, root, g2p_dir, data_dir, legacy_native_parity_,
                                                legacy_preserve_text_case, legacy_espeak_helper, legacy_espeak_data);
#else
      throw std::invalid_argument("KittenTTS text requires the Kitten Inference Lite SDK");
#endif
    } else if (input != "phonemes") {
      throw std::invalid_argument("KittenTTS input must be text or phonemes");
    }
    const double count = options.number_or("workers", 1);
    if (!(count >= 1 && count <= 4 && std::floor(count) == count))
      throw std::invalid_argument("workers must be an integer between 1 and 4");
    active_.resize(static_cast<size_t>(count), nullptr);
    workers_.reserve(active_.size());
    try {
      for (size_t index = 0; index < active_.size(); ++index)
        workers_.emplace_back([this, index] { work(index); });
    } catch (...) {
      shutdown();
      throw;
    }
  }
  ~Instance() override { shutdown(); }
  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS;
#ifdef MM_KITTEN_TEXT
    if (frontend_) out->caps |= MM_CAP_STREAM_AUDIO_OUT;
#endif
    out->sample_rate = kRate;
  }
  Status voice_lookup(const char* name, uint64_t* out) override {
    if (!name || !*name) { *out = 1; return Status::Ok(); }
    auto found = pack_.names.find(Pack::lower(name));
    if (found == pack_.names.end()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown KittenTTS voice", "voice");
    *out = found->second;
    return Status::Ok();
  }
  Status voice_info(uint64_t id, mm_voice_info* out) override {
    if (!id || id > pack_.voices.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown KittenTTS voice");
    std::snprintf(out->name, sizeof out->name, "%s", pack_.voices[id - 1].name.c_str());
    std::snprintf(out->language, sizeof out->language, "%s", pack_.language.c_str());
    out->kind = 0;
    out->refs = 0;
    return Status::Ok();
  }
  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& request) override {
    if (!request.text || !request.text_len) return Status::Error(MM_ERR_INVALID_REQUEST, "empty input", "input");
    if (request.format != MM_FORMAT_PCM && request.format != MM_FORMAT_F32 && request.format != MM_FORMAT_WAV)
      // Naming the parameter lets the server ask for PCM and encode mp3, opus, aac and flac itself.
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "KittenTTS returns PCM, WAV or float32", "response_format");
    if (request.sampler.present || request.marking == MM_MARKING_WATERMARK) return unsupported("sampler or watermark");
    if (request.language && *request.language) {
      const auto language = Pack::lower(request.language);
      if (language != pack_.language && !language.starts_with(pack_.language + "-"))
        return Status::Error(MM_ERR_INVALID_LANGUAGE, "language differs from the KittenTTS pack", "language");
    }
    const auto voice = request.voice ? request.voice : 1;
    if (voice > pack_.voices.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown KittenTTS voice");
    try {
      const double speed = (request.speed == 0 ? 1.0 : request.speed) * pack_.voices[voice - 1].speed;
      if (!(speed >= .25 && speed <= 4)) return Status::Error(MM_ERR_INVALID_REQUEST, "effective speed must be in [0.25, 4]", "speed");
      const auto controls = object(request.control_json ? request.control_json : "{}");
      for (const auto& control : controls.obj) {
        if (pack_.tiny || control.first != "style_row") return unsupported(control.first.c_str());
        if (!control.second.is_number())
          return Status::Error(MM_ERR_INVALID_REQUEST, "style_row must be a nonnegative integer", "style_row");
      }
      Job job{handle.id, voice - 1, float(speed), request.format, request.deadline_ns, {}, {}};
      if (const auto* row = controls.get("style_row")) {
        if (!(row->num >= 0 && row->num < static_cast<double>(std::numeric_limits<uint32_t>::max()) &&
              std::floor(row->num) == row->num))
          return Status::Error(MM_ERR_INVALID_REQUEST, "style_row must be a nonnegative integer", "style_row");
        job.style_row = static_cast<size_t>(row->num);
      }
#ifdef MM_KITTEN_TEXT
      if (frontend_) {
        if (request.text_len > kMaxTextBytes)
          return Status::Error(MM_ERR_INVALID_REQUEST, "KittenTTS text exceeds 8192 UTF-8 bytes", "input");
        if (std::memchr(request.text, '\0', request.text_len))
          return Status::Error(MM_ERR_INVALID_REQUEST, "KittenTTS text contains a NUL byte", "input");
        job.text.assign(request.text, request.text_len);
        job.stream = request.output == MM_OUTPUT_STREAM && request.format != MM_FORMAT_WAV;
      } else
#endif
      {
        auto ids = pack_.tokenize(std::string(request.text, request.text_len));
        const size_t style = job.style_row == std::numeric_limits<size_t>::max()
                                 ? ids.size() - (pack_.tiny ? 1 : 3) : job.style_row;
        job.chunks.push_back({std::move(ids), style});
      }
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
      queue_.push_back(std::move(job));
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error.what());
    }
  }
  Status cancel(uint64_t id, int32_t reason) override {
    const int status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    for (auto* job : active_) if (job && job->id == id) job->cancellation = status;
    for (auto& job : queue_) if (job.id == id) job.cancellation = status;
    return Status::Ok();
  }
  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      for (auto* job : active_) if (job) job->cancellation = MM_ERR_CANCELLED;
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    for (auto& worker : workers_) if (worker.joinable()) worker.join();
  }

 private:
  void done(uint64_t id, const Status& status) {
    vc::EventRecord event;
    event.kind = MM_EVENT_DONE;
    event.status = status.code;
    if (!status.ok()) {
      event.has_error = true;
      vc::fill_error(status, &event.error);
    }
    sink_->publish(id, std::move(event));
  }
  static void append(std::vector<uint8_t>& data, uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) data.push_back(uint8_t(value >> (i * 8)));
  }
  static void wav_header(std::vector<uint8_t>& data, uint32_t bytes) {
    data.insert(data.end(), {'R','I','F','F'});
    append(data, bytes + 36, 4);
    data.insert(data.end(), {'W','A','V','E','f','m','t',' '});
    append(data, 16, 4);
    append(data, 1, 2);
    append(data, 1, 2);
    append(data, kRate, 4);
    append(data, kRate * 2, 4);
    append(data, 2, 2);
    append(data, 16, 2);
    data.insert(data.end(), {'d','a','t','a'});
    append(data, bytes, 4);
  }
  vc::EventRecord synth_chunk(Job& job, Chunk& chunk, bool first) {
    auto& style = pack_.voices[job.voice].styles;
    const size_t rows = style.size() / kStyleSize;
    const size_t row_index = std::min(chunk.style_row, rows - 1);
#ifdef MM_KITTEN_NATIVE
    std::vector<int32_t> ids(chunk.ids.begin(), chunk.ids.end());
    float* samples = nullptr;
    size_t count = 0;
    kt08_status status;
    if (pack_.tiny) {
      status = kt08_synthesize_tiny(model_.get(), ids.data(), ids.size(), style.data(), rows, row_index,
                                    job.speed, first ? 1 : 0, &samples, &count);
#ifdef KT08_LEGACY_NATIVE_PARITY_API
    } else if (legacy_native_parity_) {
      status = kt08_synthesize_legacy_raw(model_.get(), ids.data(), ids.size(), style.data(), rows, row_index,
                                          job.speed, &samples, &count);
#endif
    } else {
      status = kt08_synthesize(model_.get(), ids.data(), ids.size(), style.data(), rows, row_index,
                               job.speed, &samples, &count);
    }
    std::unique_ptr<float, decltype(&kt08_free)> wave(samples, &kt08_free);
    if (status != KT08_OK) throw std::runtime_error(kt08_last_error());
    return audio_event(job, wave.get(), count, false);
#else
    auto* row = style.data() + kStyleSize * row_index;
    const int64_t id_shape[] = {1, static_cast<int64_t>(chunk.ids.size())};
    const int64_t style_shape[] = {1, kStyleSize};
    const int64_t speed_shape[] = {1};
    const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array inputs{Ort::Value::CreateTensor<int64_t>(mem, chunk.ids.data(), chunk.ids.size(), id_shape, 2),
                      Ort::Value::CreateTensor<float>(mem, row, kStyleSize, style_shape, 2),
                      Ort::Value::CreateTensor<float>(mem, &job.speed, 1, speed_shape, 1)};
    const char* names[] = {"input_ids", "style", "speed"};
    const char* outputs[] = {"waveform", "durations"};
    auto result = session_.Run(Ort::RunOptions{nullptr}, names, inputs.data(), inputs.size(), outputs, pack_.tiny ? 2 : 1);
    const auto wave_info = result[0].GetTensorTypeAndShapeInfo();
    if (wave_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("invalid KittenTTS waveform type");
    const auto* wave = result[0].GetTensorData<float>();
    const size_t size = wave_info.GetElementCount();
    if (size == 0 || size > size_t(kRate) * 250) throw std::runtime_error("invalid KittenTTS waveform length");
    size_t count = size;
    if (pack_.tiny) {
      const auto durations_info = result[1].GetTensorTypeAndShapeInfo();
      if (durations_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        throw std::runtime_error("invalid KittenTTS duration type");
      const auto* durations = result[1].GetTensorData<int64_t>();
      if (durations_info.GetElementCount() != chunk.ids.size()) throw std::runtime_error("invalid KittenTTS duration shape");
      int64_t total = 0;
      for (size_t i = 0; i < chunk.ids.size(); ++i) {
        if (durations[i] < 0 || durations[i] > static_cast<int64_t>(size)) throw std::runtime_error("invalid KittenTTS duration");
        total += durations[i];
      }
      const size_t samples_per_frame = std::max(1L, std::lround(double(size) / std::max<int64_t>(total, 1)));
      const size_t tail = size_t(std::max<int64_t>(durations[chunk.ids.size() - 1] - 1, 0)) * samples_per_frame;
      if (tail + samples_per_frame < count) count -= tail;
      if (!first) {
        const size_t lead = size_t(durations[0]) * samples_per_frame;
        if (lead < count) {
          wave += lead;
          count -= lead;
        }
      }
    } else {
      constexpr size_t legacy_tail = 5000;
      if (count <= legacy_tail) throw std::runtime_error("KittenTTS 0.8 waveform is shorter than its output trim");
      count -= legacy_tail;
    }
    return audio_event(job, wave, count, pack_.tiny);
#endif
  }

  std::optional<vc::EventRecord> synth(Job& job) {
    const auto stopped = [&] {
      std::lock_guard lock(mutex_);
      return job.cancellation != MM_OK || (job.deadline > 0 && vc::monotonic_ns() >= job.deadline);
    };
    if (job.chunks.size() == 1) {
      if (stopped()) return std::nullopt;
      return synth_chunk(job, job.chunks.front(), true);
    }
    vc::EventRecord result{};
    result.kind = MM_EVENT_AUDIO;
    result.sample_rate = kRate;
    result.sample_begin = 0;
    result.chunk_index = 0;
    result.is_final = 1;
    const size_t frame_bytes = job.format == MM_FORMAT_F32 ? 4 : 2;
    const size_t header_bytes = job.format == MM_FORMAT_WAV ? 44 : 0;
    if (header_bytes) result.data.resize(header_bytes);
    for (size_t i = 0; i < job.chunks.size(); ++i) {
      if (stopped()) return std::nullopt;
      auto chunk = synth_chunk(job, job.chunks[i], i == 0);
      const int pause = pack_.tiny && i > 0 ? 3600 : 0;
      if (result.samples + chunk.samples + pause > kRate * 250)
        throw std::runtime_error("KittenTTS waveform exceeds the request limit");
      const int chunk_samples = chunk.samples + pause;
      if (job.stream) {
        chunk.sample_begin = result.samples;
        chunk.samples = chunk_samples;
        chunk.chunk_index = static_cast<int32_t>(i);
        chunk.is_final = i + 1 == job.chunks.size();
        if (pause) chunk.data.insert(chunk.data.begin(), size_t(pause) * frame_bytes, uint8_t{0});
        if (stopped()) return std::nullopt;
        sink_->publish(job.id, std::move(chunk));
      } else {
        result.data.insert(result.data.end(), size_t(pause) * frame_bytes, uint8_t{0});
        result.data.insert(result.data.end(), chunk.data.begin() + header_bytes, chunk.data.end());
      }
      result.samples += chunk_samples;
    }
    if (job.stream) return std::nullopt;
    if (header_bytes) {
      std::vector<uint8_t> header;
      wav_header(header, static_cast<uint32_t>(result.samples * frame_bytes));
      std::copy(header.begin(), header.end(), result.data.begin());
    }
    return result;
  }

  vc::EventRecord audio_event(const Job& job, const float* wave, size_t count, bool fade_edges) const {
    if (!wave || count == 0 || count > size_t(kRate) * 250)
      throw std::runtime_error("invalid KittenTTS waveform length");
    vc::EventRecord event;
    event.kind = MM_EVENT_AUDIO;
    event.samples = static_cast<int32_t>(count);
    event.sample_rate = kRate;
    event.sample_begin = 0;
    event.chunk_index = 0;
    event.is_final = 1;
    event.data.reserve(count * (job.format == MM_FORMAT_F32 ? 4 : 2) + 44);
    if (job.format == MM_FORMAT_WAV) wav_header(event.data, static_cast<uint32_t>(count * 2));
    const size_t fade = fade_edges ? std::min<size_t>(kRate / 200, count / 8) : 0;
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(wave[i])) throw std::runtime_error("nonfinite KittenTTS waveform");
      float value = pack_.tiny ? std::clamp(wave[i], -1.0f, 1.0f) : wave[i];
      if (fade > 1) value *= float(std::min({i, count - i - 1, fade - 1})) / float(fade - 1);
      else if (fade == 1 && i == 0) value = 0.0f;
      if (job.format == MM_FORMAT_F32) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        append(event.data, bits, 4);
      } else {
        value = std::clamp(value, -1.0f, 1.0f);
        append(event.data, static_cast<uint16_t>(std::clamp(std::lround(value * 32768), -32768L, 32767L)), 2);
      }
    }
    return event;
  }
  void work(size_t worker_index) {
    while (true) {
      Job job{};
      int cancelled;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        active_[worker_index] = &job;
        cancelled = job.cancellation;
      }
      const auto expired = [&] {
        return job.deadline > 0 && vc::monotonic_ns() >= job.deadline;
      };
      Status status;
      std::optional<vc::EventRecord> event;
      if (!cancelled && !expired()) {
#ifdef MM_KITTEN_TEXT
        if (!job.text.empty()) {
          const auto stopped = [&] {
            std::lock_guard lock(mutex_);
            return job.cancellation != MM_OK || expired();
          };
          try {
            job.chunks = frontend_->chunks(pack_, job.text, pack_.voices[job.voice].styles.size() / kStyleSize, stopped);
            if (job.chunks.empty())
              status = Status::Error(MM_ERR_INVALID_REQUEST, "KittenTTS has no text to speak", "input");
            if (job.style_row != std::numeric_limits<size_t>::max())
              for (auto& chunk : job.chunks) chunk.style_row = job.style_row;
          } catch (const std::exception& error) {
            status = Status::Error(MM_ERR_INVALID_REQUEST, error.what(), "input");
          }
        }
#endif
        if (status.ok() && !expired()) {
          try { event = synth(job); }
          catch (const std::exception& error) { status = Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what()); }
        }
      }
      {
        std::lock_guard lock(mutex_);
        cancelled = job.cancellation;
        active_[worker_index] = nullptr;
      }
      if (cancelled) status = Status::Error(cancelled, "KittenTTS request cancelled");
      else if (expired()) status = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "KittenTTS request deadline exceeded");
      if (status.ok() && event) sink_->publish(job.id, std::move(*event));
      done(job.id, status);
    }
  }

  vc::EventSink* sink_;
  Pack pack_;
  bool legacy_native_parity_ = false;
#ifdef MM_KITTEN_TEXT
  std::unique_ptr<TextFrontend> frontend_;
#endif
#ifdef MM_KITTEN_NATIVE
  NativeModel model_;
#else
  Ort::Session session_;
#endif
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Job> queue_;
  std::vector<Job*> active_;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override {
#ifdef MM_KITTEN_NATIVE
    return "kitten_native";
#else
    return "kitten";
#endif
  }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (!ctx.desc->pack || !*ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "KittenTTS pack is required", "pack");
    try { *out = std::make_unique<Instance>(ctx); }
    catch (const std::exception& error) { return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack"); }
    return Status::Ok();
  }
};
}  // namespace

#ifdef MM_KITTEN_NATIVE
MM_DECLARE_PLUGINS(kitten_native) {
#else
MM_DECLARE_PLUGINS(kitten) {
#endif
  static Plugin plugin;
  registry.add(&plugin);
}
