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

// KittenTTS 0.8 and KittenTTS 2 mini, nano and pico on the Lite engine (lite/): kitten and kitten_native
// (native_plugin.cc) are the same code under two plugin names.
#include <kitten_tts08.h>
#include "lite/src/utils/gguf.hpp"
#include "cuda_graph.h"
#include "token_windows.h"

#include "../../core/src/registry/json_lite.h"
#include "vc/data_archive.h"
#include "vc/file_range.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

// The Lite engine's chunk finishing for KittenTTS 2 (lite/src/capi/capi_internal.hpp), the one kt08_synthesize_tiny
// runs on the CPU; the CUDA graph library returns the untrimmed waveform and the durations it needs.
namespace kt08_internal {
kt08_status finish_tiny_chunk(const float* wav, size_t n, const float* dur, size_t nd, float speed, int first_chunk,
                              float** out_audio, size_t* out_samples);
}

namespace {
namespace fs = std::filesystem;
using vc::Status;
using vc::json::Value;
constexpr int kRate = 24000;
constexpr size_t kStyleSize = 256;
constexpr size_t kMaxTokens = 512;
constexpr const char* kNothingToSay = "KittenTTS has no text to speak";
constexpr size_t kMaxTextBytes = 8192;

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
  // A pack is one GGUF that also holds the weights, or a directory (or .tar) with arch.json and weights.bin.
  explicit Pack(const fs::path& root) {
    KtGguf gguf;
    const bool one_file = kt_read_gguf(root.string(), &gguf);
    const auto document = [&](const char* file, const char* key) {
      if (one_file) return object(gguf.kv[key]);
      return read_object(root / file);
    };
    const auto cfg = document("kitten.json", "kitten.json");
    if (cfg.number_or("version", 0) != 1) throw std::runtime_error("unsupported KittenTTS pack version");
    language = cfg.string_or("language", "en");
    tiny = cfg.bool_or("tiny", false);
    phonemizer = cfg.string_or("phonemizer", cfg.string_or("model", "") == "kitten-tts-2-mini" ? "v2" : "v1");
    const auto model = cfg.string_or("model", "");
    const auto precision = cfg.string_or("precision", "");
    const bool known = tiny ? (model == "kitten-tts-2-mini" || model == "kitten-tts-2-nano" ||
                               model == "kitten-tts-2-pico") &&
                                  (precision == "fp32" || precision == "int8" || precision == "int4")
                            : (model == "kitten-tts-mini-0.8" || model == "kitten-tts-micro-0.8" ||
                               model == "kitten-tts-nano-0.8") && (precision == "fp32" || precision == "int8");
    if (cfg.string_or("runtime", "") != "kitten_native" || !known)
      throw std::runtime_error("not a KittenTTS GGUF pack (ONNX packs are no longer run; pull the model again)");
    const auto vocab = document("vocab.json", "kitten.vocab");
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
      auto path = root / "voices" / (std::to_string(voices.size()) + ".f32");
      uint64_t offset = 0, size = 0;
      if (one_file) {
        const auto& tensor = gguf.tensors["voices." + std::to_string(voices.size())];
        path = root;
        offset = tensor.offset;
        size = tensor.nbytes;
      } else {
        size = fs::file_size(path);
      }
      if (voice.name.empty() || !(voice.speed > 0 && voice.speed <= 4) || !size ||
          size % (kStyleSize * sizeof(float)) != 0 || size > kMaxTokens * kStyleSize * sizeof(float))
        throw std::runtime_error("invalid KittenTTS voice data");
      voice.styles.resize(size / sizeof(float));
      if (vc::FileRange(path).read(offset, voice.styles.data(), size) != size)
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

class TextFrontend {
 public:
  TextFrontend(const Pack& pack, const fs::path& root, const fs::path& g2p_dir, const fs::path& data) {
    if (pack.tiny) {
      const auto g2p = g2p_dir.string();
      const auto rules = data.string();
      const auto vocab = (root / (fs::is_directory(root) ? "vocab.json" : "kitten.vocab")).string();  // or in the GGUF
      kt08_tiny_frontend* frontend = nullptr;
      require(kt08_tiny_frontend_load(pack.phonemizer.c_str(), vocab.c_str(),
              pack.language == "en" ? g2p.c_str() : nullptr,
              pack.language == "en" ? nullptr : rules.c_str(), &frontend));
      tiny_.reset(frontend);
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
        return kt08_text_chunks(text.c_str(), out, capacity, size);
      });
      for (const auto& line : lines(normalized)) {
        if (stopped()) return {};
        const auto phonemes = read_string([&](char* out, size_t capacity, size_t* size) {
          return kt08_chunk_to_phonemes(legacy_.get(), line.c_str(), out, capacity, size);
        });
        size_t count = 0;
        require(kt08_phonemes_to_ids(phonemes.c_str(), nullptr, 0, &count));
        if (count <= 3) throw std::invalid_argument("KittenTTS text has no supported tokens");
        std::vector<int32_t> ids(count);
        require(kt08_phonemes_to_ids(phonemes.c_str(), ids.data(), ids.size(), &count));
        const auto style = kt08_style_row_for_text(line.c_str(), style_rows);
        for (auto& piece : token_windows(ids, kMaxTokens)) result.push_back({std::move(piece), style});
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
  std::timed_mutex mutex_;
};

using NativeModel = std::unique_ptr<kt08_model, decltype(&kt08_model_free)>;

NativeModel open_native_model(const vc::LoadContext& ctx) {
  if (ctx.device_kind != MM_DEVICE_CPU) throw std::invalid_argument("KittenTTS requires a CPU or CUDA device");
  if (kt08_api_version() != KT08_API_VERSION)
    throw std::runtime_error("Kitten native SDK ABI does not match its headers");
  const auto config = object(ctx.options_json);
  const double threads = config.number_or("threads", 2);
  if (!(threads >= 0 && threads <= 128 && std::floor(threads) == threads))
    throw std::invalid_argument("threads must be an integer between 0 and 128");
  kt08_options options;
  kt08_options_init(&options);
  options.threads = static_cast<int32_t>(threads);
  const std::string pack = vc::resolve_data_dir(ctx.desc->pack);
  const bool directory = fs::is_directory(pack);  // else one GGUF: architecture and weights in the same file
  kt08_model* handle = nullptr;
  const auto status = kt08_model_load((directory ? (fs::path(pack) / "arch.json").string() : pack).c_str(),
                                     (directory ? (fs::path(pack) / "weights.bin").string() : pack).c_str(),
                                     &options, &handle);
  NativeModel model(handle, &kt08_model_free);
  if (status != KT08_OK || !model) throw std::runtime_error(kt08_last_error());
  return model;
}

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
      : sink_(ctx.sink), pack_(vc::resolve_data_dir(ctx.desc->pack)) {
    const auto options = object(ctx.options_json);
    const double count = options.number_or("workers", 1);
    if (!(count >= 1 && count <= 4 && std::floor(count) == count))
      throw std::invalid_argument("workers must be an integer between 1 and 4");
    if (ctx.device_kind == MM_DEVICE_CUDA) {  // one GPU graph, one request at a time, whatever "workers" is
      cuda_ = std::make_unique<CudaGraph>(vc::resolve_data_dir(ctx.desc->pack), ctx.device);
    } else {
      // A Lite model runs one request at a time, so each worker has its own.
      for (int i = 0; i < count; ++i) models_.push_back(open_native_model(ctx));
    }
    // "g2p" (tiny English) / "phonemizer_data" (0.8 and non-English): a directory or .tar, default inside the pack.
    const fs::path root(vc::resolve_data_dir(ctx.desc->pack));
    const bool tiny_english = pack_.tiny && pack_.language == "en";
    const auto text_dir = [&](const char* key, const char* fallback) {
      const auto value = options.string_or(key, "");
      return value.empty() ? root / fallback : fs::path(vc::resolve_data_dir(value));
    };
    const fs::path g2p_dir = tiny_english ? text_dir("g2p", "g2p") : root / "g2p";
    const fs::path data_dir = tiny_english ? root / "phonemizer-data" : text_dir("phonemizer_data", "phonemizer-data");
    const auto has_text_data = fs::exists(tiny_english ? g2p_dir : data_dir);
    const auto input = options.string_or("input", has_text_data ? "text" : "phonemes");
    if (input == "text") {
      frontend_ = std::make_unique<TextFrontend>(pack_, root, g2p_dir, data_dir);
    } else if (input != "phonemes") {
      throw std::invalid_argument("KittenTTS input must be text or phonemes");
    }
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
    if (frontend_) out->caps |= MM_CAP_STREAM_AUDIO_OUT;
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
        return Status::Error(MM_ERR_INVALID_LANGUAGE,
                             "this model speaks " + pack_.language + " only: send that language or leave it out", "language");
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
      if (frontend_) {
        if (request.text_len > kMaxTextBytes)
          return Status::Error(MM_ERR_INVALID_REQUEST, "KittenTTS text exceeds 8192 UTF-8 bytes", "input");
        if (std::memchr(request.text, '\0', request.text_len))
          return Status::Error(MM_ERR_INVALID_REQUEST, "KittenTTS text contains a NUL byte", "input");
        job.text.assign(request.text, request.text_len);
        job.stream = request.output == MM_OUTPUT_STREAM && request.format != MM_FORMAT_WAV;
      } else {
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
  vc::EventRecord synth_chunk(Job& job, Chunk& chunk, bool first, size_t worker) {
    auto& style = pack_.voices[job.voice].styles;
    const size_t rows = style.size() / kStyleSize;
    const size_t row_index = std::min(chunk.style_row, rows - 1);
    std::vector<int32_t> ids(chunk.ids.begin(), chunk.ids.end());
    float* samples = nullptr;
    size_t count = 0;
    kt08_status status;
    if (cuda_) {
      std::vector<float> durations;
      const auto wave = cuda_->synthesize(ids, style.data() + kStyleSize * row_index, job.speed,
                                          pack_.tiny ? &durations : nullptr);
      if (!pack_.tiny) return audio_event(job, wave.data(), wave.size());
      status = kt08_internal::finish_tiny_chunk(wave.data(), wave.size(), durations.data(), durations.size(),
                                                job.speed, first ? 1 : 0, &samples, &count);
    } else {
      // kt08_synthesize is the 0.8 path: a fixed 5000-sample tail trim.
      status = pack_.tiny
          ? kt08_synthesize_tiny(models_[worker].get(), ids.data(), ids.size(), style.data(), rows, row_index,
                                 job.speed, first ? 1 : 0, &samples, &count)
          : kt08_synthesize(models_[worker].get(), ids.data(), ids.size(), style.data(), rows, row_index,
                            job.speed, &samples, &count);
    }
    std::unique_ptr<float, decltype(&kt08_free)> wave(samples, &kt08_free);
    if (status != KT08_OK) throw std::runtime_error(kt08_last_error());
    return audio_event(job, wave.get(), count);
  }

  std::optional<vc::EventRecord> synth(Job& job, size_t worker) {
    const auto stopped = [&] {
      std::lock_guard lock(mutex_);
      return job.cancellation != MM_OK || (job.deadline > 0 && vc::monotonic_ns() >= job.deadline);
    };
    if (job.chunks.size() == 1) {
      if (stopped()) return std::nullopt;
      auto event = synth_chunk(job, job.chunks.front(), true, worker);
      if (!event.samples) throw std::invalid_argument(kNothingToSay);
      return event;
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
    int32_t silent = 0;  // streamed chunks held back before the first sound
    for (size_t i = 0; i < job.chunks.size(); ++i) {
      if (stopped()) return std::nullopt;
      auto chunk = synth_chunk(job, job.chunks[i], i == 0, worker);
      const int pause = pack_.tiny && i > 0 ? 3600 : 0;
      if (result.samples + chunk.samples + pause > kRate * 250)
        throw std::length_error("the text is too long: one request makes at most about 4 minutes of speech; "
                                "split it into shorter texts");
      const int chunk_samples = chunk.samples + pause;
      if (job.stream) {
        chunk.sample_begin = result.samples;
        chunk.samples = chunk_samples;
        chunk.chunk_index = static_cast<int32_t>(i) - silent;  // the first one sent is 0
        chunk.is_final = i + 1 == job.chunks.size();
        if (pause) chunk.data.insert(chunk.data.begin(), size_t(pause) * frame_bytes, uint8_t{0});
        if (stopped()) return std::nullopt;
        if (result.samples + chunk_samples) sink_->publish(job.id, std::move(chunk));  // nothing before the first sound
        else ++silent;
      } else {
        result.data.insert(result.data.end(), size_t(pause) * frame_bytes, uint8_t{0});
        result.data.insert(result.data.end(), chunk.data.begin() + header_bytes, chunk.data.end());
      }
      result.samples += chunk_samples;
    }
    if (!result.samples) throw std::invalid_argument(kNothingToSay);
    if (job.stream) return std::nullopt;
    if (header_bytes) {
      std::vector<uint8_t> header;
      wav_header(header, static_cast<uint32_t>(result.samples * frame_bytes));
      std::copy(header.begin(), header.end(), result.data.begin());
    }
    return result;
  }

  vc::EventRecord audio_event(const Job& job, const float* wave, size_t count) const {
    // No samples is what text with nothing to say gives, such as "."; synth() refuses a request that has none at all.
    if ((!wave && count) || count > size_t(kRate) * 250)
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
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(wave[i])) throw std::runtime_error("nonfinite KittenTTS waveform");
      float value = wave[i];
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
        if (status.ok() && !expired()) {
          try { event = synth(job, worker_index); }
          catch (const std::length_error& error) { status = Status::Error(MM_ERR_REQUEST_TOO_LARGE, error.what(), "input"); }
          catch (const std::invalid_argument& error) { status = Status::Error(MM_ERR_INVALID_REQUEST, error.what(), "input"); }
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
  std::unique_ptr<TextFrontend> frontend_;
  std::vector<NativeModel> models_;  // CPU, one per worker
  std::unique_ptr<CudaGraph> cuda_;  // a GGUF pack on an NVIDIA GPU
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
