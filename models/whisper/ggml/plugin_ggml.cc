#include "backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <fcntl.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#include "ggml-backend.h"
#include "gguf.h"
#include "../../../core/src/registry/json_lite.h"
#include "whisper.h"
#include "context_memory.h"
#include "languages.h"
#include "segment_text.h"
#include "word_timing.h"
#include "vc/platform/usable_cpus.h"

namespace vc::whisper {
namespace {
constexpr int64_t kSampleRate = 16000;
constexpr int64_t kMaxSamples = 1800 * kSampleRate;
constexpr size_t kShortAudioSamples = 12 * kSampleRate;
constexpr int kShortAudioContext = 896;
using Context = std::unique_ptr<whisper_context, decltype(&whisper_free)>;

struct Options {
  int threads;
  int encoder_threads;  // at most this many for the encoder beside other programs; 0: always `threads`
  int beam;
  bool flash_attention;
  bool short_audio_context;
  bool word_timestamps;  // load the DTW alignment at start (every request then runs it)
  bool words_on_demand;  // option absent, not a phone: load a second, aligning context at the first word request
  bool f32_weights;  // widen the GGUF's FP16 tensors to FP32 while loading (exact; faster on some CPUs)
  bool temperature_fallback;  // openai-whisper transcribe() fallback: retry at +0.2 when the thresholds fail
  std::string vad_model;  // whisper.cpp Silero VAD model; when set, only detected speech is decoded
  bool mmap;  // read the weights in place from the mmapped GGUF (whisper.cpp built with whisper_mapped_weights.patch)
  bool auto_flash;  // flash_attention is not set to false: flash attention may be picked for a chip or a request
};

// A phone has not been shown to fit a second copy of the model, so it still needs the load option.
#if defined(__ANDROID__) || (defined(__APPLE__) && TARGET_OS_IPHONE)
constexpr bool kWordsOnDemand = false;
#else
constexpr bool kWordsOnDemand = true;
#endif

Options read_options(const std::string& text) {
  vc::json::Value value;
  std::string error;
  if (!vc::json::parse(text, &value, &error) || !value.is_object())
    throw std::invalid_argument("expected a JSON object in options");
#if defined(__ANDROID__)
  // Phone defaults = the measured Galaxy S25 setting (8 threads, greedy, flash attention), not the desktop 4 threads/beam 5.
  const double default_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
  constexpr double default_beam = 1;
  constexpr bool default_flash = true;
#else
  const double default_threads = vc::platform::within_cpu_limit(4);
  constexpr double default_beam = 5;
  constexpr bool default_flash = false;
#endif
  const auto threads = value.number_or("threads", default_threads);
  const auto beam = value.number_or("beam_size", default_beam);
  if (threads < 1 || threads > 128 || threads != std::floor(threads) ||
      beam < 1 || beam > 8 || beam != std::floor(beam))
    throw std::invalid_argument("expected integer threads (1–128) and beam_size (1–8)");
  const auto encoder_threads = value.number_or("encoder_threads", 0);
  if (encoder_threads < 0 || encoder_threads > 128 || encoder_threads != std::floor(encoder_threads))
    throw std::invalid_argument("expected an integer encoder_threads (0–128)");
  if (const auto* option = value.get("flash_attention"); option && !option->is_bool())
    throw std::invalid_argument("flash_attention must be a boolean");
  if (const auto* option = value.get("short_audio_context"); option && !option->is_bool())
    throw std::invalid_argument("short_audio_context must be a boolean");
  if (const auto* option = value.get("word_timestamps"); option && !option->is_bool())
    throw std::invalid_argument("word_timestamps must be a boolean");
  if (const auto* option = value.get("temperature_fallback"); option && !option->is_bool())
    throw std::invalid_argument("temperature_fallback must be a boolean");
  const std::string weight_type = value.string_or("weight_type", "f16");
  if (weight_type != "f16" && weight_type != "f32")
    throw std::invalid_argument("weight_type must be \"f16\" or \"f32\"");
  if (const auto vad = value.string_or("vad_model", ""); !vad.empty() && !std::filesystem::is_regular_file(vad))
    throw std::invalid_argument("vad_model must name a whisper.cpp VAD model file");
  if (const auto* option = value.get("mmap"); option && !option->is_bool())
    throw std::invalid_argument("mmap must be a boolean");
  const bool word_timestamps = value.bool_or("word_timestamps", false);
  // word timestamps need full attention weights, so the flash default yields to them
  const bool flash_attention = value.bool_or("flash_attention", default_flash && !word_timestamps);
  if (flash_attention && word_timestamps)
    throw std::invalid_argument("Whisper word_timestamps requires flash_attention=false");
  return {static_cast<int>(threads), value.get("threads") ? 0 : static_cast<int>(encoder_threads),  // a chosen number is used as it is
          static_cast<int>(beam), flash_attention,
          value.bool_or("short_audio_context", false), word_timestamps,
          kWordsOnDemand && !value.get("word_timestamps"),
          weight_type == "f32",
          value.bool_or("temperature_fallback", false), value.string_or("vad_model", ""), value.bool_or("mmap", true),
          value.bool_or("flash_attention", true)};
}

// Feeds whisper.cpp its legacy model stream from the GGUF pack (tools/whisper_gguf.py): the hparams come from
// KV pairs, the mel filters, vocab block and tensors are read from the file in place. The stream is byte-identical
// to the source ggml .bin (`whisper_gguf.py verify`), so whisper.cpp loads exactly the same model.
// With map_weights (and a whisper.cpp built with tools/whisper_mapped_weights.patch), the GGUF is also mmapped and the
// tensor data is handed out in place: a device that can wrap host memory (Metal, CPU) then reads the weights from the
// file's clean page cache instead of a private copy (iOS phys_footprint does not count clean file-backed pages).
struct Mapping {
#if defined(_WIN32)
  void* addr = nullptr;
  ~Mapping() { if (addr) ::UnmapViewOfFile(addr); }
#else
  void* addr = MAP_FAILED;
  size_t size = 0;
  ~Mapping() { if (addr != MAP_FAILED) ::munmap(addr, size); }
#endif
};

class GgufStream {
 public:
  // An int32 "whisper.<key>" hyperparameter; the constructor has checked that the pack holds each of them.
  int32_t hparam(const char* key) const {
    return gguf_get_val_i32(gguf_, gguf_find_key(gguf_, ("whisper." + std::string(key)).c_str()));
  }

  // widen: present every FP16 tensor as FP32 (ftype 0); whisper.cpp then holds FP32 weights of the same values.
  GgufStream(const std::string& path, bool widen, bool map_weights) {
    ggml_context* meta = nullptr;
    gguf_ = gguf_init_from_file(path.c_str(), {/*no_alloc=*/true, &meta});
    meta_ = meta;
    if (!gguf_) throw std::runtime_error("cannot read GGUF " + path);
#if defined(_WIN32)
    fd_ = ::_wopen(std::filesystem::u8path(path).c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    const size_t base = gguf_get_data_offset(gguf_);
#ifdef WHISPER_LOADER_HAS_MAP
#if defined(_WIN32)
    if (map_weights && !widen && gguf_get_alignment(gguf_) % 32 == 0 && base % 32 == 0) {
      const auto file = reinterpret_cast<HANDLE>(::_get_osfhandle(fd_));
      HANDLE map = ::CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (map) {
        auto mapping = std::make_shared<Mapping>();
        mapping->addr = ::MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
        ::CloseHandle(map);
        if (mapping->addr) mapping_ = std::move(mapping);
      }
    }
#else
    struct stat st{};
    // tensor offsets are multiples of the GGUF alignment; Metal and CPU kernels need >= 32-byte aligned weights.
    // Not with widen: the patched loader fails when a weight cannot be mapped, and widened FP32 data is not in the file.
    if (map_weights && !widen && gguf_get_alignment(gguf_) % 32 == 0 && base % 32 == 0 && ::fstat(fd_, &st) == 0) {
      auto mapping = std::make_shared<Mapping>();
      mapping->size = static_cast<size_t>(st.st_size);
      mapping->addr = ::mmap(nullptr, mapping->size, PROT_READ, MAP_SHARED, fd_, 0);
      if (mapping->addr != MAP_FAILED) mapping_ = std::move(mapping);
    }
#endif
#else
    (void)map_weights;
#endif
    auto i32 = [](std::string& out, int32_t value) { out.append(reinterpret_cast<const char*>(&value), 4); };
    auto file_part = [&](int64_t index) {
      parts_.push_back({{}, base + gguf_get_tensor_offset(gguf_, index), gguf_get_tensor_size(gguf_, index)});
    };
    std::string head;
    i32(head, 0x67676d6c);
    for (const char* key : {"n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_text_ctx",
                            "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype"}) {
      const int64_t id = gguf_find_key(gguf_, ("whisper." + std::string(key)).c_str());
      if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_INT32)
        throw std::runtime_error("GGUF lacks int32 whisper." + std::string(key));
      i32(head, widen && std::string(key) == "ftype" ? 0 : gguf_get_val_i32(gguf_, id));
    }
    const int64_t mel = gguf_find_tensor(gguf_, "whisper.mel_filters");
    const int64_t vocab = gguf_find_tensor(gguf_, "whisper.vocab");
    if (mel < 0 || vocab < 0) throw std::runtime_error("GGUF lacks whisper.mel_filters or whisper.vocab");
    const ggml_tensor* filters = ggml_get_tensor(meta_, "whisper.mel_filters");
    i32(head, static_cast<int32_t>(filters->ne[1]));
    i32(head, static_cast<int32_t>(filters->ne[0]));
    parts_.push_back({std::move(head), 0, 0});
    file_part(mel);
    file_part(vocab);
    for (int64_t index = 0; index < gguf_get_n_tensors(gguf_); ++index) {
      const std::string name = gguf_get_tensor_name(gguf_, index);
      if (name.rfind("whisper.", 0) == 0) continue;
      const ggml_tensor* tensor = ggml_get_tensor(meta_, name.c_str());
      const int dims = ggml_n_dims(tensor);
      std::string record;
      i32(record, dims);
      i32(record, static_cast<int32_t>(name.size()));
      const auto type = gguf_get_tensor_type(gguf_, index);
      const bool wide = widen && type == GGML_TYPE_F16;
      i32(record, static_cast<int32_t>(wide ? GGML_TYPE_F32 : type));
      for (int d = 0; d < dims; ++d) i32(record, static_cast<int32_t>(tensor->ne[d]));
      record += name;
      parts_.push_back({std::move(record), 0, 0});
      file_part(index);
      parts_.back().widen = wide;
    }
  }
  ~GgufStream() {
#if defined(_WIN32)
    if (fd_ >= 0) ::_close(fd_);
#else
    if (fd_ >= 0) ::close(fd_);
#endif
    if (gguf_) gguf_free(gguf_);
    if (meta_) ggml_free(meta_);
  }

  whisper_model_loader loader() {
    whisper_model_loader loader{};
    loader.context = this;
    loader.read = [](void* self, void* out, size_t size) { return static_cast<GgufStream*>(self)->read(out, size); };
    loader.eof = [](void* self) { return static_cast<GgufStream*>(self)->eof_; };
    loader.close = [](void*) {};
#ifdef WHISPER_LOADER_HAS_MAP
    if (mapping_) loader.map = [](void* self, size_t size) { return static_cast<GgufStream*>(self)->map(size); };
#endif
    return loader;
  }
  std::shared_ptr<Mapping> mapping() const { return mapping_; }

 private:
  struct Part {
    std::string bytes;  // in-memory header bytes, or empty for a file range
    size_t offset;
    size_t size;
    bool widen = false;  // file range of FP16 values streamed as FP32
    size_t length() const { return bytes.empty() ? (widen ? 2 * size : size) : bytes.size(); }
  };

  size_t read(void* output, size_t size) {
    auto* out = static_cast<char*>(output);
    size_t done = 0;
    while (done < size && part_ < parts_.size()) {
      const Part& part = parts_[part_];
      const size_t take = std::min(size - done, part.length() - at_);
      if (!part.bytes.empty()) {
        std::memcpy(out + done, part.bytes.data() + at_, take);
      } else if (part.widen) {  // FP32 bytes [at_, at_ + take) from the FP16 values, 1 Mi values at a time
        std::vector<ggml_fp16_t> half;
        std::vector<float> wide;
        for (size_t pos = at_; pos < at_ + take;) {
          const size_t first = pos / 4, last = std::min((at_ + take + 3) / 4, first + (size_t{1} << 20));
          half.resize(last - first);
          wide.resize(half.size());
          pread_all(half.data(), half.size() * 2, part.offset + first * 2);
          for (size_t i = 0; i < half.size(); ++i) wide[i] = ggml_fp16_to_fp32(half[i]);
          const size_t n = std::min(at_ + take, last * 4) - pos;
          std::memcpy(out + done + (pos - at_), reinterpret_cast<const char*>(wide.data()) + (pos - first * 4), n);
          pos += n;
        }
      } else {
        pread_all(out + done, take, part.offset + at_);
      }
      done += take;
      at_ += take;
      if (at_ == part.length()) ++part_, at_ = 0;
    }
    if (done < size) eof_ = true;
    return done;
  }

  void pread_all(void* out, size_t size, size_t offset) {
#if defined(_WIN32)
    if (::_lseeki64(fd_, static_cast<int64_t>(offset), SEEK_SET) < 0)
      throw std::runtime_error("could not seek in the Whisper GGUF");
#endif
    for (size_t got = 0; got < size;) {
#if defined(_WIN32)
      const auto count = static_cast<unsigned int>(std::min<size_t>(size - got, 1u << 30));
      const int n = ::_read(fd_, static_cast<char*>(out) + got, count);
#else
      const ssize_t n = ::pread(fd_, static_cast<char*>(out) + got, size - got, static_cast<off_t>(offset + got));
#endif
      if (n <= 0) throw std::runtime_error("short read from the Whisper GGUF");
      got += static_cast<size_t>(n);
    }
  }

  // the next `size` stream bytes, in place, when they are one file range (a tensor's data); else nullptr
  const void* map(size_t size) {
    if (!mapping_ || part_ >= parts_.size()) return nullptr;
    const Part& part = parts_[part_];
    if (!part.bytes.empty() || at_ + size > part.size) return nullptr;
    const void* data = static_cast<const char*>(mapping_->addr) + part.offset + at_;
    at_ += size;
    if (at_ == part.length()) ++part_, at_ = 0;
    return data;
  }

  gguf_context* gguf_ = nullptr;
  ggml_context* meta_ = nullptr;
  int fd_ = -1;
  std::vector<Part> parts_;
  size_t part_ = 0;
  size_t at_ = 0;
  bool eof_ = false;
  std::shared_ptr<Mapping> mapping_;
};

const char* gpu_prefix(int32_t device_kind) {
  switch (device_kind) {
    case MM_DEVICE_METAL: return "MTL";
    case MM_DEVICE_CUDA: return "CUDA";
    case MM_DEVICE_HIP: return "ROCm";
    case MM_DEVICE_VULKAN: return "Vulkan";
    default: return nullptr;
  }
}

struct ModelSource {
  std::filesystem::path pack;
  int32_t device_kind, device;
};

std::filesystem::path model_file(const std::filesystem::path& pack) {
  return std::filesystem::is_directory(pack) ? pack / "whisper-large-v3-turbo-f16.gguf" : pack;
}

// Free memory where this model's weights go. ggml reports all of host RAM as free on Linux.
uint64_t free_memory_bytes(const ModelSource& source) {
  const char* gpu = gpu_prefix(source.device_kind);
#if defined(__linux__)
  if (!gpu) {
    std::ifstream meminfo("/proc/meminfo"), max("/sys/fs/cgroup/memory.max"),
        current("/sys/fs/cgroup/memory.current"), stat("/sys/fs/cgroup/memory.stat");
    return available_host_bytes(meminfo, max, current, stat);
  }
#endif
  const auto device = gpu ? ggml_backend_dev_by_name((gpu + std::to_string(source.device)).c_str())
                          : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  if (!device) return UINT64_MAX;
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(device, &free, &total);
  return free;
}

Status no_memory(const ModelSource& source, const std::string& what, uint64_t need, uint64_t free) {
  const bool gpu = gpu_prefix(source.device_kind) != nullptr;
  return Status::Error(gpu ? MM_ERR_GPU_MEMORY_LIMIT : MM_ERR_NOT_READY,
                       std::string("not enough free ") + (gpu ? "device" : "host") + " memory " + what + ": " +
                           std::to_string(need >> 20) + " MiB needed, " + std::to_string(free >> 20) + " MiB free");
}

// whisper.cpp's alignment heads for a multilingual pack of a known size, else WHISPER_AHEADS_NONE.
whisper_alignment_heads_preset alignment_heads(const GgufStream& pack) {
  if (pack.hparam("n_vocab") < 51865) return WHISPER_AHEADS_NONE;  // English only
  const int audio = pack.hparam("n_audio_layer"), text = pack.hparam("n_text_layer");
  if (audio == 6 && text == 6) return WHISPER_AHEADS_BASE;
  if (audio == 12 && text == 12) return WHISPER_AHEADS_SMALL;
  if (audio == 32 && text == 32 && pack.hparam("n_mels") == 128) return WHISPER_AHEADS_LARGE_V3;
  if (audio == 32 && text == 4) return WHISPER_AHEADS_LARGE_V3_TURBO;
  return WHISPER_AHEADS_NONE;
}

// `aligns` returns whether the context holds the alignment heads that word timestamps need.
Context open_model(const ModelSource& load, const Options& options, std::shared_ptr<Mapping>* mapping, bool* aligns) {
#ifdef MM_WHISPER_LOAD_GGML_BACKENDS
  static std::once_flag backends;
  std::call_once(backends, [] { ggml_backend_load_all(); });
#endif
  const std::filesystem::path model = model_file(load.pack);
  if (!std::filesystem::is_regular_file(model))
    throw std::invalid_argument("missing Whisper GGUF pack " + model.string());
  auto config = whisper_context_default_params();
  const char* gpu = gpu_prefix(load.device_kind);
  config.use_gpu = gpu != nullptr;
  config.gpu_device = load.device;
  config.flash_attn = options.flash_attention;
  if (gpu) {
    const std::string name = gpu + std::to_string(load.device);
    const auto device = ggml_backend_dev_by_name(name.c_str());
    if (!device) throw std::runtime_error("whisper.cpp could not find " + name);
#ifdef WHISPER_HAS_ENCODER_FLASH  // whisper.cpp built with tools/whisper_encoder_flash.patch
    // The decoder keeps its explicit attention, so the same context still aligns words.
    // shortcut: on only for the chip timed (the base M6, not Pro or Max). M1-M4 run another Metal kernel and M5 was not
    // timed; add a chip here once it is.
    config.encoder_flash_attn = load.device_kind == MM_DEVICE_METAL && options.auto_flash &&
                                std::string_view(ggml_backend_dev_description(device)) == "Apple M6";
#endif
#ifdef WHISPER_HAS_DECODER_FLASH_NO_WORDS  // whisper.cpp built with tools/whisper_decoder_flash_no_words.patch
    config.decoder_flash_no_words = options.auto_flash;  // CUDA: requests without word timestamps
#endif
  }
  Context context(nullptr, whisper_free);
  if (model.extension() == ".gguf") {
    GgufStream stream(model.string(), options.f32_weights, options.mmap);
    const auto heads = alignment_heads(stream);
    bool align = options.word_timestamps;
#ifdef WHISPER_HAS_SKIP_DTW  // whisper.cpp built with tools/whisper_dtw_per_call.patch
    // One context serves requests with and without words, unless it uses flash attention, which DTW cannot, or the
    // model is of no known size.
    if (options.words_on_demand && !options.flash_attention && heads != WHISPER_AHEADS_NONE) align = true;
#endif
    if (align) {
      config.dtw_token_timestamps = true;
      config.dtw_aheads_preset = heads != WHISPER_AHEADS_NONE ? heads : WHISPER_AHEADS_LARGE_V3_TURBO;
    }
    *aligns = align;
    auto loader = stream.loader();
    context.reset(whisper_init_with_params(&loader, config));
    *mapping = stream.mapping();  // whisper.cpp may hold weights in place: the mapping outlives the context
  } else {
    if (options.word_timestamps) {
      config.dtw_token_timestamps = true;
      config.dtw_aheads_preset = WHISPER_AHEADS_LARGE_V3_TURBO;
    }
    *aligns = options.word_timestamps;
    const auto path = model.u8string();
    context.reset(whisper_init_from_file_with_params(reinterpret_cast<const char*>(path.c_str()), config));
  }
  if (!context) throw std::runtime_error("whisper.cpp could not load " + model.string());
  return context;
}

std::string aligned_words(whisper_context* context, int segment, const char* language, int64_t audio_end,
                          int64_t* previous, std::string& unfinished) {
  constexpr std::string_view unspaced_languages = " zh ja th lo my yue ";
  const bool split_subwords = language &&
      unspaced_languages.find(" " + std::string(language) + " ") != std::string_view::npos;
  std::vector<TimedToken> tokens;
  for (int index = 0; index < whisper_full_n_tokens(context, segment); ++index) {
    const auto token = whisper_full_get_token_data(context, segment, index);
    if (token.id < whisper_token_eot(context))
      tokens.push_back({whisper_token_to_str(context, token.id), token.t_dtw});
  }
  auto words = words_from_tokens(tokens, whisper_full_get_segment_t0(context, segment), audio_end, split_subwords,
                                 previous);
  complete_words(words, unfinished);
  std::string json = "[";
  for (size_t index = 0; index < words.size(); ++index) {
    const auto& word = words[index];
    if (index != 0) json += ',';
    json += "{\"word\":" + vc::json::quote(word.text) + ",\"start\":" + std::to_string(word.start / 100.0) +
        ",\"end\":" + std::to_string(word.end / 100.0) + '}';
  }
  return json + ']';
}

struct Job {
  uint64_t id = 0;
  int64_t deadline = 0;
  int timestamps = MM_TIMESTAMPS_NONE;
  int beam = 5;
  bool vad = false;
  bool condition_on_previous_text = false;
  bool translate = false;
  float temperature = 0;
  bool streaming = false;
  bool closed = false;
  std::string language = "auto";
  std::string prompt;
  std::vector<float> pcm;
  std::atomic<int32_t> cancellation{MM_OK};

  int32_t result() const {
    const auto cancelled = cancellation.load();
    if (cancelled != MM_OK) return cancelled;
    if (deadline <= 0) return MM_OK;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return ns >= deadline ? MM_ERR_DEADLINE_EXCEEDED : MM_OK;
  }
};

class Instance final : public ModelInstance {
 public:
  Instance(const LoadContext& load, const Options& options)
      : sink_(load.sink), options_(options), source_{load.desc->pack, load.device_kind, load.device},
        context_(open_model(source_, options, &mapping_, &aligns_)), n_vocab_(whisper_n_vocab(context_.get())),
        worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* output) const override {
    output->task = MM_TASK_ASR;
    output->caps = MM_CAP_ASR | MM_CAP_LANGUAGE_DETECT | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_AUDIO_STREAM_IN;
    if (options_.word_timestamps || options_.words_on_demand) output->caps |= MM_CAP_WORD_TIMESTAMPS;
    output->sample_rate = kSampleRate;
    output->max_audio_s = 1800;
  }

  // whisper.cpp makes no frame from 40 samples or fewer, so detecting their language fails with a bare error code.
  // With VAD on it gives up on them earlier, with an empty transcript.
  static Status long_enough(const Job& job, size_t samples) {
    if (job.vad || job.language != "auto" || samples > 40) return Status::Ok();
    return Status::Error(MM_ERR_INVALID_AUDIO,
        "audio of 2.5 milliseconds or less is too short to detect its language; set the language", "audio");
  }

  Status asr_submit(const RequestHandle& handle, const mm_asr_params& request) override {
    if (!request.audio || !request.audio_len || request.audio_len % sizeof(float))
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected nonempty mono float32 PCM", "audio");
    std::shared_ptr<Job> job;
    if (Status status = admit(handle, request, &job); !status.ok()) return status;
    if (request.audio_len / sizeof(float) > kMaxSamples)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum duration is 1800 seconds", "audio");
    if (Status status = long_enough(*job, request.audio_len / sizeof(float)); !status.ok()) return status;
    job->pcm.resize(request.audio_len / sizeof(float));
    std::memcpy(job->pcm.data(), request.audio, request.audio_len);
    for (float sample : job->pcm) {
      if (!std::isfinite(sample)) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite sample", "audio");
    }
    job->closed = true;
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  // Streaming input: PCM is buffered until finalize, then transcribed like a whole clip (the publisher's
  // transcribe() and the custom routes also return text only for the complete input).
  Status asr_stream_open(const RequestHandle& handle, const mm_asr_params& request) override {
    std::shared_ptr<Job> job;
    if (Status status = admit(handle, request, &job); !status.ok()) return status;
    job->streaming = true;
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    streams_[job->id] = std::move(job);
    return Status::Ok();
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t length) override {
    if ((!audio && length) || length % sizeof(float))
      return Status::Error(MM_ERR_INVALID_AUDIO, "expected mono float32 PCM", "audio");
    std::lock_guard lock(mutex_);
    const auto found = streams_.find(id);
    if (found == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    auto& pcm = found->second->pcm;
    if (pcm.size() + length / sizeof(float) > kMaxSamples)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "maximum duration is 1800 seconds", "audio");
    const auto* samples = static_cast<const float*>(audio);
    for (size_t i = 0; i < length / sizeof(float); ++i) {
      if (!std::isfinite(samples[i])) return Status::Error(MM_ERR_INVALID_AUDIO, "nonfinite sample", "audio");
    }
    pcm.insert(pcm.end(), samples, samples + length / sizeof(float));
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::lock_guard lock(mutex_);
    const auto found = streams_.find(id);
    if (found == streams_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    // Refuse while the stream is still held: cancelling it is what frees its slot.
    const Job& held = *found->second;
    if (held.pcm.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, "stream finalized without audio", "audio");
    if (Status status = long_enough(held, held.pcm.size()); !status.ok()) return status;
    auto job = std::move(found->second);
    streams_.erase(found);
    job->closed = true;
    queue_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    const auto status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    if (active_ && active_->id == id) active_->cancellation = status;
    for (const auto& job : queue_) if (job->id == id) job->cancellation = status;
    if (const auto found = streams_.find(id); found != streams_.end()) {
      found->second->cancellation = status;
      found->second->pcm.clear();
      queue_.push_back(std::move(found->second));  // the worker publishes its terminal event
      streams_.erase(found);
      ready_.notify_one();
    }
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      if (active_) active_->cancellation = MM_ERR_CANCELLED;
      for (const auto& job : queue_) job->cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
  Status admit(const RequestHandle& handle, const mm_asr_params& request, std::shared_ptr<Job>* out) {
    if (request.timestamps == MM_TIMESTAMPS_WORD && !options_.word_timestamps && !options_.words_on_demand)
      return Status::Error(MM_ERR_UNSUPPORTED, "word timestamps require the Whisper load option word_timestamps=true",
                           "timestamp_granularities");
    if (request.task != MM_ASR_TRANSCRIBE && request.task != MM_ASR_TRANSLATE)
      return Status::Error(MM_ERR_INVALID_REQUEST, "unknown task", "task");
    if (!(request.temperature >= 0 && request.temperature <= 1))
      return Status::Error(MM_ERR_INVALID_REQUEST, "temperature must be between 0 and 1", "temperature");
    if (request.beam_size < 0 || request.beam_size > 8)
      return Status::Error(MM_ERR_INVALID_REQUEST, "beam_size must be 0 (default) or 1..8", "beam_size");
    // whisper.cpp does not map DTW points back from the VAD time base, so words never default to VAD.
    bool vad = !options_.vad_model.empty() && request.timestamps != MM_TIMESTAMPS_WORD;
    bool condition = false;
    if (request.control_json && *request.control_json) {
      vc::json::Value control;
      std::string error;
      if (!vc::json::parse(request.control_json, &control, &error) || !control.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "Whisper control must be a JSON object", "control");
      for (const auto& [key, value] : control.obj) {
        if (key != "vad" && key != "condition_on_previous_text")
          return Status::Error(MM_ERR_UNSUPPORTED, "unknown Whisper control '" + key + "'", "control");
        if (!value.is_bool()) return Status::Error(MM_ERR_INVALID_REQUEST, key + " must be a boolean", key);
        (key == "vad" ? vad : condition) = value.b;
      }
    }
    if (vad && options_.vad_model.empty())
      return Status::Error(MM_ERR_INVALID_REQUEST,
                           "vad=true requires the Whisper model option vad_model to point to a Silero VAD model", "vad");
    if (vad && request.timestamps == MM_TIMESTAMPS_WORD)
      return Status::Error(MM_ERR_UNSUPPORTED, "word timestamps do not work with vad; send vad=false", "vad");
    if (request.input != MM_AUDIO_IN_PCM_F32 || request.sample_rate != kSampleRate)
      return unsupported("audio input other than 16 kHz mono float32 PCM");
    auto job = std::make_shared<Job>();
    job->id = handle.id;
    job->deadline = request.deadline_ns;
    job->timestamps = request.timestamps;
    job->beam = request.beam_size > 0 ? request.beam_size : options_.beam;
    job->vad = vad;
    job->condition_on_previous_text = condition;
    job->translate = request.task == MM_ASR_TRANSLATE;
    job->temperature = static_cast<float>(request.temperature);
    if (request.prompt) job->prompt = request.prompt;
    if (request.language && *request.language && std::strcmp(request.language, "auto") != 0) {
      const int id = whisper_lang_id(request.language);
      if (id < 0) return Status::Error(MM_ERR_INVALID_LANGUAGE, "unknown Whisper language", "language");
      if (!has_language(id, n_vocab_))
        return Status::Error(MM_ERR_INVALID_LANGUAGE,
                             "this Whisper model has no language '" + std::string(request.language) + "'", "language");
      job->language = request.language;
    }
    *out = std::move(job);
    return Status::Ok();
  }

  // Publishes segments [from, n_segments) of the current result; returns n_segments. `unfinished` carries the bytes of a
  // character that a segment left incomplete.
  int publish_segments(const Job& job, int from, std::string& unfinished) {
    const int count = whisper_full_n_segments(context_.get());
    const int language_id = whisper_full_lang_id(context_.get());
    const char* language = language_id >= 0 ? whisper_lang_str(language_id) : nullptr;
    for (int i = from; i < count; ++i) {
      EventRecord segment;
      segment.kind = MM_EVENT_TRANSCRIPT;
      segment.is_final = 1;
      segment.segment_index = i;
      segment.text = complete_characters(unfinished, whisper_full_get_segment_text(context_.get(), i));
      if (language) segment.fields_json = "{\"language\":" + vc::json::quote(language) + '}';
      if (job.timestamps != MM_TIMESTAMPS_NONE) {
        segment.t0_ms = 10 * whisper_full_get_segment_t0(context_.get(), i);
        segment.t1_ms = 10 * whisper_full_get_segment_t1(context_.get(), i);
      }
      sink_->publish(job.id, std::move(segment));
    }
    return count;
  }

  // Where the main context holds no alignment heads, words get a second context without flash attention.
  // Either context is loaded here when missing, and only if it fits.
  Status context_for(bool words, whisper_context** out) {
    const bool separate = words && !aligns_;
    Context& context = separate ? words_context_ : context_;
    if (!context) {
      const uint64_t need = context_bytes(std::filesystem::file_size(model_file(source_.pack)), options_.f32_weights);
      const uint64_t free = free_memory_bytes(source_);
      if (free < need)
        return no_memory(source_, separate ? "to load Whisper for word timestamps" : "to load Whisper", need, free);
      auto options = options_;
      if (separate) {
        options.word_timestamps = true;
        options.flash_attention = false;
      }
      bool aligns = false;
      context = open_model(source_, options, separate ? &words_mapping_ : &mapping_, separate ? &aligns : &aligns_);
    }
    *out = context.get();
    return Status::Ok();
  }

  Status transcribe(Job& job) {
    const bool want_words = job.timestamps == MM_TIMESTAMPS_WORD;
    whisper_context* context = nullptr;
    if (Status status = context_for(want_words, &context); !status.ok()) return status;
    // whisper.cpp regrows its KV cache for more beams than before and cannot recover if that fails, so ask first.
    const int decoders = job.temperature > 0 ? 1 : job.beam;  // whisper.cpp samples with one decoder
    int& beams = context == words_context_.get() ? words_beams_ : beams_;
    if (decoders > beams) {
      // The new cache holds decoders + 2 copies; the old one is freed first, which is the margin.
      const uint64_t need = static_cast<uint64_t>(decoders + 2) *
                            beam_cache_bytes(whisper_model_n_text_layer(context), whisper_model_n_text_state(context));
      if (const uint64_t free = free_memory_bytes(source_); free < need)
        return no_memory(source_, "for beam_size " + std::to_string(job.beam), need, free);
    }
    auto params = whisper_full_default_params(job.beam == 1 ? WHISPER_SAMPLING_GREEDY : WHISPER_SAMPLING_BEAM_SEARCH);
    params.n_threads = options_.threads;
#ifdef WHISPER_HAS_ENCODER_THREADS  // whisper.cpp built with tools/whisper_encoder_threads.patch
    params.encoder_threads = options_.encoder_threads;
#endif
    params.language = job.language.c_str();
    params.translate = job.translate;
    params.initial_prompt = job.prompt.empty() ? nullptr : job.prompt.c_str();
    params.beam_search.beam_size = job.beam;
    params.greedy.best_of = 1;
    params.no_context = true;  // nothing from the request before this one
    // Within a recording each part is written down on its own by default: with the text before as context, one part that
    // repeats a sentence carries it on for minutes.
    if (!job.condition_on_previous_text) {
      // whisper.cpp reads the prompt only with room for a text context: room for the prompt alone, in every part.
      // Every token takes at least one byte of the prompt. whisper_token_count would log an error.
      std::vector<whisper_token> tokens(job.prompt.size() + 1);
      const int prompt_tokens = job.prompt.empty() ? 0 : whisper_tokenize(context, job.prompt.c_str(), tokens.data(),
                                                                          static_cast<int>(tokens.size()));
      params.n_max_text_ctx = prompt_tokens > 0 ? prompt_tokens + 1 : 0;
      params.carry_initial_prompt = prompt_tokens > 0;
    }
    const bool full_window = fills_a_window(job.pcm.size(), static_cast<size_t>(kSampleRate));
    params.no_timestamps = job.timestamps == MM_TIMESTAMPS_NONE && !full_window;
    if (options_.short_audio_context && !options_.word_timestamps && params.no_timestamps &&
        job.pcm.size() <= kShortAudioSamples &&
        whisper_model_n_audio_ctx(context) > kShortAudioContext)
      params.audio_ctx = kShortAudioContext;
    params.print_progress = params.print_realtime = params.print_timestamps = false;
    // temperature 0 = deterministic; > 0 = sampling at that temperature. For audio that fills a window, and for all audio
    // with the temperature_fallback load option, a window whose token entropy or average log-probability fails
    // whisper.cpp's thresholds (entropy 2.4, log-probability -1.0) is decoded again 0.2 hotter, up to 1.0.
    params.temperature = job.temperature;
#ifdef WHISPER_HAS_SKIP_DTW
    params.skip_dtw = !want_words;
#endif
    params.temperature_inc = full_window || options_.temperature_fallback ? 0.2f : 0.0f;
    if (job.vad) {  // timestamps stay in the original audio's time base
      params.vad = true;
      params.vad_model_path = options_.vad_model.c_str();
    }
    params.abort_callback = [](void* value) { return static_cast<Job*>(value)->result() != MM_OK; };
    params.abort_callback_user_data = &job;
    // Segments are published as whisper.cpp finishes each one, so long inputs stream text (HTTP stream=true) before
    // the whole clip is decoded. Word timestamps are aligned after decoding and published at the end.
    struct Progress { Instance* self; Job* job; int published; std::string unfinished; } progress{this, &job, 0, {}};
    if (!want_words) {
      params.new_segment_callback = [](whisper_context*, whisper_state*, int, void* value) {
        auto* p = static_cast<Progress*>(value);
        p->published = p->self->publish_segments(*p->job, p->published, p->unfinished);
      };
      params.new_segment_callback_user_data = &progress;
    }
    const int rc = whisper_full(context, params, job.pcm.data(), static_cast<int>(job.pcm.size()));
    // -7 = that regrow still failed (memory taken meanwhile): whisper.cpp has freed the context's state but kept the
    // pointer, so using or freeing the context would touch freed memory. shortcut: its weights leak, then reload.
    if (rc == -7) {
      (void)(context == words_context_.get() ? words_context_ : context_).release();
      beams = 1;
    } else if (rc == 0 && whisper_full_n_segments(context) > 0) {  // the decoder ran, so the cache holds this many
      beams = std::max(beams, decoders);
    }
    if (const auto status = job.result(); status != MM_OK)
      return Status::Error(status, "Whisper transcription cancelled or expired");
    if (rc != 0) return Status::Error(MM_ERR_TRANSCRIPTION_FAILED, "whisper_full returned " + std::to_string(rc));
    if (!want_words) {
      // Silence gives one empty transcript, as before.
      if (publish_segments(job, progress.published, progress.unfinished) == 0) {
        EventRecord empty;
        empty.kind = MM_EVENT_TRANSCRIPT;
        empty.is_final = 1;
        sink_->publish(job.id, std::move(empty));
      }
      return Status::Ok();
    }
    const int language_id = whisper_full_lang_id(context);
    const char* language = language_id >= 0 ? whisper_lang_str(language_id) : nullptr;
    const std::string metadata = language ? "\"language\":" + vc::json::quote(language) : std::string();
    const int64_t audio_end = static_cast<int64_t>(job.pcm.size()) * 100 / kSampleRate;
    std::vector<EventRecord> aligned;
    int64_t previous = 0;
    std::string unfinished, unfinished_word;
    const int count = whisper_full_n_segments(context);
    for (int i = 0; i < count; ++i) {
      EventRecord result;
      result.kind = MM_EVENT_TRANSCRIPT;
      result.is_final = 1;
      result.segment_index = i;
      result.text = complete_characters(unfinished, whisper_full_get_segment_text(context, i));
      result.t0_ms = 10 * whisper_full_get_segment_t0(context, i);
      result.t1_ms = 10 * whisper_full_get_segment_t1(context, i);
      result.fields_json = '{' + metadata + (metadata.empty() ? "" : ",") + "\"words\":" +
          aligned_words(context, i, language, audio_end, &previous, unfinished_word) + '}';
      aligned.push_back(std::move(result));
    }
    for (auto& segment : aligned) sink_->publish(job.id, std::move(segment));
    return Status::Ok();
  }

  void work() {
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        active_ = job.get();
      }
      const auto cancelled = job->result();
      Status status;
      if (cancelled != MM_OK) {
        status = Status::Error(cancelled, "Whisper transcription cancelled or expired");
      } else {
        try {
          status = transcribe(*job);
        } catch (const std::exception& error) {
          status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
        } catch (...) {
          status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, "Whisper transcription failed");
        }
      }
      {
        std::lock_guard lock(mutex_);
        active_ = nullptr;
      }
      EventRecord done;
      done.kind = MM_EVENT_DONE;
      done.status = status.code;
      if (!status.ok()) {
        done.has_error = true;
        vc::fill_error(status, &done.error);
      }
      sink_->publish(job->id, std::move(done));
    }
  }

  EventSink* sink_;
  Options options_;
  ModelSource source_;
  std::shared_ptr<Mapping> mapping_, words_mapping_;  // declared before the contexts: unmapped after whisper_free
  bool aligns_ = false;                               // the main context gives word timestamps
  Context context_;
  const int n_vocab_;  // says which languages the model has
  Context words_context_{nullptr, whisper_free};  // worker thread only
  int beams_ = 1, words_beams_ = 1;               // decoders each context's KV cache holds; worker thread only
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<uint64_t, std::shared_ptr<Job>> streams_;
  Job* active_ = nullptr;
  bool stopping_ = false;
  std::thread worker_;
};
}  // namespace

Status load_ggml(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  try {
    auto options = read_options(ctx.options_json);
    options.short_audio_context = options.short_audio_context && ctx.device_kind == MM_DEVICE_METAL;
    *out = std::make_unique<Instance>(ctx, options);
    return Status::Ok();
  } catch (const std::invalid_argument& error) {
    return Status::Error(MM_ERR_INVALID_ARGUMENT, error.what());
  } catch (const std::exception& error) {
    return Status::Error(MM_ERR_NO_BACKEND, error.what());
  }
}
}  // namespace vc::whisper
