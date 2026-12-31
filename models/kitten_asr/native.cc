#include "runtime.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>

#include "native_result.h"
#include "vc/audio.h"

namespace vc::kitten_asr {
namespace {

constexpr int kSampleRate = 16000;
constexpr int kMinimumSamples = 8000;
constexpr int kMaxNewTokens = 448;
constexpr size_t kCutRadius = 5 * kSampleRate;  // a cut is at most this far from the chunk length, and no chunk is shorter

std::runtime_error kasr_error(std::string_view operation) {
  const char* error = kasr_last_error();
  return std::runtime_error(std::string(operation) + ": " + (error && *error ? error : "native engine failed"));
}

json::Value parse_object(std::string_view input, std::string_view source) {
  json::Value value;
  std::string error;
  if (!json::parse(input, &value, &error) || !value.is_object())
    throw std::runtime_error("Invalid KittenASR " + std::string(source) + (error.empty() ? "" : ": " + error));
  return value;
}

json::Value read_manifest(const std::filesystem::path& pack) {
  const auto path = pack / "manifest.json";
  if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) > 65536)
    throw std::runtime_error("Expected a native KittenASR GGUF pack with manifest.json");
  std::ifstream input(path);
  return parse_object(std::string(std::istreambuf_iterator<char>(input), {}), "manifest");
}

bool matches_device(const json::Value& device, int32_t kind) {
  auto description = device.string_or("name", "") + " " + device.string_or("description", "");
  for (char& c : description) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (kind == MM_DEVICE_CPU) return device.bool_or("is_cpu", description.starts_with("cpu"));
  if (!device.bool_or("is_gpu", true)) return false;
  if (kind == MM_DEVICE_METAL) return description.starts_with("mtl") ||
                                       description.find("metal") != std::string::npos;
  if (kind == MM_DEVICE_CUDA) return description.starts_with("cuda") ||
                                     description.find("nvidia") != std::string::npos;
  if (kind == MM_DEVICE_HIP) return description.starts_with("rocm") ||
                                    description.find("radeon") != std::string::npos;
  return kind == MM_DEVICE_VULKAN && description.starts_with("vulkan");
}

bool has_device(const json::Value& info, int32_t kind) {
  if (kind == MM_DEVICE_CPU) return true;
  const auto* devices = info.get("devices");
  return devices && devices->is_array() &&
      std::any_of(devices->arr.begin(), devices->arr.end(), [kind](const auto& device) {
        return matches_device(device, kind);
      });
}

bool supports_packed_types(const json::Value& info, const json::Value* types, int32_t kind) {
  if (!kasr_has_packed_weights()) return false;
  // Old converter manifests only promised packed CPU operation. Never interpret
  // a missing per-type declaration as proof of accelerator compatibility.
  if (!types) return kind == MM_DEVICE_CPU;
  if (!types->is_array() || types->arr.empty()) return false;
  const auto* devices = info.get("devices");
  if (!devices || !devices->is_array()) return false;
  bool found = false;
  for (const auto& device : devices->arr) {
    if (!matches_device(device, kind)) continue;
    found = true;
    const auto* supported = device.get("packed_types");
    if (!supported || !supported->is_array()) return false;
    for (const auto& type : types->arr) {
      if (!type.is_number() || type.num < 44 || type.num > 47 || std::floor(type.num) != type.num ||
          std::none_of(supported->arr.begin(), supported->arr.end(), [&type](const auto& value) {
            return value.is_number() && value.num == type.num;
          })) return false;
    }
  }
  return found;
}

json::Value info(kasr_ctx* engine) {
  const char* value = kasr_info(engine);
  if (!value) throw kasr_error("Read KittenASR device information");
  return parse_object(value, "device information");
}

int32_t thread_count(const json::Value& options, const char* key) {
  if (const auto* threads = options.get(key)) {
    if (!threads->is_number() || threads->num < 1 || threads->num > 256 ||
        std::floor(threads->num) != threads->num)
      throw std::invalid_argument(std::string("KittenASR ") + key + " must be an integer from 1 to 256");
    return static_cast<int32_t>(threads->num);
  }
  return 0;
}

bool stream_option(const json::Value& options, const char* key, const char* env_name, bool fallback) {
  if (const auto* value = options.get(key)) {
    if (!value->is_bool())
      throw std::invalid_argument(std::string("KittenASR ") + key + " must be a boolean");
    return value->b;
  }
  const char* value = std::getenv(env_name);
  return value ? std::strcmp(value, "1") == 0 : fallback;
}

kasr_load_tuning load_tuning(const json::Value& values) {
  auto tuning = kasr_default_load_tuning();
  if (!values.is_object()) throw std::invalid_argument("KittenASR native_tuning must be an object");
  for (const auto& [name, value] : values.obj) {
    if (!value.is_number() || !std::isfinite(value.num) || value.num < -1 || value.num > 2147483647 || std::floor(value.num) != value.num)
      throw std::invalid_argument("KittenASR native_tuning." + name + " must be an integer");
    const auto number = static_cast<int32_t>(value.num);
    if (name == "conv_group_chunks") tuning.conv_group_chunks = number;
    else if (name == "adaptive_ctx") tuning.adaptive_ctx = number;
    else if (name == "initial_ctx") tuning.initial_ctx = number;
    else if (name == "ctx_step") tuning.ctx_step = number;
    else if (name == "ubatch") tuning.ubatch = number;
    else if (name == "demand_encoder") tuning.demand_encoder = number;
    else throw std::invalid_argument("Unknown KittenASR native_tuning option: " + name);
  }
  return tuning;
}

size_t quiet_boundary(const std::vector<float>& samples, size_t start, size_t target) {
  constexpr size_t window = kSampleRate / 10;
  const size_t left = std::max(start, target - kCutRadius);
  const size_t right = std::min(samples.size() - kCutRadius, target + kCutRadius);
  if (right - left <= window) return target;

  double sum = 0.0;
  for (size_t i = left; i < left + window; ++i) sum += std::abs(samples[i]);
  double minimum = sum;
  size_t best = left;
  for (size_t offset = left + 1; offset + window <= right; ++offset) {
    sum += double(std::abs(samples[offset + window - 1])) - std::abs(samples[offset - 1]);
    if (sum < minimum) {
      minimum = sum;
      best = offset;
    }
  }
  const auto first = samples.begin() + best;
  const auto local_minimum = std::min_element(first, first + window, [](float a, float b) {
    return std::abs(a) < std::abs(b);
  });
  return size_t(local_minimum - samples.begin());
}

}  // namespace

Runtime::Runtime(const mm_model_desc& desc, std::string_view model, int32_t device_kind, bool enriched,
                 const json::Value& options) : enriched_(enriched) {
  if (kasr_api_version() != KASR_API_VERSION)
    throw std::runtime_error("Unsupported KittenASR native SDK API version");
  const std::filesystem::path pack(desc.pack);
  const auto manifest = read_manifest(pack);
  const auto* checkpoint = manifest.get("checkpoint");
  if (manifest.string_or("format", "") != "kitten-asr-gguf-v1" || !checkpoint || !checkpoint->is_object())
    throw std::runtime_error("Unsupported native KittenASR GGUF pack format");
  if (checkpoint->string_or("model", "") != "KittenML/" + std::string(model) ||
      (desc.revision && *desc.revision && checkpoint->string_or("revision", "") != desc.revision))
    throw std::runtime_error("KittenASR checkpoint does not match the requested model or revision");
  if (const auto* quantization = options.get("checkpoint_quantization")) {
    if (!quantization->is_string() ||
        (quantization->str != "none" && quantization->str != "int2" &&
         quantization->str != "int4" && quantization->str != "int8"))
      throw std::invalid_argument("Invalid KittenASR checkpoint_quantization");
    if (checkpoint->string_or("quantization", "") != quantization->str)
      throw std::runtime_error("KittenASR checkpoint does not match the requested quantization");
  }
  if (const auto path = options.string_or("voice_detector", ""); !path.empty()) detector_ = VoiceDetector::load(path);
  const auto* converter = manifest.get("converter");
  const bool packed = converter && converter->bool_or("packed", false);
  const auto decoder = pack / "decoder.gguf";
  const auto encoder = pack / "encoder.gguf";
  if (!std::filesystem::is_regular_file(decoder) || !std::filesystem::is_regular_file(encoder))
    throw std::runtime_error("Expected decoder.gguf and encoder.gguf in the native KittenASR pack");

  if (!kasr_backend_init(nullptr, nullptr)) throw kasr_error("Initialize KittenASR backends");
  const auto available = info(nullptr);
  if (!has_device(available, device_kind))
    throw std::runtime_error("KittenASR native SDK did not register the requested accelerator");
  if (packed && !supports_packed_types(available, converter->get("packed_types"), device_kind))
    throw std::runtime_error("Prepare the KittenASR pack for the requested backend; this SDK cannot load its packed weight types there");
  auto params = kasr_default_params();
  const char* thread_cap = std::getenv("KITTEN_ASR_GPU_THREAD_CAP");
  if (const auto count = thread_count(options, "threads")) {
    params.n_threads = params.n_threads_batch = count;
  } else if (thread_cap && *thread_cap && (device_kind == MM_DEVICE_CUDA || device_kind == MM_DEVICE_HIP)) {
    // An explicit GPU cap may resolve the otherwise implicit worker count.
    params.n_threads = params.n_threads_batch = 0;
  }
  if (const auto count = thread_count(options, "threads_batch")) params.n_threads_batch = count;
  params.use_gpu = device_kind != MM_DEVICE_CPU;
  // The warm-up decode transcribes a second of silence before the model is ready. A GPU compiles its kernels then; on a
  // CPU it delays the start by more than it saves the first request.
  params.warmup = options.bool_or("warmup", params.use_gpu != 0);
  if (device_kind == MM_DEVICE_METAL) parallel_chunks_ = 1;  // not measured there yet
  params.audio_window = 0;  // The pinned publisher uses whole-clip SDPA for one clip.
  const auto decoder_utf8 = decoder.u8string();
  const auto encoder_utf8 = encoder.u8string();
  const auto* decoder_path = reinterpret_cast<const char*>(decoder_utf8.c_str());
  const auto* encoder_path = reinterpret_cast<const char*>(encoder_utf8.c_str());
  if (const auto* tuning_options = options.get("native_tuning")) {
    const auto tuning = load_tuning(*tuning_options);
    engine_.reset(kasr_load_with_tuning(decoder_path, encoder_path, &params, &tuning));
  } else {
    engine_.reset(kasr_load(decoder_path, encoder_path, &params));
  }
  if (!engine_) throw kasr_error("Load native KittenASR");
  auto resolved = info(engine_.get());
  if (resolved.number_or("use_gpu", -1) != params.use_gpu)
    throw std::runtime_error("KittenASR did not select the requested device for inference");
  if (resolved.number_or("audio_window", -1) != params.audio_window)
    throw std::runtime_error("KittenASR did not select whole-clip audio attention");
  prioritize_final_ = stream_option(options, "stream_sched", "KITTEN_ASR_STREAM_SCHED", false);
  preempt_snapshot_ = stream_option(options, "stream_preempt", "KITTEN_ASR_STREAM_PREEMPT", false);
  if (!kasr_set_stream_preempt(engine_.get(), preempt_snapshot_ ? 1 : 0))
    throw kasr_error("Configure native KittenASR stream preemption");
  resolved = info(engine_.get());
  json::Value scheduled;
  scheduled.type = json::Value::Type::Bool;
  scheduled.b = prioritize_final_;
  resolved.obj.push_back({"stream_sched", scheduled});
  std::fprintf(stderr, "KittenASR native %s\n", json::dump(resolved).c_str());
}

json::Value Runtime::transcribe(const std::vector<float>& pcm, int32_t rate, const std::string& hint,
                                const std::string& prompt, const std::string& reference, double max_chunk_sec,
                                int32_t parallel_chunks,
                                const std::function<bool()>& cancelled, int64_t stream_id,
                                const std::function<void(const std::string&)>& partial,
                                std::vector<int32_t>* stream_draft,
                                const std::function<void(const json::Value&, int64_t)>& chunk_done) const {
  if (stream_id != 0 && max_chunk_sec > 0)
    throw std::invalid_argument("KittenASR streaming does not support chunking");
  const auto language = canonical_language(hint);
  if (!language) return decode_error("Unsupported KittenASR language: " + hint, true);

  const auto loudest = std::max_element(pcm.begin(), pcm.end(), [](float a, float b) {
    return std::abs(a) < std::abs(b);
  });
  const float peak = loudest == pcm.end() ? 0.0f : std::abs(*loudest);
  // The decoder can invent words on digital silence. Keep even the quietest nonzero signal.
  if (peak == 0.0f) return {};
  std::vector<float> prepared;
  const std::vector<float>* input = &pcm;
  if (rate != kSampleRate || peak > 1.0f || pcm.size() < kMinimumSamples) {
    prepared = vc::resample(pcm, rate, kSampleRate);
    if (rate != kSampleRate || peak > 1.0f) {
      float normalized_peak = 1.0f;
      for (const float sample : prepared)
        normalized_peak = std::max(normalized_peak, std::abs(sample));
      if (normalized_peak > 1.0f)
        for (float& sample : prepared) sample /= normalized_peak;
    }
    prepared.resize(std::max<size_t>(prepared.size(), kMinimumSamples), 0.0f);
    input = &prepared;
  }

  const ChatText chat = chat_text(prompt, reference, *language, enriched_);
  std::vector<float> padded;
  const auto ask = [&](size_t start, size_t end, const ChatText& chat, std::string_view asked, int64_t stream,
                       std::vector<int32_t>* draft) {
    if (cancelled()) throw std::runtime_error("KittenASR request cancelled between chunks");
    const float* samples = input->data() + start;
    size_t count = end - start;
    if (count < kMinimumSamples) {
      padded.assign(samples, samples + count);
      padded.resize(kMinimumSamples, 0.0f);
      samples = padded.data();
      count = padded.size();
    }
    kasr_result result{};
    struct Progress {
      kasr_ctx* engine;
      const std::function<bool()>& cancelled;
      std::function<void(const int32_t*, int32_t)> emit;
      std::exception_ptr error;
      int32_t last = 0;
    } progress{engine_.get(), cancelled, {}, {}, 0};
    if (partial) {
      progress.emit = [&](const int32_t* tokens, int32_t count) {
        const char* output = kasr_detokenize(progress.engine, tokens, count);
        if (!output) return;
        std::string raw(output);
        // Token pieces can split a UTF-8 character. Wait for the remaining bytes before publishing.
        if (!raw.empty()) {
          size_t lead = raw.size() - 1;
          while (lead > 0 && (static_cast<unsigned char>(raw[lead]) & 0xc0) == 0x80) --lead;
          const auto byte = static_cast<unsigned char>(raw[lead]);
          const size_t width = byte < 0x80 ? 1 : byte < 0xe0 ? 2 : byte < 0xf0 ? 3 : 4;
          if (raw.size() - lead < width) raw.resize(lead);
        }
        // Automatic language detection starts with a metadata prefix. An unfinished tag isn't text.
        if (language->empty() && raw.find("<asr_text>") == std::string::npos) return;
        if (enriched_) {
          const size_t open = raw.rfind('[');
          if (open != std::string::npos && raw.find(']', open) == std::string::npos) raw.resize(open);
        }
        const auto text = decode_result(raw, *language, reference, enriched_).string_or("text", "");
        if (!only_prompt(text, asked, true)) partial(text);  // the start of an echo is not shown
      };
    }
    const auto callback = [](const int32_t* tokens, int32_t count, void* user) -> int32_t {
      auto& state = *static_cast<Progress*>(user);
      try {
        if (state.cancelled()) return 0;
        // The decoder checks cancellation each step. Format only periodic transcript updates.
        if (state.emit && count > 0 && (state.last == 0 || count - state.last >= 3)) {
          state.last = count;
          state.emit(tokens, count);
        }
        return 1;
      } catch (...) {
        state.error = std::current_exception();
        return 0;
      }
    };
    const auto decoded = kasr_transcribe_progress(engine_.get(), samples, static_cast<int32_t>(count),
        chat.head.c_str(), chat.tail.c_str(), draft ? draft->data() : nullptr,
        draft ? static_cast<int32_t>(draft->size()) : 0, kMaxNewTokens,
        stream, callback, &progress, &result);
    if (progress.error) std::rethrow_exception(progress.error);
    if (!decoded) throw kasr_error("Transcribe with native KittenASR");
    if (result.finish == 2) return decode_error("KittenASR decoder context exhausted");
    if (draft) {
      if (result.n_tokens > 0) draft->assign(result.tokens, result.tokens + result.n_tokens);
      else draft->clear();
    }
    return decode_result(result.text ? result.text : "", *language, reference, enriched_);
  };
  // An answer that is only the prompt may be an echo. The audio is then asked about again without the prompt, which
  // still writes down somebody who did say those words.
  const auto echo = [&](const json::Value& part) { return only_prompt(part.string_or("text", ""), prompt); };
  const auto infer = [&](size_t start, size_t end) {
    auto part = ask(start, end, chat, prompt, stream_id, stream_draft);
    if (!echo(part)) return part;
    return ask(start, end, chat_text("", reference, *language, enriched_), "", 0, nullptr);
  };

  // Given noise or near silence, the model invents words or writes the prompt. It is not asked about audio that has
  // no voice in it.
  const auto heard = [&](size_t start, size_t end) {
    return !detector_ || detector_->hears(std::span<const float>(*input).subspan(start, end - start));
  };
  const size_t chunk_size = max_chunk_sec > 0 ? size_t(max_chunk_sec * kSampleRate) : input->size();
  if (input->size() <= chunk_size) return heard(0, input->size()) ? infer(0, input->size()) : json::Value{};
  std::vector<std::pair<size_t, size_t>> chunks;
  for (size_t start = 0; start < input->size(); start = chunks.back().second) {
    const size_t remaining = input->size() - start;
    chunks.emplace_back(start, remaining <= chunk_size + kCutRadius ? input->size() : quiet_boundary(*input, start, start + chunk_size));
  }

  // Advance several chunks in every decode step, unless the caller wants each chunk's text while it grows.
  std::vector<std::optional<json::Value>> parts(chunks.size());
  std::vector<size_t> spoken;  // the chunks the model is asked about
  for (size_t i = 0; i < chunks.size(); ++i)
    if (heard(chunks[i].first, chunks[i].second)) spoken.push_back(i);
    else parts[i] = decode_result("", *language, reference, enriched_);
  if (!parallel_chunks) parallel_chunks = parallel_chunks_;
  if (parallel_chunks > 1 && !partial && !spoken.empty()) {
    std::vector<const float*> samples;
    std::vector<int32_t> counts;
    for (const size_t i : spoken) {
      const auto [start, end] = chunks[i];
      samples.push_back(input->data() + start);
      counts.push_back(static_cast<int32_t>(end - start));
    }
    if (counts.back() < kMinimumSamples) {  // only the recording's last chunk can be this short
      padded.assign(samples.back(), samples.back() + counts.back());
      padded.resize(kMinimumSamples, 0.0f);
      samples.back() = padded.data();
      counts.back() = kMinimumSamples;
    }
    const std::vector<int32_t> budgets(spoken.size(), kMaxNewTokens);
    std::vector<kasr_result> results(spoken.size());
    const auto proceed = [](const int32_t*, int32_t, void* user) -> int32_t {
      return !(*static_cast<const std::function<bool()>*>(user))();
    };
    if (kasr_transcribe_batch_progress(engine_.get(), static_cast<int32_t>(spoken.size()), samples.data(),
                                       counts.data(), chat.head.c_str(), chat.tail.c_str(), budgets.data(), parallel_chunks,
                                       proceed, const_cast<std::function<bool()>*>(&cancelled), results.data())) {
      for (size_t i = 0; i < spoken.size(); ++i)
        parts[spoken[i]] = results[i].finish == 2
            ? decode_error("KittenASR decoder context exhausted")
            : decode_result(results[i].text ? results[i].text : "", *language, reference, enriched_);
    } else if (!cancelled()) {
      // Most often the memory for several chunks is missing. One chunk at a time needs none on top.
      std::fprintf(stderr, "KittenASR decodes this upload one chunk at a time: %s\n", kasr_last_error());
    }
  }
  for (size_t i = 0;; ++i) {
    auto part = parts[i] && !echo(*parts[i]) ? std::move(*parts[i]) : infer(chunks[i].first, chunks[i].second);
    if (part.get("error") || i + 1 == chunks.size()) return part;
    chunk_done(part, static_cast<int64_t>(chunks[i].second) * 1000 / kSampleRate);
  }
}

void Runtime::release_stream(int64_t stream_id) const {
  kasr_stream_release(engine_.get(), stream_id);
}

}  // namespace vc::kitten_asr
