#include "runtime.h"
#include "upload_windows.h"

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
#include <stdexcept>
#include <utility>

#include "native_result.h"
#include "vc/audio.h"

namespace vc::kitten_asr {
namespace {

constexpr int kSampleRate = 16000;
constexpr int kMinimumSamples = 8000;
constexpr int kMaxNewTokens = 448;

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

bool has_stream_diagnostic_override(int32_t device_kind) {
  for (const char* name : {"KITTEN_ASR_STREAM_SCHED", "KITTEN_ASR_STREAM_PREEMPT",
                          "KITTEN_ASR_STREAM_RESULT_CACHE", "KITTEN_ASR_STREAM_DRAFT",
                          "KITTEN_ASR_STREAM_CACHE", "KITTEN_ASR_RESYNC",
                          "KITTEN_ASR_CONV_GROUP_CHUNKS", "KITTEN_ASR_DEMAND_ENCODER"}) {
    if (std::getenv(name)) return true;
  }
  if (device_kind == MM_DEVICE_CPU) {
    for (const char* name : {"KITTEN_ASR_REPACK_RELEASE", "KITTEN_ASR_THREADPOOL", "KITTEN_ASR_POOL_PAUSE"}) {
      if (std::getenv(name)) return true;
    }
  } else {
    for (const char* name : {"KITTEN_ASR_GPU_THREAD_CAP", "KITTEN_ASR_GPU_DEMAND_DECODER",
                            "KITTEN_ASR_GPU_UBATCH", "KITTEN_ASR_GPU_DIRECT_LOAD",
                            "KITTEN_ASR_GPU_ADAPTIVE_CTX", "KITTEN_ASR_GPU_CTX_STEP",
                            "KITTEN_ASR_CONV_LAYOUT"}) {
      if (std::getenv(name)) return true;
    }
  }
  return false;
}

// Provisional normal selection for the measured legacy storage classes and
// actual resolved worker geometry. Other model/backend routes remain opt-in.
bool normal_stream_policy(std::string_view model, int32_t device_kind, bool packed,
                          const json::Value& checkpoint, const json::Value& resolved) {
  if (packed || checkpoint.string_or("quantization", "") != "none" ||
      !resolved.bool_or("stream_cache_on", false)) return false;
  const auto decoder = resolved.string_or("decoder_type", "");
  if (device_kind == MM_DEVICE_CPU && model == "kitten-asr-tiny") {
    return checkpoint.string_or("revision", "") == "bbb155ad3bc52af15d9b27fc89ed9065878d52d3" &&
        resolved.number_or("use_gpu", -1) == 0 && resolved.bool_or("cpu_tiny_q4_group_policy", false) &&
        decoder == "q4_K" && resolved.number_or("n_threads", 0) == 4 &&
        resolved.number_or("n_threads_batch", 0) == 4 && resolved.number_or("encoder_threads", 0) == 4;
  }
  if (device_kind == MM_DEVICE_HIP && model == "kitten-asr-medium-enhanced") {
    return checkpoint.string_or("revision", "") == "f29a5f182e92c172315e1f306fdf29b2a615c3ce" &&
        resolved.number_or("use_gpu", -1) == 1 && (decoder == "q4_K" || decoder == "q8_0") &&
        resolved.number_or("gpu_implicit_thread_cap", 0) == 8 &&
        resolved.bool_or("decoder_demand_outputs_requested", false) &&
        resolved.number_or("n_threads", 0) == 8 && resolved.number_or("n_threads_batch", 0) == 8 &&
        resolved.number_or("encoder_threads", 0) == 8 && resolved.number_or("adaptive_ctx", -1) == 0 &&
        resolved.number_or("n_ctx_limit", 0) == 2048 && resolved.number_or("n_batch", 0) == 512 &&
        resolved.number_or("gpu_ubatch", 0) == 512 && resolved.number_or("conv_group_chunks", 0) == -1 &&
        !resolved.bool_or("demand_encoder", true) && !resolved.bool_or("gpu_direct_load", true);
  }
  return false;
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
  constexpr size_t radius = 5 * kSampleRate;
  constexpr size_t window = kSampleRate / 10;
  const size_t left = std::max(start, target - radius);
  const size_t right = std::min(samples.size(), target + radius);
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
  if (const auto* slots = options.get("upload_batch_slots")) {
    if (model != "kitten-asr-medium-enhanced" || !slots->is_number() || !std::isfinite(slots->num) ||
        std::floor(slots->num) != slots->num || slots->num < 1 || slots->num > 255)
      throw std::invalid_argument("upload_batch_slots requires Medium Enhanced and an integer from 1 through 255");
    upload_batch_slots_ = static_cast<int32_t>(slots->num);
#ifndef MM_KITTEN_ASR_HAS_BATCH
    if (upload_batch_slots_ > 1)
      throw std::invalid_argument("The selected KittenASR SDK has no kasr_transcribe_batch capability");
#endif
  }
  if (const auto* quantization = options.get("checkpoint_quantization")) {
    if (!quantization->is_string() ||
        (quantization->str != "none" && quantization->str != "int2" &&
         quantization->str != "int4" && quantization->str != "int8"))
      throw std::invalid_argument("Invalid KittenASR checkpoint_quantization");
    if (checkpoint->string_or("quantization", "") != quantization->str)
      throw std::runtime_error("KittenASR checkpoint does not match the requested quantization");
  }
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
  if (const auto count = thread_count(options, "threads")) {
    params.n_threads = params.n_threads_batch = count;
  } else if (device_kind == MM_DEVICE_CUDA || device_kind == MM_DEVICE_HIP) {
    // No explicit user thread count. The SDK resolves its context-local
    // automatic choice after the actual decoder has been placed.
    params.n_threads = params.n_threads_batch = 0;
  }
  if (const auto count = thread_count(options, "threads_batch")) params.n_threads_batch = count;
  params.use_gpu = device_kind != MM_DEVICE_CPU;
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
  // An explicitly configured stream control keeps the individual diagnostic
  // flags independent. The provisional normal pair is selected only without
  // stream overrides or a separate context/memory experiment.
  const bool explicit_stream = options.get("stream_sched") || options.get("stream_preempt") ||
      options.get("native_tuning") || has_stream_diagnostic_override(device_kind);
  const bool normal = !explicit_stream && normal_stream_policy(model, device_kind, packed, *checkpoint, resolved);
  prioritize_final_ = stream_option(options, "stream_sched", "KITTEN_ASR_STREAM_SCHED", normal);
  preempt_snapshot_ = stream_option(options, "stream_preempt", "KITTEN_ASR_STREAM_PREEMPT", normal);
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
                                const std::string& prompt, double max_chunk_sec,
                                const std::function<bool()>& cancelled, int64_t stream_id,
                                const std::function<void(const std::string&)>& partial,
                                std::vector<int32_t>* stream_draft) const {
  if (stream_id != 0 && max_chunk_sec > 0)
    throw std::invalid_argument("KittenASR streaming does not support chunking");
  const auto language = canonical_language(hint);
  if (!language) return decode_error("Unsupported KittenASR language: " + hint, true);

  const auto loudest = std::max_element(pcm.begin(), pcm.end(), [](float a, float b) {
    return std::abs(a) < std::abs(b);
  });
  const float peak = loudest == pcm.end() ? 0.0f : std::abs(*loudest);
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

  const auto context = enriched_ ? "Reference Transcript: " + trim(prompt) + "\nEnriched Transcript:" : prompt;
  const std::string head = "<|im_start|>system\n" + context + "<|im_end|>\n<|im_start|>user\n";
  std::string tail = "<|im_end|>\n<|im_start|>assistant\n";
  if (!language->empty()) tail += "language " + *language + "<asr_text>";
  const bool cooperative = stream_id == 0 && bool(upload_dispatch_);
  const auto sdk_call = [&](auto&& call) {
    if (cooperative) upload_dispatch_(std::forward<decltype(call)>(call));
    else call();
  };
  std::vector<float> padded;
  std::string stitched, detected, previous_language;
  const auto infer = [&](size_t start, size_t end) {
    if (cancelled()) throw std::runtime_error("KittenASR request cancelled between chunks");
    const float* samples = input->data() + start;
    size_t count = end - start;
    if (count < kMinimumSamples) {
      padded.assign(samples, samples + count);
      padded.resize(kMinimumSamples, 0.0f);
      samples = padded.data();
      count = padded.size();
    }
    json::Value output;
    sdk_call([&] {
      if (cooperative && cancelled()) throw std::runtime_error("KittenASR request cancelled before SDK call");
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
          const auto part = decode_result(raw, *language, prompt, enriched_);
          const auto text = stitched + part.string_or(enriched_ ? "enrich_text" : "text", "");
          const auto current = transcription_result(text, detected, prompt, enriched_);
          partial(current.string_or("text", ""));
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
          head.c_str(), tail.c_str(), stream_draft ? stream_draft->data() : nullptr,
          stream_draft ? static_cast<int32_t>(stream_draft->size()) : 0, kMaxNewTokens,
          stream_id, callback, &progress, &result);
      if (progress.error) std::rethrow_exception(progress.error);
      if (!decoded) throw kasr_error("Transcribe with native KittenASR");
      if (result.finish == 2) {
        output = decode_error("KittenASR decoder context exhausted");
        return;
      }
      if (stream_draft) {
        if (result.n_tokens > 0) stream_draft->assign(result.tokens, result.tokens + result.n_tokens);
        else stream_draft->clear();
      }
      output = decode_result(result.text ? result.text : "", *language, prompt, enriched_);
    });
    return output;
  };

  const size_t chunk_size = max_chunk_sec > 0 ? size_t(max_chunk_sec * kSampleRate) : input->size();
  if (input->size() <= chunk_size) return infer(0, input->size());
  const auto append_window = [&](const json::Value& part) {
    stitched += part.string_or(enriched_ ? "enrich_text" : "text", "");
    const auto current_language = part.string_or("language", "");
    if (!current_language.empty() && current_language != previous_language) {
      if (!detected.empty()) detected += ',';
      detected += current_language;
      previous_language = current_language;
    }
  };
#ifdef MM_KITTEN_ASR_HAS_BATCH
  // Preserve periodic token updates when a progress callback is requested.
  // Only complete, independent upload windows without such callbacks are grouped.
  if (upload_batch_slots_ > 1 && stream_id == 0 && !partial && !stream_draft) {
    for (size_t start = 0; start < input->size();) {
      const auto windows = next_upload_group(start, input->size(), chunk_size,
          static_cast<size_t>(upload_batch_slots_), [&](size_t from, size_t target) {
            return quiet_boundary(*input, from, target);
          });
      if (cancelled()) throw std::runtime_error("KittenASR request cancelled between upload groups");
      if (windows.size() == 1) {
        auto part = infer(windows[0].start, windows[0].end);
        if (part.get("error")) return part;
        append_window(part);
      } else {
        const size_t count = windows.size();
        std::vector<const float*> waveforms(count);
        std::vector<int32_t> lengths(count), budgets(count, kMaxNewTokens);
        std::vector<std::vector<float>> padding(count);
        std::vector<kasr_result> results(count);
        for (size_t i = 0; i < count; ++i) {
          const auto& window = windows[i];
          const float* samples = input->data() + window.start;
          size_t length = window.end - window.start;
          if (length < kMinimumSamples) {
            padding[i].assign(samples, samples + length);
            padding[i].resize(kMinimumSamples, 0.0f);
            samples = padding[i].data();
            length = padding[i].size();
          }
          waveforms[i] = samples;
          lengths[i] = static_cast<int32_t>(length);
        }
        const auto n = static_cast<int32_t>(count);
        std::vector<std::optional<json::Value>> copied;
        sdk_call([&] {
          if (cooperative && cancelled()) throw std::runtime_error("KittenASR request cancelled before SDK batch");
          if (!kasr_transcribe_batch(engine_.get(), n, waveforms.data(), lengths.data(), head.c_str(), tail.c_str(),
                                     budgets.data(), n, results.data()))
            throw kasr_error("Transcribe KittenASR upload batch");
          if (cancelled()) throw std::runtime_error("KittenASR request cancelled after upload group");
          copied = materialize_upload_results(results, [&](const kasr_result& result) {
            return result.finish == 2 ? decode_error("KittenASR decoder context exhausted")
                : decode_result(result.text ? result.text : "", *language, prompt, enriched_);
          });
        });
        // Unstarted fallback may dispatch its own SDK task from this CPU worker.
        json::Value failure;
        const bool complete = consume_owned_upload_results(std::move(copied), [&](size_t i) {
          return infer(windows[i].start, windows[i].end);
        }, [&](json::Value part) {
          if (part.get("error")) {
            failure = std::move(part);
            return false;
          }
          append_window(part);
          return true;
        });
        if (!complete) return failure;
      }
      start = windows.back().end;
    }
    return transcription_result(stitched, detected, prompt, enriched_);
  }
#endif
  for (size_t start = 0; start < input->size();) {
    const size_t remaining = input->size() - start;
    const size_t end = remaining <= chunk_size ? input->size() : quiet_boundary(*input, start, start + chunk_size);
    auto part = infer(start, end);
    if (part.get("error")) return part;
    append_window(part);
    start = end;
  }
  return transcription_result(stitched, detected, prompt, enriched_);
}

void Runtime::release_stream(int64_t stream_id) const {
  kasr_stream_release(engine_.get(), stream_id);
}

}  // namespace vc::kitten_asr
