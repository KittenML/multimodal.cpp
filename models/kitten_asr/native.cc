#include "runtime.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "native_result.h"
#include "vc/audio.h"

namespace vc::kitten_asr {
namespace {

constexpr int kSampleRate = 16000;
constexpr int kMinimumSamples = 8000;
constexpr int kMaxNewTokens = 448;
// GGML_TYPE_BF16 from the KASR SDK's ggml_type enum.
constexpr int32_t kBf16KvType = 30;
constexpr int32_t kProAudioWindow = 800;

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

bool has_device(const json::Value& info, int32_t kind) {
  if (kind == MM_DEVICE_CPU) return true;
  const auto* devices = info.get("devices");
  if (!devices || !devices->is_array()) return false;
  for (const auto& device : devices->arr) {
    auto description = device.string_or("name", "") + " " + device.string_or("description", "");
    for (char& c : description) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (kind == MM_DEVICE_METAL && (description.starts_with("mtl") ||
                                    description.find("metal") != std::string::npos)) return true;
    if (kind == MM_DEVICE_CUDA && (description.starts_with("cuda") ||
                                   description.find("nvidia") != std::string::npos)) return true;
    if (kind == MM_DEVICE_HIP && (description.starts_with("rocm") ||
                                  description.find("radeon") != std::string::npos)) return true;
    if (kind == MM_DEVICE_VULKAN && description.starts_with("vulkan")) return true;
  }
  return false;
}

json::Value info(kasr_ctx* engine) {
  const char* value = kasr_info(engine);
  if (!value) throw kasr_error("Read KittenASR device information");
  return parse_object(value, "device information");
}

int32_t thread_count(const json::Value& options) {
  if (const auto* threads = options.get("threads")) {
    if (!threads->is_number() || threads->num < 1 || threads->num > 256 ||
        std::floor(threads->num) != threads->num)
      throw std::invalid_argument("KittenASR threads must be an integer from 1 to 256");
    return static_cast<int32_t>(threads->num);
  }
  return 0;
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
  const bool pro = model == "kitten-asr-pro-enhanced";
  if (pro && (!desc.revision || !*desc.revision))
    throw std::runtime_error("KittenASR Pro requires an explicit checkpoint revision");
  const auto* converter = manifest.get("converter");
  const bool packed = converter && converter->bool_or("packed", false);
  if (packed && (device_kind != MM_DEVICE_CPU || !kasr_has_packed_weights()))
    throw std::runtime_error("Prepare the KittenASR pack for the requested backend; this SDK cannot load packed weights there");
  const auto decoder = pack / "decoder.gguf";
  const auto encoder = pack / "encoder.gguf";
  if (!std::filesystem::is_regular_file(decoder) || !std::filesystem::is_regular_file(encoder))
    throw std::runtime_error("Expected decoder.gguf and encoder.gguf in the native KittenASR pack");

  if (!kasr_backend_init(nullptr, nullptr)) throw kasr_error("Initialize KittenASR backends");
  if (!has_device(info(nullptr), device_kind))
    throw std::runtime_error("KittenASR native SDK did not register the requested accelerator");
  auto params = kasr_default_params();
  if (const auto count = thread_count(options)) params.n_threads = params.n_threads_batch = count;
  params.use_gpu = device_kind != MM_DEVICE_CPU;
  // Pro uses BF16 KV and independent eight-second encoder attention blocks.
  params.audio_window = pro ? kProAudioWindow : 0;
  if (pro) params.kv_type = kBf16KvType;
  const auto decoder_utf8 = decoder.u8string();
  const auto encoder_utf8 = encoder.u8string();
  engine_.reset(kasr_load(reinterpret_cast<const char*>(decoder_utf8.c_str()),
                          reinterpret_cast<const char*>(encoder_utf8.c_str()), &params));
  if (!engine_) throw kasr_error("Load native KittenASR");
  const auto resolved = info(engine_.get());
  if (resolved.number_or("use_gpu", -1) != params.use_gpu)
    throw std::runtime_error("KittenASR did not select the requested device for inference");
  if (resolved.number_or("audio_window", -1) != params.audio_window)
    throw std::runtime_error("KittenASR did not select the requested audio attention window");
  if (pro && resolved.number_or("kv_type", -1) != params.kv_type)
    throw std::runtime_error("KittenASR Pro did not select BF16 KV");
  std::fprintf(stderr, "KittenASR native %s\n", json::dump(resolved).c_str());
}

json::Value Runtime::transcribe(const std::vector<float>& pcm, int32_t rate, const std::string& hint,
                                const std::string& prompt, double max_chunk_sec,
                                const std::function<bool()>& cancelled) const {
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
  std::vector<float> padded;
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
    kasr_result result{};
    if (!kasr_transcribe(engine_.get(), samples, static_cast<int32_t>(count), head.c_str(), tail.c_str(),
                         nullptr, 0, kMaxNewTokens, &result))
      throw kasr_error("Transcribe with native KittenASR");
    if (result.finish == 2) return decode_error("KittenASR decoder context exhausted");
    return decode_result(result.text ? result.text : "", *language, prompt, enriched_);
  };

  const size_t chunk_size = max_chunk_sec > 0 ? size_t(max_chunk_sec * kSampleRate) : input->size();
  if (input->size() <= chunk_size) return infer(0, input->size());
  std::string stitched, detected, previous_language;
  for (size_t start = 0; start < input->size();) {
    const size_t remaining = input->size() - start;
    const size_t end = remaining <= chunk_size ? input->size() : quiet_boundary(*input, start, start + chunk_size);
    auto part = infer(start, end);
    if (part.get("error")) return part;
    stitched += part.string_or(enriched_ ? "enrich_text" : "text", "");
    const auto current_language = part.string_or("language", "");
    if (!current_language.empty() && current_language != previous_language) {
      if (!detected.empty()) detected += ',';
      detected += current_language;
      previous_language = current_language;
    }
    start = end;
  }
  return transcription_result(stitched, detected, prompt, enriched_);
}

}  // namespace vc::kitten_asr
