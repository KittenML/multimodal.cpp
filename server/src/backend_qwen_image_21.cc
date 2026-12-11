#include "offload_option.h"
#include "buffered_media_queue.h"
#include "qwen_image_21_pipeline.h"
#include "util.h"

#include <png.h>

#include <ggml-backend.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace vc {
namespace {

media::QwenImage21Reference decode_reference(const std::string& bytes) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size())) throw std::invalid_argument(image.message);
  const std::unique_ptr<png_image, decltype(&png_image_free)> release(&image, &png_image_free);
  if (image.width == 0 || image.height == 0 || image.width > 4096 || image.height > 4096)
    throw std::invalid_argument("Qwen Image reference PNG sides must be from 1 to 4096 pixels");
  image.format = PNG_FORMAT_RGBA;
  media::QwenImage21Reference reference{{int(image.width), int(image.height)}, std::vector<uint8_t>(PNG_IMAGE_SIZE(image))};
  if (!png_image_finish_read(&image, nullptr, reference.rgba.data(), 0, nullptr)) throw std::invalid_argument(image.message);
  return reference;
}

std::string encode_png(const std::vector<uint8_t>& rgba, int width, int height) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = width;
  image.height = height;
  image.format = PNG_FORMAT_RGBA;
  png_alloc_size_t size = 0;
  if (!png_image_write_to_memory(&image, nullptr, &size, 0, rgba.data(), 0, nullptr))
    throw std::runtime_error(image.message);
  std::string result(size, '\0');
  if (!png_image_write_to_memory(&image, result.data(), &size, 0, rgba.data(), 0, nullptr))
    throw std::runtime_error(image.message);
  result.resize(size);
  return result;
}

Error invalid(std::string field, std::string message) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_qwen_image_request", std::move(message), std::move(field));
}

// Shared offload option: stream the denoising blocks when the resident model does not fit.
// shortcut: resident need = the measured 1024x1024 streamed peak on an RTX 4090 (16,204 MiB) + 2 GiB for edit
// references + the whole transformer file (over-counts the two streamed block slots); re-measure if the pack changes.
// Blocks stream all-or-nothing (no partial residency yet).
bool qwen_stream_blocks(const json& options, const std::string& device, const std::filesystem::path& root) {
  const auto offload = parse_offload(options);
  if (offload.mode == Offload::Mode::none || device == "CPU") return false;
  if (!offload.streams()) return options.value("stream_denoise_blocks", false);
  ggml_backend_load_all();
  auto* dev = ggml_backend_dev_by_name(device.c_str());
  if (!dev) throw std::invalid_argument("Qwen Image device not found: " + device);
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(dev, &free, &total);
  std::error_code missing;
  const auto gguf = std::filesystem::file_size(root / "transformer.gguf", missing);
  const size_t need = (size_t(16'204) << 20) + (size_t(2) << 30) + (missing ? size_t(15) << 30 : size_t(gguf));
  const size_t budget = offload.mode == Offload::Mode::budget ? std::min(free, size_t(offload.budget_mib) << 20) : free;
  return need > budget;
}

class QwenImageBackend final : public Backend {
 public:
  QwenImageBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.at("identity")),
        noise_path_(config.value("options", json::object()).value("benchmark_noise", "")),
        device_(config.value("options", json::object()).value("device", "CPU")),
        runtime_(config.at("assets").at("root").get<std::string>(),
                 config.at("assets").value("shared_root", config.at("assets").at("root").get<std::string>()),
                 config.value("options", json::object()).value("threads", 4),
                 device_, true, device_ != "CPU", config.value("options", json::object()).value("discard_text_pages", false),
                 config.value("options", json::object()).value("stream_edit_text", false),
                 config.value("options", json::object()).value("accelerator_vision", false),
                 config.value("options", json::object()).value("stream_text_weights", false),
                 config.value("options", json::object()).value("cpu_blas", false),
                 qwen_stream_blocks(config.value("options", json::object()), device_, config.at("assets").at("root").get<std::string>()),
                 config.value("options", json::object()).value("cache_edit_prefix", false),
                 config.value("options", json::object()).value("transpose_attention_values", false),
                 config.value("options", json::object()).value("direct_vae_convolution", false),
                 config.value("options", json::object()).value("bf16_denoise_gemm", false),
                 config.value("options", json::object()).value("flash_attention", false)),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = check(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~QwenImageBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "qwen-image-21"}, {"task", "image"}, {"device", device_ == "CPU" ? "cpu" : device_},
            {"reference_image", true}};
  }
  json stats() override { return json::object(); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "this Qwen Image backend does not accept this setting");
      }
    }
    if (!request.reference.empty()) request.image_references.push_back(std::move(request.reference));
    if (request.image_references.size() > 10) return invalid("image", "Qwen Image accepts up to ten references");
    std::vector<media::QwenImage21Reference> references;
    size_t reference_tokens = 0;
    if (!request.image_references.empty()) {
      try {
        media::QwenImage21Extent last{};
        const int resolution = settings.at("output_resolution");
        for (const auto& bytes : request.image_references) {
          auto reference = decode_reference(bytes);
          last = media::qwen_image_21_reference_extent(reference.extent, resolution);
          reference_tokens += size_t(last.width / 16) * (last.height / 16);
          if (reference_tokens >= media::kQwenImage21MaxLatentTokens)
            return invalid("image", "Qwen Image edit exceeds the combined latent token limit");
          references.push_back(std::move(reference));
        }
        if (!request.settings.contains("width")) settings["width"] = last.width;
        if (!request.settings.contains("height")) settings["height"] = last.height;
      } catch (const std::invalid_argument& error) {
        return invalid("image", error.what());
      }
    } else if (request.settings.contains("output_resolution")) {
      if (!request.settings.contains("width")) settings["width"] = settings.at("output_resolution");
      if (!request.settings.contains("height")) settings["height"] = settings.at("output_resolution");
    }
    if (auto error = check(settings)) return error;
    const size_t target_tokens = size_t(settings.at("width").get<int>() / 16) * (settings.at("height").get<int>() / 16);
    if (target_tokens + reference_tokens > media::kQwenImage21MaxLatentTokens)
      return invalid("image", "Qwen Image edit exceeds the combined latent token limit");
    const auto deadline = request.deadline_ns;
    return queue_.submit(deadline, std::move(sink),
                         [this, prompt = std::move(request.prompt), settings = std::move(settings),
                          references = std::move(references)] {
                           return generate(prompt, settings, references);
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  static Error check(const json& settings) {
    for (const char* axis : {"width", "height"}) {
      const auto& value = settings.at(axis);
      if (!value.is_number_integer()) return invalid(axis, "dimensions must be integers");
      const auto size = value.get<int64_t>();
      if (size < 32 || size > 1024 || size % 32) return invalid(axis, "dimensions must be multiples of 32 from 32 to 1024");
    }
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || steps.get<int64_t>() < 1 || steps.get<int64_t>() > 100)
      return invalid("steps", "expected an integer between 1 and 100");
    const auto& guidance = settings.at("guidance_scale");
    if (!guidance.is_number() || !(guidance.get<double>() > 0 && guidance.get<double>() <= 100))
      return invalid("guidance_scale", "expected a positive number no greater than 100");
    const auto& negative = settings.at("negative_prompt");
    if (!negative.is_null() && !negative.is_string()) return invalid("negative_prompt", "expected a text value");
    const auto& resolution = settings.at("output_resolution");
    if (!resolution.is_number_integer() || resolution < 32 || resolution > 1024)
      return invalid("output_resolution", "expected an integer between 32 and 1024");
    return {};
  }

  json generate(const std::string& prompt, const json& settings,
                const std::vector<media::QwenImage21Reference>& references) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    const auto check_cancel = [this] {
      if (cancelled_.load()) throw std::runtime_error("Qwen Image generation cancelled");
    };
    const int width = settings.at("width"), height = settings.at("height"), steps = settings.at("steps");
    std::vector<float> noise;
    if (!noise_path_.empty()) {
      noise.resize(size_t(width / 16) * (height / 16) * 64);
      std::ifstream file(noise_path_, std::ios::binary);
      if (!file.read(reinterpret_cast<char*>(noise.data()), noise.size() * sizeof(float)) || file.peek() != EOF)
        throw std::runtime_error("invalid Qwen Image benchmark noise fixture");
    }
    const auto& negative = settings.at("negative_prompt");
    std::optional<std::string_view> negative_prompt;
    if (negative.is_string()) negative_prompt = negative.get_ref<const std::string&>();
    const auto guidance = negative_prompt ? settings.at("guidance_scale").get<float>() : 1.0f;
    auto image = runtime_.generate(prompt, width, height, steps, settings.at("seed").get<uint64_t>(), check_cancel,
                                   noise, references, settings.at("output_resolution").get<int>(), negative_prompt, guidance);
    check_cancel();
    auto effective = identity_;
    effective.update(settings);
    effective["guidance_scale"] = guidance;
    if (!negative_prompt) effective.erase("negative_prompt");
    if (references.empty()) effective.erase("output_resolution");
    effective["model"] = name_;
    effective["steps_run"] = steps;
    return {{"image_b64", base64(encode_png(image.rgba, width, height))},
            {"format", "png"}, {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json defaults_{{"width", 512}, {"height", 512}, {"steps", 12}, {"guidance_scale", 1}, {"seed", 417},
                 {"output_resolution", 1024}, {"negative_prompt", nullptr}};
  std::string noise_path_;
  std::string device_;
  media::QwenImage21Pipeline runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_qwen_image_21_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<QwenImageBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}
}  // namespace vc
