#include "buffered_media_queue.h"
#include "flux2_klein.h"
#include "flux_image_3_text.h"
#include "latent_preview.h"
#include "offload_option.h"
#include "png_encode.h"
#include "repaint_picture.h"
#include "util.h"

#include <ggml-backend.h>
#include <gguf.h>
#include "ggml_cpu_backend.h"
#include <png.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>

namespace vc {
namespace {

using Device = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

Device open_device(const std::string& name, int threads) {
  if (threads < 1 || threads > 128) throw std::invalid_argument("invalid FLUX.2 thread count");
  media::load_backends();
  Device result(ggml_backend_init_by_name(name.c_str(), nullptr), &ggml_backend_free);
  if (!result) throw std::runtime_error("FLUX.2 device is unavailable " + name);
  if (media::is_cpu_backend(result.get())) media::set_cpu_threads(result.get(), threads);
  return result;
}

// RGBA of any size up to 8192 a side; the pipeline resizes and crops as the publisher does.
media::QwenImage21Reference read_png(const std::string& bytes) {
  png_image png{};
  png.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&png, bytes.data(), bytes.size())) throw std::invalid_argument(png.message);
  const std::unique_ptr<png_image, decltype(&png_image_free)> release(&png, &png_image_free);
  if (png.width < 64 || png.width > 8192 || png.height < 64 || png.height > 8192)
    throw std::invalid_argument("FLUX.2 references must have sides from 64 to 8192");
  png.format = PNG_FORMAT_RGBA;
  png.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;  // 16-bit with no gamma chunk is sRGB, not linear light
  media::QwenImage21Reference image{{int(png.width), int(png.height)}, std::vector<uint8_t>(PNG_IMAGE_SIZE(png))};
  if (!png_image_finish_read(&png, nullptr, image.rgba.data(), 0, nullptr)) throw std::invalid_argument(png.message);
  return image;
}

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_flux2_request", std::move(detail), std::move(field));
}

// The size of a model file on the device. A Radeon GPU has no kernels for FP8 and NVFP4, which are unpacked to BF16 there.
size_t loaded_bytes(const std::string& path, bool unpacks) {
  std::error_code error;
  auto bytes = std::filesystem::file_size(path, error);
  if (error) return 0;  // a directory of safetensors is left to the load to report
  ggml_context* tensors = nullptr;
  gguf_context* file = unpacks ? gguf_init_from_file(path.c_str(), {true, &tensors}) : nullptr;
  for (auto* tensor = file ? ggml_get_first_tensor(tensors) : nullptr; tensor; tensor = ggml_get_next_tensor(tensors, tensor))
    if (tensor->type == GGML_TYPE_F8_E4M3 || tensor->type == GGML_TYPE_NVFP4)
      bytes += size_t(ggml_nelements(tensor)) * 2 - ggml_nbytes(tensor);
  gguf_free(file);
  ggml_free(tensors);
  return bytes;
}

// Whether the text encoder has to stream for the model to run at all. On Metal (a 16 GB Mac): the model's files and 2 GiB
// of working memory exceed what Metal lets this process use. Metal shares the host's memory, so everything it keeps is
// wired and the request fails past that. On an NVIDIA GPU: the files alone, with 512 MiB for any request at all, exceed
// its free memory, so no request could run with every weight on it.
bool short_of_memory(const json& assets, const std::string& device, bool automatic) {
  media::load_backends();
  auto* found = ggml_backend_dev_by_name(device.c_str());
  auto* registry = found ? ggml_backend_dev_backend_reg(found) : nullptr;
  const std::string_view kind = registry ? ggml_backend_reg_name(registry) : "";
  if (kind != "MTL" && kind != "CUDA" && !(automatic && kind == "ROCm")) return false;
  size_t free = 0, total = 0, needed = kind == "CUDA" ? size_t(512) << 20 : size_t(2) << 30;
  ggml_backend_dev_memory(found, &free, &total);
  for (const char* part : {"diffusion", "text", "vae"}) needed += loaded_bytes(assets.at(part).get<std::string>(), kind == "ROCm");
  return needed > free;
}

// A Mac or an NVIDIA GPU that is too small for the whole model streams the text encoder, and with "auto" a Radeon GPU too.
// Denoiser blocks follow on an NVIDIA GPU that is still short (lent_blocks.h), except with "none".
json flux2_options(const json& options, const json& assets) {
  const auto device = options.value("device", "CUDA0");
  auto result = flux2_offload(options, short_of_memory(assets, device, parse_offload(options).mode == Offload::Mode::automatic));
  if (result.value("told_slower", false) && device.starts_with("CUDA"))
    std::fprintf(stderr, "note: FLUX.2 does not fit in the free GPU memory: part of it waits in system memory and is "
                         "copied in while it runs, which is slower\n");
  return result;
}

media::Flux2KleinOptions klein_options(const json& options, ggml_backend* image_backend,
                                       const decltype(media::Flux2KleinOptions::tokenizer)& tokenizer) {
  media::Flux2KleinOptions result;
  result.tokenizer = tokenizer;
  result.stream_text = options.value("stream_text", result.stream_text);
  result.pin_text_weights = parse_offload(options).mode == Offload::Mode::budget
                                ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(image_backend)) != nullptr
                                : options.value("pin_text_weights", result.pin_text_weights);
  result.text_float32 = options.value("text_float32", result.text_float32);
  result.direct_vae_decode = options.value("direct_vae_decode", result.direct_vae_decode);
  result.direct_vae_encode = options.value("direct_vae_encode", result.direct_vae_encode);
  result.float16_sums = options.value("float16_sums", result.float16_sums);
  result.fused_kernels = options.value("fused_kernels", result.fused_kernels);
  result.text_layers = options.value("text_layers", result.text_layers);
  const auto offload = parse_offload(options);
  result.lend_blocks = offload.mode != Offload::Mode::none;
  result.budget_bytes = size_t(offload.budget_mib) << 20;
  result.told = options.value("told_slower", false);
  return result;
}

class Flux2KleinBackend final : public Backend {
 public:
  Flux2KleinBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())),
        tokenizer_(std::async(std::launch::async, media::FluxImage3Text::read_tokenizer,
                              std::filesystem::path(config.at("assets").at("text").get<std::string>()))),
        options_(flux2_options(config.value("options", json::object()), config.at("assets"))),
        device_(options_.value("device", "CUDA0")), image_backend_(open_device(device_, options_.value("threads", 6))),
        text_backend_(open_device(options_.value("stream_text", false) ? std::string("CPU") : options_.value("text_device", device_),
                                  options_.value("threads", 6))),
        runtime_(config.at("assets").at("diffusion").get<std::string>(), config.at("assets").at("text").get<std::string>(),
                 config.at("assets").at("vae").get<std::string>(), image_backend_.get(), text_backend_.get(),
                 klein_options(options_, image_backend_.get(), tokenizer_)),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~Flux2KleinBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "flux2-klein"}, {"task", "image"}, {"device", device_}, {"reference_image", true}};
  }
  bool takes_preview() const override { return true; }
  bool takes_mask() const override { return true; }
  json stats() override { return json::object(); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "the distilled FLUX.2 Klein backend does not accept this setting");
      }
    }
    if (auto error = validate(settings)) return error;
    if (!request.reference.empty()) request.image_references.insert(request.image_references.begin(), std::move(request.reference));
    if (request.preview && !request.image_references.empty()) return invalid("preview", "previews require text to image");
    if (request.image_references.size() > 10) return invalid("image", "FLUX.2 Klein accepts up to ten references");
    std::vector<media::QwenImage21Reference> references;
    try {
      for (const auto& bytes : request.image_references) {
        references.push_back(read_png(bytes));
        const auto [width, height] = references.back().extent;
        if (!media::flux2_klein_reference_size_ok(width, height)) return invalid("image", media::kFlux2KleinReferenceRule);
      }
    } catch (const std::exception& error) {
      return invalid("image", error.what());
    }
    media::QwenImage21Reference marks;  // no pixels: nothing is repainted
    if (request.mask.empty()) {
      settings["strength"] = nullptr;  // only inpainting has it; other edits run the whole schedule
    } else {
      if (references.empty()) return invalid("mask", "a mask needs a picture to repaint");
      try {
        marks = media::repaint_marks(read_png(request.mask));
      } catch (const std::exception& error) {
        return invalid("mask", error.what());
      }
      if (marks.extent.width != references[0].extent.width || marks.extent.height != references[0].extent.height)
        return invalid("mask", "the mask must have the size of the picture");
      if (settings.at("strength").is_null()) settings["strength"] = 0.8;
      const auto& sigmas = settings.at("sigmas");
      const int steps = sigmas.is_null() ? settings.at("steps").get<int>() : int(sigmas.size());
      if (media::repaint_first_step(steps, settings.at("strength")) >= steps)
        return invalid("strength", "strength leaves no denoising step: raise it or the steps");
    }
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, count = request.count, preview = request.preview, prompt = std::move(request.prompt), settings = std::move(settings),
                          references = std::move(references), marks = std::move(marks)]() mutable {
                           return queue_.images(count, settings, [&] { return generate(prompt, settings, references, marks, preview); });
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  static Error validate(const json& settings) {
    for (const char* field : {"width", "height"}) {
      const auto& value = settings.at(field);
      if (value.is_null()) continue;  // the first reference's size, else 1024
      if (!value.is_number_integer()) return invalid(field, "expected an integer dimension");
      const auto extent = value.get<int64_t>();
      if (extent < 64 || extent > 2048 || extent % 16)
        return invalid(field, "dimensions must have sides from 64 to 2048 and divisible by 16");
    }
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || steps.get<int64_t>() < 1 || steps.get<int64_t>() > 100)
      return invalid("steps", "expected an integer between 1 and 100");
    const auto& length = settings.at("max_sequence_length");
    if (!length.is_number_integer() || length.get<int64_t>() < 1 || length.get<int64_t>() > 4096)
      return invalid("max_sequence_length", "expected an integer between 1 and 4096");
    if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
    if (const auto& strength = settings.at("strength");
        !strength.is_null() && !(strength.is_number() && strength.get<double>() >= 0 && strength.get<double>() <= 1))
      return invalid("strength", "expected a number from 0 to 1");
    if (settings.at("guidance_scale") != 1) return invalid("guidance_scale", "the distilled checkpoint uses guidance scale 1");
    if (const auto& sigmas = settings.at("sigmas"); !sigmas.is_null()) {
      const auto in_range = [](const json& s) { return s.is_number() && s.get<double>() > 0 && s.get<double>() <= 1; };
      if (!sigmas.is_array() || sigmas.empty() || sigmas.size() > 100 || !std::all_of(sigmas.begin(), sigmas.end(), in_range))
        return invalid("sigmas", "expected 1 to 100 numbers above 0 and at most 1");
    }
    return {};
  }

  json generate(const std::string& prompt, const json& settings, const std::vector<media::QwenImage21Reference>& references,
                const media::QwenImage21Reference& marks, bool preview) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    const auto check_cancel = [this] {
      if (cancelled_.load()) throw std::runtime_error("FLUX.2 generation cancelled");
    };
    const auto sigmas = settings.at("sigmas").is_null() ? std::vector<float>{} : settings.at("sigmas").get<std::vector<float>>();
    media::Flux2KleinRequest request;
    request.prompt = prompt;
    if (!settings.at("width").is_null()) request.width = settings.at("width");
    if (!settings.at("height").is_null()) request.height = settings.at("height");
    request.steps = settings.at("steps");
    request.seed = settings.at("seed").get<uint64_t>();
    request.sigmas = sigmas;
    request.max_sequence_length = settings.at("max_sequence_length");
    request.references = references;
    if (!marks.rgba.empty()) {
      request.mask = &marks;
      request.strength = settings.at("strength");
    }
    // Comparisons with other engines start from the same latent: a raw FP32 [tokens, 128] file.
    std::vector<float> noise;
    if (const auto path = options_.value("benchmark_noise", ""); !path.empty()) {
      std::ifstream input(path, std::ios::binary);
      input.seekg(0, std::ios::end);
      noise.resize(input ? size_t(input.tellg()) / sizeof(float) : 0);
      input.seekg(0);
      if (noise.empty() || !input.read(reinterpret_cast<char*>(noise.data()), std::streamsize(noise.size() * sizeof(float))))
        throw std::runtime_error("could not read the FLUX.2 benchmark noise");
      request.noise = noise;
    }
    std::string picture;
    if (preview) request.preview = [&](std::span<const float> latent, media::QwenImage21Extent size) {
      picture = preview_png(latent.data(), latent.size() / kFluxPreview.channels, size.width, size.height, kFluxPreview);
    };
    request.step_done = [&](int step, int steps) { queue_.progress(step, steps, std::move(picture)); };
    const auto output = runtime_.generate(request, check_cancel);
    check_cancel();
    auto effective = identity_;
    effective.update(settings);
    if (sigmas.empty()) effective.erase("sigmas");
    if (settings.at("strength").is_null()) effective.erase("strength");
    effective["width"] = output.width;
    effective["height"] = output.height;
    effective["steps"] = sigmas.empty() ? request.steps : int(sigmas.size());
    effective["steps_run"] = output.steps;
    effective["model"] = name_;
    return {{"image_b64", base64(encode_png(output.rgb.data(), output.width, output.height, 3))}, {"format", "png"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  // Begun first: it takes a third of a second, and starting CUDA to ask for its free memory fits beside it.
  decltype(media::Flux2KleinOptions::tokenizer) tokenizer_;
  json options_;
  std::string device_;
  json defaults_{{"width", nullptr}, {"height", nullptr}, {"steps", 4}, {"guidance_scale", 1}, {"seed", 417},
                 {"sigmas", nullptr}, {"max_sequence_length", 512}, {"strength", nullptr}};
  Device image_backend_;
  Device text_backend_;
  media::Flux2Klein runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_flux2_klein_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<Flux2KleinBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
