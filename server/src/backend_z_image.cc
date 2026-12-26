#include "buffered_media_queue.h"
#include "offload_option.h"
#include "png_encode.h"
#include "repaint_picture.h"
#include "util.h"
#include "z_image.h"

#include <ggml-backend.h>
#include <png.h>
#include "ggml_cpu_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace vc {
namespace {

using Device = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

Device open_device(const std::string& name, int threads) {
  if (threads < 1 || threads > 128) throw std::invalid_argument("invalid Z-Image thread count");
  ggml_backend_load_all();
  Device result(ggml_backend_init_by_name(name.c_str(), nullptr), &ggml_backend_free);
  if (!result) throw std::runtime_error("Z-Image device is unavailable " + name);
  if (media::is_cpu_backend(result.get())) media::set_cpu_threads(result.get(), threads);
  return result;
}

// Without the "offload" option, Metal streams what does not fit in its working set (a 16 GB Mac cannot hold the text
// encoder beside the transformer), and other devices keep every weight on the device.
int64_t offload_budget(const json& options, ggml_backend* device) {
  const auto offload = parse_offload(options);
  auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
  if (offload.mode == Offload::Mode::unset && registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL") return 0;
  return offload.runtime_budget_mib();
}

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_z_image_request", std::move(detail), std::move(field));
}

media::QwenImage21Reference decode_picture(const std::string& bytes) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size())) throw std::invalid_argument(image.message);
  const std::unique_ptr<png_image, decltype(&png_image_free)> release(&image, &png_image_free);
  if (image.width == 0 || image.height == 0 || uint64_t(image.width) * image.height > 64'000'000)
    throw std::invalid_argument("expected a picture of at most 64 megapixels");
  image.format = PNG_FORMAT_RGBA;
  media::QwenImage21Reference picture{{int(image.width), int(image.height)}, std::vector<uint8_t>(PNG_IMAGE_SIZE(image))};
  if (!png_image_finish_read(&image, nullptr, picture.rgba.data(), 0, nullptr)) throw std::invalid_argument(image.message);
  return picture;
}

// The pictures of an image-to-image or inpainting request, at their own size; no pixels: text to image.
struct Repaint {
  media::QwenImage21Reference picture, marks;
};

// A side of the picture to make when the request leaves it to the reference: its own, rounded down to a multiple of 16
// as the publisher does, and scaled to fit 2048 a side and as many pixels as 2048 x 1536 (2048 x 2048 does not fit a
// 24 GB card; a request can still ask for it).
int picture_side(int side, media::QwenImage21Extent extent) {
  const double scale = std::min({1.0, 2048.0 / std::max(extent.width, extent.height),
                                 std::sqrt(2048.0 * 1536.0 / (double(extent.width) * extent.height))});
  return std::clamp(int(side * scale + 1e-6) / 16 * 16, 64, 2048);
}

class ZImageBackend final : public Backend {
 public:
  ZImageBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")), backend_(open_device(device_, options_.value("threads", 6))),
        runtime_(config.at("assets").at("diffusion").get<std::string>(), config.at("assets").at("text").get<std::string>(),
                 config.at("assets").at("tokenizer").get<std::string>(), config.at("assets").at("vae").get<std::string>(),
                 backend_.get(), offload_budget(options_, backend_.get())),
        queue_([this] { cancelled_.store(true); }) {
    defaults_["publisher_precision"] = options_.value("publisher_precision", false);  // a request may override it
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~ZImageBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "z-image"}, {"task", "image"}, {"device", device_}, {"reference_image", true}};
  }
  json stats() override { return json::object(); }
  bool takes_mask() const override { return true; }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "Z-Image does not accept this setting");
      }
    }
    // The publisher's cfg_normalization is a boolean, and its code reads true as a factor of 1.
    if (auto& factor = settings.at("cfg_normalization"); factor.is_boolean()) factor = factor.get<bool>() ? 1.0 : 0.0;
    if (auto error = validate(settings)) return error;
    if (request.image_references.size() + !request.reference.empty() > 1)
      return invalid("image", "Z-Image repaints one picture");
    if (request.reference.empty() && !request.image_references.empty())
      request.reference = std::move(request.image_references.front());
    Repaint repaint{};
    if (request.reference.empty()) {
      if (!request.mask.empty()) return invalid("mask", "a mask needs a picture to repaint");
      settings["strength"] = nullptr;  // without a picture it changes nothing, as a setting the web page remembers may
    } else {
      try {
        repaint.picture = decode_picture(request.reference);
      } catch (const std::invalid_argument& error) {
        return invalid("image", error.what());
      }
      const auto extent = repaint.picture.extent;
      if (!request.settings.contains("width")) settings["width"] = picture_side(extent.width, extent);
      if (!request.settings.contains("height")) settings["height"] = picture_side(extent.height, extent);
      if (!request.mask.empty()) {
        try {
          repaint.marks = media::repaint_marks(decode_picture(request.mask));
        } catch (const std::invalid_argument& error) {
          return invalid("mask", error.what());
        }
        if (repaint.marks.extent.width != extent.width || repaint.marks.extent.height != extent.height)
          return invalid("mask", "the mask must have the size of the picture");
      }
      // The publisher's defaults: 0.6 for image to image, 1 for inpainting.
      if (settings.at("strength").is_null()) settings["strength"] = request.mask.empty() ? 0.6 : 1.0;
      const auto& sigmas = settings.at("sigmas");
      const int steps = sigmas.is_null() ? settings.at("steps").get<int>() : int(sigmas.size());
      if (media::z_image_first_step(steps, settings.at("strength")) >= steps)
        return invalid("strength", "strength leaves no denoising step: raise it or the steps");
    }
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, count = request.count, prompt = std::move(request.prompt), settings = std::move(settings),
                          repaint = std::move(repaint)]() mutable {
                           return queue_.images(count, settings, [&] { return generate(prompt, settings, repaint); });
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  static Error validate(const json& settings) {
    for (const char* field : {"width", "height"}) {
      const auto& value = settings.at(field);
      if (!value.is_number_integer()) return invalid(field, "expected an integer dimension");
      const auto extent = value.get<int64_t>();
      if (extent < 64 || extent > 2048 || extent % 16)
        return invalid(field, "dimensions must have sides from 64 to 2048 and divisible by 16");
    }
    const auto in_range = [&](const char* field, double low, double high) {
      const auto& value = settings.at(field);
      return value.is_number() && value.get<double>() >= low && value.get<double>() <= high;
    };
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || !in_range("steps", 1, 100)) return invalid("steps", "expected an integer between 1 and 100");
    if (!settings.at("max_sequence_length").is_number_integer() || !in_range("max_sequence_length", 1, 4096))
      return invalid("max_sequence_length", "expected an integer between 1 and 4096");
    if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
    if (!in_range("guidance_scale", 0, 20)) return invalid("guidance_scale", "expected a number from 0 to 20");
    if (!in_range("cfg_truncation", 0, 1)) return invalid("cfg_truncation", "expected a number from 0 to 1");
    if (!in_range("cfg_normalization", 0, 100)) return invalid("cfg_normalization", "expected a number from 0 to 100");
    if (!settings.at("negative_prompt").is_string()) return invalid("negative_prompt", "expected text");
    if (!settings.at("publisher_precision").is_boolean()) return invalid("publisher_precision", "expected true or false");
    if (!settings.at("strength").is_null() && !in_range("strength", 0, 1))
      return invalid("strength", "expected a number from 0 to 1");
    if (const auto& sigmas = settings.at("sigmas"); !sigmas.is_null()) {
      bool valid = sigmas.is_array() && !sigmas.empty() && sigmas.size() <= 100;
      for (size_t i = 0; valid && i < sigmas.size(); ++i)
        valid = sigmas[i].is_number() && sigmas[i].get<double>() > 0 && sigmas[i].get<double>() <= 1;
      if (!valid) return invalid("sigmas", "expected 1 to 100 numbers above 0 and at most 1");
    }
    return {};
  }

  json generate(const std::string& prompt, const json& settings, const Repaint& repaint) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    media::ZImageRequest request;
    request.prompt = prompt;
    request.negative_prompt = settings.at("negative_prompt");
    request.width = settings.at("width");
    request.height = settings.at("height");
    request.steps = settings.at("steps");
    request.seed = settings.at("seed").get<uint64_t>();
    request.max_sequence_length = settings.at("max_sequence_length");
    request.guidance_scale = settings.at("guidance_scale");
    request.cfg_truncation = settings.at("cfg_truncation");
    request.cfg_normalization = settings.at("cfg_normalization");
    request.publisher_precision = settings.at("publisher_precision");
    if (!settings.at("sigmas").is_null()) request.sigmas = settings.at("sigmas").get<std::vector<float>>();
    const int steps = request.sigmas.empty() ? request.steps : int(request.sigmas.size());
    int steps_run = steps;
    if (!repaint.picture.rgba.empty()) {
      request.image = media::repaint_fitted(repaint.picture, request.width, request.height);
      if (!repaint.marks.rgba.empty())
        request.mask = media::repaint_fitted_mask(repaint.marks, request.width, request.height);
      request.strength = settings.at("strength");
      steps_run -= media::z_image_first_step(steps, request.strength);
    }
    // Comparisons with other engines start from the same latent: a raw FP32 [channels, height, width] file.
    if (const auto path = options_.value("benchmark_noise", ""); !path.empty()) {
      std::ifstream input(path, std::ios::binary);
      request.noise.resize(size_t(request.width / 8) * (request.height / 8) * 16);
      if (!input.read(reinterpret_cast<char*>(request.noise.data()), std::streamsize(request.noise.size() * sizeof(float))))
        throw std::runtime_error("could not read the Z-Image benchmark noise");
    }
    const auto output = runtime_.generate(
        request,
        [this] {
          if (cancelled_.load()) throw std::runtime_error("Z-Image generation cancelled");
        },
        [this, steps_run](int step) { queue_.progress(step, steps_run); });
    if (const auto path = options_.value("benchmark_latent", ""); !path.empty())
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(output.latent.data()), std::streamsize(output.latent.size() * sizeof(float)));
    auto effective = identity_;
    effective.update(settings);
    if (settings.at("sigmas").is_null()) effective.erase("sigmas");
    if (settings.at("strength").is_null()) effective.erase("strength");
    effective["steps"] = steps;
    effective["steps_run"] = output.steps;
    effective["model"] = name_;
    return {{"image_b64", base64(encode_png(output.rgb.data(), output.width, output.height, 3))}, {"format", "png"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  // The publisher's recommended Turbo settings: 9 steps, no guidance, 1024 x 1024.
  json defaults_{{"width", 1024}, {"height", 1024}, {"steps", 9}, {"guidance_scale", 0.0}, {"negative_prompt", ""},
                 {"cfg_normalization", 0.0}, {"cfg_truncation", 1.0}, {"seed", 42}, {"sigmas", nullptr},
                 {"max_sequence_length", 512}, {"publisher_precision", false}, {"strength", nullptr}};
  Device backend_;
  media::ZImage runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_z_image_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<ZImageBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
