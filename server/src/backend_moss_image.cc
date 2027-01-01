#include "buffered_media_queue.h"
#include "image_backend.h"
#include "moss_image.h"
#include "png_encode.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace vc {
namespace {

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_moss_image_request", std::move(detail), std::move(field));
}

// The text encoder streams when "offload" asks for it, and by itself when the card cannot hold it beside the transformer.
bool stream_text(const json& config, const json& options, ggml_backend* backend) {
  if (media::is_cpu_backend(backend)) return false;
  const auto offload = parse_offload(options);
  if (offload.mode == Offload::Mode::none) return false;
  if (offload.mode != Offload::Mode::unset) return true;
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
  uintmax_t needed = uintmax_t(5) << 30;  // activations and the VAE at 1024 x 1024
  for (const char* part : {"diffusion", "text"}) needed += std::filesystem::file_size(config.at("assets").at(part).get<std::string>());
  return free < needed;
}

// What the weights and the work may take on an Apple GPU or a CPU: "offload" "none" keeps every weight in memory, a size
// bounds them, and otherwise the free memory does.
size_t memory_budget(const json& options) {
  const auto offload = parse_offload(options);
  if (offload.mode == Offload::Mode::none) return 0;
  return offload.mode == Offload::Mode::budget ? size_t(offload.budget_mib) << 20 : SIZE_MAX;
}

class MossImageBackend final : public Backend {
 public:
  MossImageBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")), backend_(open_device(device_, options_.value("threads", 6), "MOSS-Image")),
        runtime_(config.at("assets").at("diffusion").get<std::string>(), config.at("assets").at("text").get<std::string>(),
                 config.at("assets").at("tokenizer").get<std::string>(), config.at("assets").at("vae").get<std::string>(),
                 backend_.get(), stream_text(config, options_, backend_.get()), memory_budget(options_)),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~MossImageBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override { return {{"backend", "moss-image"}, {"task", "image"}, {"device", device_}}; }
  json stats() override { return json::object(); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "MOSS-Image does not accept this setting");
      }
    }
    if (auto error = validate(settings)) return error;
    if (!request.reference.empty() || !request.image_references.empty())
      return invalid("image", "MOSS-Image makes a picture from text only");
    if (!request.mask.empty()) return invalid("mask", "MOSS-Image has no inpainting");
    if (request.preview) return invalid("preview", "MOSS-Image has no step previews");
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, count = request.count, prompt = std::move(request.prompt),
                          settings = std::move(settings)]() mutable {
                           return queue_.images(count, settings, [&] { return generate(prompt, settings); });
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
    const auto integer = [&](const char* field, double low, double high) {
      return settings.at(field).is_number_integer() && in_range(field, low, high);
    };
    if (!integer("steps", 1, 250)) return invalid("steps", "expected an integer between 1 and 250");
    if (!integer("max_sequence_length", 1, 4096))
      return invalid("max_sequence_length", "expected an integer between 1 and 4096");
    if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
    if (!in_range("guidance_scale", 0, 20)) return invalid("guidance_scale", "expected a number from 0 to 20");
    if (!settings.at("negative_prompt").is_string()) return invalid("negative_prompt", "expected text");
    if (!in_range("slg_scale", 0, 100)) return invalid("slg_scale", "expected a number from 0 to 100");
    if (!in_range("slg_start", 0, 1)) return invalid("slg_start", "expected a number from 0 to 1");
    if (!in_range("slg_stop", 0, 1) || settings.at("slg_stop").get<double>() < settings.at("slg_start").get<double>())
      return invalid("slg_stop", "expected a number from slg_start to 1");
    for (const char* field : {"uncond_skip_layers", "slg_layers"}) {
      const auto& layers = settings.at(field);
      bool valid = layers.is_array() && layers.size() <= 42;
      for (size_t i = 0; valid && i < layers.size(); ++i)
        valid = layers[i].is_number_integer() && layers[i].get<int64_t>() >= 0 && layers[i].get<int64_t>() < 42;
      if (!valid) return invalid(field, "expected a list of block numbers from 0 to 41");
    }
    return {};
  }

  json generate(const std::string& prompt, const json& settings) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    media::MossImageRequest request;
    request.prompt = prompt;
    request.negative_prompt = settings.at("negative_prompt");
    request.width = settings.at("width");
    request.height = settings.at("height");
    request.steps = settings.at("steps");
    request.seed = settings.at("seed").get<uint64_t>();
    request.max_sequence_length = settings.at("max_sequence_length");
    request.guidance_scale = settings.at("guidance_scale");
    request.uncond_skip_layers = settings.at("uncond_skip_layers").get<std::vector<int>>();
    request.slg_layers = settings.at("slg_layers").get<std::vector<int>>();
    request.slg_scale = settings.at("slg_scale");
    request.slg_start = settings.at("slg_start");
    request.slg_stop = settings.at("slg_stop");
    // Comparisons with other engines start from the same latent: a raw FP32 [channels, height, width] file.
    if (const auto path = options_.value("benchmark_noise", ""); !path.empty()) {
      std::ifstream input(path, std::ios::binary);
      request.noise.resize(size_t(request.width / 16) * (request.height / 16) * 128);
      if (!input.read(reinterpret_cast<char*>(request.noise.data()), std::streamsize(request.noise.size() * sizeof(float))))
        throw std::runtime_error("could not read the MOSS-Image benchmark noise");
    }
    int total = request.steps;
    total = int(media::moss_image_sigmas(total).size()) - 1;  // the schedule drops repeated sigmas
    const auto output = runtime_.generate(
        request,
        [this] {
          if (cancelled_.load()) throw std::runtime_error("MOSS-Image generation cancelled");
        },
        [&](int step) { queue_.progress(step, total, {}); });
    if (const auto path = options_.value("benchmark_latent", ""); !path.empty())
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(output.latent.data()), std::streamsize(output.latent.size() * sizeof(float)));
    auto effective = identity_;
    effective.update(settings);
    effective["steps_run"] = output.steps;
    effective["model"] = name_;
    return {{"image_b64", base64(encode_png(output.rgb.data(), output.width, output.height, 3))}, {"format", "png"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  // The publisher's defaults: 50 steps, guidance 3, block 22 skipped in the negative branch, 1024 x 1024.
  json defaults_{{"width", 1024}, {"height", 1024}, {"steps", 50}, {"guidance_scale", 3.0}, {"negative_prompt", ""},
                 {"seed", 42}, {"max_sequence_length", 4096}, {"uncond_skip_layers", json::array({22})},
                 {"slg_layers", json::array()}, {"slg_scale", 0.0}, {"slg_start", 0.0}, {"slg_stop", 1.0}};
  Device backend_;
  media::MossImage runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_moss_image_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<MossImageBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
