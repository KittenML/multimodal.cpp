#include "buffered_media_queue.h"
#include "ideogram4.h"
#include "image_backend.h"
#include "png_encode.h"
#include "util.h"

#include <atomic>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace vc {
namespace {

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_ideogram_request", std::move(detail), std::move(field));
}

class Ideogram4Backend final : public Backend {
 public:
  Ideogram4Backend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")),
        backend_(open_device(device_, options_.value("threads", 6), "Ideogram")),
        runtime_(config.at("assets").at("diffusion").get<std::string>(), config.at("assets").at("text").get<std::string>(),
                 config.at("assets").at("vae").get<std::string>(), backend_.get(), offload_budget(options_, backend_.get())),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~Ideogram4Backend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "ideogram4"}, {"task", "image"}, {"device", device_}, {"reference_image", true}};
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
        return invalid(key, "Ideogram does not accept this setting");
      }
    }
    if (!request.mask.empty()) return invalid("mask", "Ideogram edits by instruction and takes no mask");
    if (!request.reference.empty()) request.image_references.insert(request.image_references.begin(), std::move(request.reference));
    std::vector<media::QwenImage21Reference> references;
    for (const auto& bytes : request.image_references) {
      try {
        references.push_back(decode_picture(bytes));
      } catch (const std::invalid_argument& error) {
        return invalid("image", error.what());
      }
    }
    // An edit without a size keeps the first picture's, as the publisher does; one side alone is not a size.
    const bool width = request.settings.contains("width"), height = request.settings.contains("height");
    if (!references.empty() && !width && !height) settings["width"] = 0, settings["height"] = 0;
    else if (!references.empty() && width != height) return invalid("width", "give both width and height, or neither");
    if (auto error = validate(settings)) return error;
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, count = request.count, prompt = std::move(request.prompt), settings = std::move(settings),
                          references = std::move(references)]() mutable {
                           return queue_.images(count, settings, [&] { return generate(prompt, settings, references); });
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  static Error validate(const json& settings) {
    for (const char* field : {"width", "height"}) {
      const auto& value = settings.at(field);
      if (!value.is_number_integer()) return invalid(field, "expected an integer dimension");
      const auto side = value.get<int64_t>();
      if (side != 0 && (side < 256 || side > 4096 || side % 16))
        return invalid(field, "sides must be from 256 to 4096 and divisible by 16");
    }
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || steps.get<int64_t>() < 1 || steps.get<int64_t>() > 100)
      return invalid("steps", "expected an integer between 1 and 100");
    if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
    // The publisher samples without guidance.
    if (const auto& scale = settings.at("guidance_scale"); !scale.is_number() || scale.get<double>() != 1)
      return invalid("guidance_scale", "Ideogram 4.6 dev takes no guidance: leave it at 1");
    for (const char* field : {"mu", "std", "alpha"})
      if (!settings.at(field).is_number() || !std::isfinite(settings.at(field).get<double>()))
        return invalid(field, "expected a number");
    if (settings.at("std").get<double>() <= 0) return invalid("std", "expected a number above 0");
    if (!settings.at("snapback").is_boolean()) return invalid("snapback", "expected true or false");
    return {};
  }

  json generate(const std::string& prompt, const json& settings, const std::vector<media::QwenImage21Reference>& references) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    media::Ideogram4Request request;
    request.prompt = prompt;
    request.references = references;
    request.width = settings.at("width");
    request.height = settings.at("height");
    request.steps = settings.at("steps");
    request.seed = settings.at("seed").get<uint64_t>();
    request.mu = settings.at("mu");
    request.std = settings.at("std");
    request.alpha = settings.at("alpha");
    request.snapback = settings.at("snapback");
    // Comparisons with other engines start from the same latent: a raw FP32 [image tokens, 128] file.
    if (const auto path = options_.value("benchmark_noise", ""); !path.empty()) {
      std::ifstream input(path, std::ios::binary | std::ios::ate);
      request.noise.resize(input ? size_t(input.tellg()) / sizeof(float) : 0);
      if (request.noise.empty() || !input.seekg(0).read(reinterpret_cast<char*>(request.noise.data()),
                                                        std::streamsize(request.noise.size() * sizeof(float))))
        throw std::runtime_error("could not read the Ideogram benchmark noise");
    }
    const int steps = request.steps;
    media::Ideogram4Output output;
    try {
      output = runtime_.generate(
          request,
          [this] {
            if (cancelled_.load()) throw std::runtime_error("Ideogram generation cancelled");
          },
          [this, steps](int step) { queue_.progress(step, steps); });
    } catch (const std::invalid_argument& error) {  // only the pipeline can count the tokens and size the pictures
      const std::string_view what = error.what();
      const char* field = what.find("prompt") != what.npos ? "prompt" : what.find("reference") != what.npos ? "image" : "size";
      throw MediaRejected(invalid(field, error.what()));
    }
    if (const auto path = options_.value("benchmark_latent", ""); !path.empty())
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(output.latent.data()), std::streamsize(output.latent.size() * sizeof(float)));
    auto effective = identity_;
    effective.update(settings);
    effective["width"] = output.width;
    effective["height"] = output.height;
    effective["model"] = name_;
    effective["steps_run"] = output.steps;
    return {{"image_b64", base64(encode_png(output.rgb.data(), output.width, output.height, 3))}, {"format", "png"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  // The publisher's defaults: 12 steps, no guidance, 1024 x 1024.
  json defaults_{{"width", 1024}, {"height", 1024}, {"steps", 12}, {"seed", 42}, {"mu", 1.25}, {"std", 2.25},
                 {"alpha", 0.25}, {"guidance_scale", 1.0}, {"snapback", true}};
  Device backend_;
  media::Ideogram4 runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_ideogram4_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<Ideogram4Backend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
