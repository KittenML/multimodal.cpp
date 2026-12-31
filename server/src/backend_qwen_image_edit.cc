#include "buffered_media_queue.h"
#include "image_backend.h"
#include "png_encode.h"
#include "qwen_image_edit.h"
#include "util.h"

#include <atomic>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace vc {
namespace {

constexpr int kMostPictures = 10, kShortestSide = 64, kLongestSide = 4096;
constexpr int64_t kMostPixels = 2048 * 2048;

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_qwen_image_edit_request", std::move(detail), std::move(field));
}

// Without the "offload" option the whole model stays on the device, and on an NVIDIA card that is too small part of the
// transformer waits in system memory. "none" refuses that; a size keeps the model within it.
media::QwenImageEditOptions choices(const json& options) {
  const auto offload = parse_offload(options);
  media::QwenImageEditOptions result;
  result.lend_blocks = offload.mode != Offload::Mode::none;
  if (offload.mode == Offload::Mode::budget) result.budget_bytes = size_t(offload.runtime_budget_mib()) << 20;
  return result;
}

class QwenImageEditBackend final : public Backend {
 public:
  QwenImageEditBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")),
        backend_(open_device(device_, options_.value("threads", 8), "Qwen Image Edit")),
        runtime_(config.at("assets").at("diffusion").get<std::string>(), config.at("assets").at("text").get<std::string>(),
                 config.at("assets").at("vae").get<std::string>(), config.at("assets").at("tokenizer").get<std::string>(),
                 backend_.get(), choices(options_)),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    auto checked = defaults_;
    checked["width"] = checked["height"] = 1024;
    if (auto error = validate(checked)) throw std::invalid_argument(error.message);
    queue_.start();
  }
  ~QwenImageEditBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "qwen-image-edit"}, {"task", "image"}, {"device", device_}, {"reference_image", true}};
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
        return invalid(key, "Qwen Image Edit does not accept this setting");
      }
    }
    if (!request.mask.empty()) return invalid("mask", "Qwen Image Edit takes no mask: describe the change in the prompt");
    if (request.preview) return invalid("preview", "Qwen Image Edit has no previews");
    if (!request.reference.empty())
      request.image_references.insert(request.image_references.begin(), std::move(request.reference));
    if (request.image_references.empty())
      return invalid("image", "Qwen Image Edit edits pictures: send at least one (it does not draw from text alone)");
    if (request.image_references.size() > size_t(kMostPictures))
      return invalid("image", "Qwen Image Edit accepts up to ten pictures");
    std::vector<media::QwenImage21Reference> pictures;
    try {
      for (const auto& bytes : request.image_references) pictures.push_back(decode_picture(bytes));
    } catch (const std::invalid_argument& error) {
      return invalid("image", error.what());
    }
    // As the publisher does: about 1024 x 1024 pixels in the shape of the last picture. A side that the request sets
    // stays as it is.
    const auto shape = media::qwen_image_edit_extent(pictures.back().extent, 1024 * 1024);
    if (!request.settings.contains("width")) settings["width"] = shape.width / 16 * 16;
    if (!request.settings.contains("height")) settings["height"] = shape.height / 16 * 16;
    if (auto& own = settings.at("sigmas"); own.is_array() && !request.settings.contains("sigmas") &&
                                           settings.at("steps") != own.size())
      own = nullptr;
    if (auto error = validate(settings)) return error;
    if (const auto& sigmas = settings.at("sigmas"); sigmas.is_array()) {
      if (request.settings.contains("steps") && settings.at("steps") != sigmas.size())
        return invalid("steps", "sigmas sets the number of steps: leave steps out or send " + std::to_string(sigmas.size()));
      settings["steps"] = sigmas.size();
    }
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, count = request.count, prompt = std::move(request.prompt), settings = std::move(settings),
                          pictures = std::move(pictures)]() mutable {
                           return queue_.images(count, settings, [&] { return generate(prompt, settings, pictures); });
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
      if (side < kShortestSide || side > kLongestSide || side % 16)
        return invalid(field, "sides are multiples of 16 from 64 to 4096 pixels (got " + std::to_string(side) + ")");
    }
    if (settings.at("width").get<int64_t>() * settings.at("height").get<int64_t>() > kMostPixels)
      return invalid("width", "the picture may have at most 4194304 pixels (2048 x 2048): send a smaller width and height");
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || steps.get<int64_t>() < 1 || steps.get<int64_t>() > 100)
      return invalid("steps", "expected an integer between 1 and 100");
    if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
    const auto& guidance = settings.at("guidance_scale");
    if (!guidance.is_number() || !(guidance.get<double>() >= 0 && guidance.get<double>() <= 20))
      return invalid("guidance_scale", "expected a number from 0 to 20");
    const auto& negative = settings.at("negative_prompt");
    if (!negative.is_null() && !negative.is_string()) return invalid("negative_prompt", "expected a text value");
    if (const auto& sigmas = settings.at("sigmas"); !sigmas.is_null()) {
      bool valid = sigmas.is_array() && !sigmas.empty() && sigmas.size() <= 100;
      float previous = 1.0f;
      for (size_t i = 0; valid && i < sigmas.size(); ++i) {
        valid = sigmas[i].is_number() && sigmas[i].get<float>() > 0 && sigmas[i].get<float>() <= previous;
        if (valid) previous = sigmas[i].get<float>();
      }
      if (!valid) return invalid("sigmas", "sigmas takes 1 to 100 numbers above 0 and at most 1, none larger than the one before");
    }
    return {};
  }

  json generate(const std::string& prompt, const json& settings,
                const std::vector<media::QwenImage21Reference>& pictures) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    media::QwenImageEditRequest request;
    request.prompt = prompt;
    const auto& negative = settings.at("negative_prompt");
    request.negative_prompt.reset();
    if (negative.is_string()) request.negative_prompt = negative.get<std::string>();
    request.width = settings.at("width");
    request.height = settings.at("height");
    request.steps = settings.at("steps");
    request.seed = settings.at("seed").get<uint64_t>();
    request.guidance_scale = settings.at("guidance_scale");
    std::vector<float> sigmas, noise;
    if (!settings.at("sigmas").is_null()) sigmas = settings.at("sigmas").get<std::vector<float>>();
    request.sigmas = sigmas;
    request.references = pictures;
    // Comparisons with other engines start from the same latent: a raw FP32 [tokens][64] file.
    if (const auto path = options_.value("benchmark_noise", ""); !path.empty()) {
      std::ifstream input(path, std::ios::binary);
      noise.resize(size_t(request.width / 16) * (request.height / 16) * 64);
      if (!input.read(reinterpret_cast<char*>(noise.data()), std::streamsize(noise.size() * sizeof(float))))
        throw std::runtime_error("could not read the Qwen Image Edit benchmark noise");
      request.noise = noise;
    }
    request.step_done = [this](int done, int total) {
      if (done) queue_.progress(done, total, {});
    };
    media::QwenImageEditOutput output;
    try {
      output = runtime_.generate(request, [this] {
        if (cancelled_.load()) throw std::runtime_error("Qwen Image Edit generation cancelled");
      });
    } catch (const std::invalid_argument& error) {  // only the model can count the prompt's tokens
      throw MediaRejected(invalid("prompt", error.what()));
    }
    if (const auto path = options_.value("benchmark_latent", ""); !path.empty())
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(output.latents.data()), std::streamsize(output.latents.size() * sizeof(float)));
    auto effective = identity_;
    effective.update(settings);
    if (settings.at("sigmas").is_null()) effective.erase("sigmas");
    effective["model"] = name_;
    return {{"image_b64", base64(encode_png(output.rgb.data(), output.width, output.height, 3))}, {"format", "png"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  // The publisher's settings: 40 steps and classifier-free guidance of 4 against a blank negative prompt.
  json defaults_{{"width", nullptr}, {"height", nullptr}, {"steps", 40}, {"guidance_scale", 4.0}, {"negative_prompt", " "},
                 {"seed", 42}, {"sigmas", nullptr}};
  Device backend_;
  media::QwenImageEdit runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_qwen_image_edit_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<QwenImageEditBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
