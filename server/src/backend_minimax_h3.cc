#include "offload_option.h"
#include "buffered_media_queue.h"
#include "minimax_h3_preprocess.h"
#include "minimax_h3_runtime.h"
#include "png_encode.h"
#include "util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>

namespace vc {
namespace {

namespace fs = std::filesystem;
constexpr auto kRevision = "8ced60068623def5b74b4d10558117cb61d6482d";

std::vector<float> read_pixels(const fs::path& path, size_t count) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = std::streamsize(count * sizeof(float));
  if (file.tellg() != bytes) throw std::runtime_error("MiniMax-H3 noise fixture has an unexpected length");
  std::vector<float> result(count);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(result.data()), bytes)) throw std::runtime_error("could not read MiniMax-H3 noise fixture");
  return result;
}

// Resizes to the requested size with Lanczos when it differs from the canvas, like the publisher's PIL step.
std::string encode_png(const media::MiniMaxH3Image& data, size_t height, size_t width) {
  const size_t area = data.height * data.width;
  std::vector<uint8_t> rgb(area * 3);
  constexpr std::array mean{0.485f, 0.456f, 0.406f};
  constexpr std::array stddev{0.229f, 0.224f, 0.225f};
  for (size_t pixel = 0; pixel < area; ++pixel) {
    for (size_t c = 0; c < 3; ++c) {
      const float value = data.rgb[c * area + pixel];
      if (!std::isfinite(value)) throw std::runtime_error("MiniMax-H3 generated a non-finite pixel");
      rgb[pixel * 3 + c] = static_cast<uint8_t>(std::clamp(value * stddev[c] + mean[c], 0.0f, 1.0f) * 255.0f);
    }
  }
  if (height != data.height || width != data.width) rgb = media::minimax_h3_resize_rgb(rgb, data.height, data.width, height, width);
  return vc::encode_png(rgb.data(), width, height, 3);
}

Error invalid(std::string field, std::string reason) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_minimax_h3_request", std::move(reason), std::move(field));
}

std::optional<bool> pack_choice(const json& pack) {
  return pack == "on" || pack == "off" ? std::optional(pack == "on") : std::nullopt;
}

class MiniMaxH3Backend final : public Backend {
 public:
  MiniMaxH3Backend(const std::string& name, const json& cfg)
      : name_(name), root_(fs::absolute(cfg.at("assets").at("root").get<std::string>())),
        options_(cfg.value("options", json::object())),
        tokenizer_(root_ / "tokenizer/tokenizer.json"),
        noise_fixtures_(options_.value("benchmark_noise_fixtures", "")),
        runtime_(root_, options_.value("device", "CUDA0"), options_.value("resident_activations", false),
                 (parse_offload(options_).mode == Offload::Mode::none ? size_t{50} : options_.value("resident_denoising_layers", size_t{})), options_.value("release_weight_pages", false),
                 options_.value("pin_denoising_weights", false), options_.value("threads", 0),
                 options_.value("prompt_cache_entries", size_t{4}), parse_offload(options_).runtime_budget_mib(),
                 options_.value("fused_attention", false),
                 // The option is the choice of the request that this model is loaded for. It does not change the default.
                 pack_choice(options_.value("pack_weights", cfg.value("defaults", json::object()).value("pack_weights", json())))),
        worker_([this] { runtime_.request_cancel(); }) {
    const auto pack_identity = cfg.value("identity", json::object());
    identity_["dtype"] = pack_identity.value("dtype", "bf16");
    identity_["quant"] = pack_identity.value("quant", "none");
    defaults_.update(cfg.value("defaults", json::object()));
    if (const auto error = check_settings(defaults_)) throw std::invalid_argument(error.message);
    runtime_.on_step([this](int step, int steps) { worker_.progress(step, steps); });
    worker_.start();
  }

  ~MiniMaxH3Backend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "minimax-h3-image"}, {"task", "image"}, {"device", options_.value("device", "CUDA0")},
            {"reference_image", true}, {"ordered_references", true}};
  }
  json stats() override { return json::object(); }
  void share_device(bool shared) override { runtime_.share_device(shared); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested model identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "MiniMax-H3-Image does not accept this setting");
      }
    }
    if (const auto error = check_settings(settings)) return error;
    if (!request.reference.empty()) request.image_references.push_back(std::move(request.reference));
    if (request.image_references.size() > 2) return invalid("image", "MiniMax-H3-Image accepts up to two references");
    return worker_.submit(request.deadline_ns, std::move(sink),
                          [this, p = std::move(request), settings = std::move(settings)]() mutable {
                            return worker_.images(p.count, settings, [&] { return run(p, settings); });
                          }, handle);
  }

  void cancel(uint64_t handle, int reason) override { worker_.cancel(handle, reason); }
  void shutdown() override { worker_.stop(); }

 private:
  Error check_settings(const json& settings) const {
    for (const auto* axis : {"width", "height"}) {
      const auto size = settings.at(axis).get<int64_t>();
      if (size < 32 || size > 4096) return invalid(axis, "MiniMax-H3-Image accepts dimensions from 32 to 4096 pixels");
    }
    const auto area = settings.at("min_generation_area").get<int64_t>();
    if (area < 1024 || area > 4096 * 4096) return invalid("min_generation_area", "min_generation_area must be between 1024 and 16777216");
    const auto width = settings.at("width").get<int64_t>(), height = settings.at("height").get<int64_t>();
    if (const auto canvas = media::minimax_h3_canvas(height, width, area); std::max(canvas.first, canvas.second) > 4096)
      return invalid(width > height ? "width" : "height",
                     "a " + std::to_string(width) + "x" + std::to_string(height) + " image is generated at " +
                         std::to_string(canvas.second) + "x" + std::to_string(canvas.first) + " to reach min_generation_area " +
                         std::to_string(area) + ", and no side may exceed 4096: lower min_generation_area or change width and height");
    if (settings.at("steps") != 6) return invalid("steps", "the released MiniMax-H3-Image model uses six steps");
    if (settings.at("guidance_scale") != 1.0) return invalid("guidance_scale", "the released MiniMax-H3-Image model uses guidance scale 1");
    if (!settings.at("negative_prompt").get_ref<const std::string&>().empty())
      return invalid("negative_prompt", "the released MiniMax-H3-Image model accepts one prompt");
    if (const auto& pack = settings.at("pack_weights"); pack != "auto" && pack != "on" && pack != "off")
      return invalid("pack_weights", "expected auto, on or off");
    if (settings.at("pack_weights") == "on" && !runtime_.can_pack())
      return invalid("pack_weights", "only bf16 weights below 8192 on an NVIDIA GPU can be packed");
    return {};
  }

  json run(const MediaParams& request, const json& settings) {
    runtime_.clear_cancel();
    worker_.interrupt_if_cancelled();
    runtime_.pack_weights(pack_choice(settings.at("pack_weights")));
    const auto prepared = media::minimax_h3_prepare(tokenizer_, request.prompt, request.image_references,
                                                    settings.at("height").get<int64_t>(), settings.at("width").get<int64_t>(),
                                                    settings.at("min_generation_area").get<int64_t>());
    const auto& tokens = prepared.tokens;
    const auto width = prepared.width, height = prepared.height;
    const auto& references = prepared.references;
    const auto seed = settings.at("seed").get<uint64_t>();
    std::vector<float> noise;
    if (references.empty() && !noise_fixtures_.empty()) {
      const auto fixture = noise_fixtures_ / (std::to_string(width) + "x" + std::to_string(height) + "-" + std::to_string(seed) + ".f32");
      if (fs::is_regular_file(fixture)) noise = read_pixels(fixture, (height / 16) * (width / 16) * 24);
    }
    auto image = references.empty() ? runtime_.generate(tokens, height, width, seed, noise)
                                    : runtime_.edit(tokens, height, width, seed, references);
    const auto png = encode_png(image, settings.at("height").get<size_t>(), settings.at("width").get<size_t>());
    auto effective = settings;
    effective.update(identity_);
    effective.erase("pack_weights");  // the image is the same
    effective["model"] = name_;
    effective["steps_run"] = 6;
    return {{"image_b64", base64(png)}, {"format", "png"}, {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  fs::path root_;
  json options_;
  media::QwenImageTokenizer tokenizer_;
  fs::path noise_fixtures_;
  json identity_{{"model_revision", kRevision}, {"dtype", "bf16"}, {"quant", "none"}};
  json defaults_{{"width", 2048}, {"height", 2048}, {"steps", 6}, {"seed", 42}, {"guidance_scale", 1.0},
                 {"min_generation_area", 2048 * 2048}, {"negative_prompt", ""}, {"pack_weights", "auto"}};
  media::MiniMaxH3ImageRuntime runtime_;
  BufferedMediaQueue worker_;
};

}  // namespace

std::unique_ptr<Backend> make_minimax_h3_backend(const std::string& name, const json& cfg, std::string* error) {
  try {
    return std::make_unique<MiniMaxH3Backend>(name, cfg);
  } catch (const std::exception& problem) {
    *error = problem.what();
    return nullptr;
  }
}

}  // namespace vc
