// Wan2.1 text to video on the shared ggml (models/media/wan.h).
#include "buffered_media_queue.h"
#include "ggml_cpu_backend.h"
#include "mp4_encode.h"
#include "offload_option.h"
#include "util.h"
#include "wan.h"

#include <ggml-backend.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>

namespace vc {
namespace {

using Device = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

Device open_device(const std::string& name, int threads) {
  if (threads < 1 || threads > 128) throw std::invalid_argument("invalid Wan thread count");
  ggml_backend_load_all();
  Device result(ggml_backend_init_by_name(name.c_str(), nullptr), &ggml_backend_free);
  if (!result) throw std::runtime_error("Wan device is unavailable " + name);
  if (media::is_cpu_backend(result.get())) media::set_cpu_threads(result.get(), threads);
  return result;
}

// Hold each part's weights on the device only while it runs: asked for with "stage_weights" or "offload", and by default
// when the three files together leave less than 6 GB of the device's free memory for the work itself.
bool staged(const json& options, const json& assets, ggml_backend* device) {
  if (options.contains("stage_weights")) return options.at("stage_weights").get<bool>();
  if (const auto offload = parse_offload(options); offload.mode != Offload::Mode::unset) return offload.streams();
  uint64_t weights = 0;
  for (const char* asset : {"diffusion", "text_encoder", "vae"})
    weights += std::filesystem::file_size(assets.at(asset).get<std::string>());
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(ggml_backend_get_device(device), &free, &total);
  return free < weights + (uint64_t{6} << 30);
}

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_wan_request", std::move(detail), std::move(field));
}

struct Frame {
  const uint8_t* data;
  uint32_t width, height, channels;
};
struct Clip {  // what mp4_encode.h reads; Wan has no sound
  const Frame* frames = nullptr;
  int frame_count = 0;
  const float* audio = nullptr;
  int audio_sample_count = 0, audio_channels = 0, audio_sample_rate = 0;
};

class WanBackend final : public Backend {
 public:
  WanBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")), backend_(open_device(device_, options_.value("threads", 4))),
        runtime_(path(config, "diffusion"), path(config, "text_encoder"),
                 config.at("assets").contains("tokenizer") ? path(config, "tokenizer") : std::filesystem::path(),
                 path(config, "vae"), backend_.get(), staged(options_, config.at("assets"), backend_.get())),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~WanBackend() override { shutdown(); }
  std::string kind() const override { return "video"; }
  json info() const override {
    return {{"backend", "wan"}, {"task", "video"}, {"device", device_}, {"reference_image", false}};
  }
  json stats() override { return json::object(); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (!request.reference.empty() || !request.image_references.empty()) return invalid("image", "Wan2.1 T2V takes no picture");
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "Wan does not accept this setting");
      }
    }
    if (auto error = validate(settings)) return error;
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, prompt = std::move(request.prompt), settings = std::move(settings)]() mutable {
                           return generate(prompt, settings);
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  static std::filesystem::path path(const json& config, const char* asset) {
    return config.at("assets").at(asset).get<std::string>();
  }

  static Error validate(const json& settings) {
    const auto integer = [&](const char* field, int64_t low, int64_t high) {
      const auto& value = settings.at(field);
      return value.is_number_integer() && value.get<int64_t>() >= low && value.get<int64_t>() <= high;
    };
    const auto number = [&](const char* field, double low, double high) {
      const auto& value = settings.at(field);
      return value.is_number() && value.get<double>() >= low && value.get<double>() <= high;
    };
    for (const char* field : {"width", "height"})
      if (!integer(field, 16, 4096) || settings.at(field).get<int>() % 16)
        return invalid(field, "expected a multiple of 16 up to 4096");
    if (settings.at("width").get<int64_t>() * settings.at("height").get<int64_t>() > 1280 * 720)
      return invalid("width", "at most 1280x720 pixels");
    if (!integer("num_frames", 1, 625) || (settings.at("num_frames").get<int>() - 1) % 4)
      return invalid("num_frames", "expected 4n + 1 frames, at most 625");
    // The server hands fps over as a double.
    if (!number("fps", 1, 120) || settings.at("fps").get<double>() != std::floor(settings.at("fps").get<double>()))
      return invalid("fps", "expected an integer from 1 to 120");
    if (!integer("steps", 1, 250)) return invalid("steps", "expected an integer from 1 to 250");
    if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
    if (!number("guidance_scale", 0.01, 100)) return invalid("guidance_scale", "expected a number from 0.01 to 100");
    if (!number("flow_shift", 0.01, 20)) return invalid("flow_shift", "expected a number from 0.01 to 20");
    const auto& sampler = settings.at("sampler");
    if (sampler != "unipc" && sampler != "euler") return invalid("sampler", "expected unipc or euler");
    if (!settings.at("negative_prompt").is_string()) return invalid("negative_prompt", "expected text");
    return {};
  }

  json generate(const std::string& prompt, const json& settings) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    media::WanRequest request;
    request.prompt = prompt;
    request.negative_prompt = settings.at("negative_prompt");
    request.width = settings.at("width");
    request.height = settings.at("height");
    request.frames = settings.at("num_frames");
    request.steps = settings.at("steps");
    request.guidance_scale = settings.at("guidance_scale");
    request.flow_shift = settings.at("flow_shift");
    request.euler = settings.at("sampler") == "euler";
    const auto seed = settings.at("seed").get<int64_t>();
    request.seed = seed < 0 ? std::random_device{}() : uint64_t(seed);
    const int fps = settings.at("fps");
    // Comparisons with other engines start from the same latent: a raw FP32 [channels, frames, height, width] file.
    if (const auto file = options_.value("benchmark_noise", ""); !file.empty()) {
      std::ifstream input(file, std::ios::binary);
      request.noise.resize(size_t(request.width / 8) * (request.height / 8) * ((request.frames - 1) / 4 + 1) * 16);
      if (!input.read(reinterpret_cast<char*>(request.noise.data()), std::streamsize(request.noise.size() * sizeof(float))))
        throw std::runtime_error("could not read the Wan benchmark noise");
    }
    const auto write = [&](const char* option, const void* data, size_t bytes) {
      if (const auto file = options_.value(option, ""); !file.empty())
        std::ofstream(file, std::ios::binary).write(static_cast<const char*>(data), std::streamsize(bytes));
    };
    const auto output = runtime_.generate(
        request,
        [this] {
          if (cancelled_.load()) throw std::runtime_error("Wan generation cancelled");
        },
        [this, steps = request.steps](int step) { queue_.progress(step, steps); },
        !options_.value("benchmark_pixels", "").empty());
    write("benchmark_latent", output.latent.data(), output.latent.size() * sizeof(float));
    write("benchmark_pixels", output.pixels.data(), output.pixels.size() * sizeof(float));
    write("benchmark_frames", output.rgb.data(), output.rgb.size());

    const size_t frame_bytes = size_t(output.width) * size_t(output.height) * 3;
    std::vector<Frame> frames(size_t(output.frames));
    for (size_t i = 0; i < frames.size(); ++i)
      frames[i] = {output.rgb.data() + i * frame_bytes, uint32_t(output.width), uint32_t(output.height), 3};
    auto effective = identity_;
    effective.update(settings);
    effective["seed"] = request.seed;
    effective["model"] = name_;
    effective["frames"] = output.frames;
    effective["steps_run"] = output.steps;
    return {{"video_b64", encode_mp4(Clip{frames.data(), output.frames}, output.width, output.height, fps, false)},
            {"format", "mp4"}, {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_, options_;
  std::string device_;
  // The publisher's example (Diffusers): 832x480, 81 frames, guidance 5, 50 steps, flow shift 3 at 480p, UniPC.
  json defaults_{{"width", 832}, {"height", 480}, {"num_frames", 81}, {"fps", 16}, {"steps", 50}, {"seed", 84037},
                 {"guidance_scale", 5.0}, {"negative_prompt", ""}, {"flow_shift", 3.0}, {"sampler", "unipc"}};
  Device backend_;
  media::Wan runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_wan_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<WanBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
