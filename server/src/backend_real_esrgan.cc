// Real-ESRGAN upscaling: POST /v1/images/upscale and /v1/videos/upscale.

#include "buffered_media_queue.h"
#include "image_codec.h"
#include "png_encode.h"
#include "real_esrgan.h"
#include "util.h"
#include "video_upscale.h"

#include <atomic>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace vc {
namespace {

// Picture buffers are tens of MB. glibc raises its own thresholds to fit them and then keeps freed ones in each thread's
// arena, so peak memory grows with use. Fixing the mmap threshold, at glibc's ceiling, stops that. Process-wide.
void return_freed_memory() {
#ifdef __GLIBC__
  mallopt(M_MMAP_THRESHOLD, 32 << 20);
#endif
}

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_upscale_request", std::move(detail), std::move(field));
}

class RealEsrganBackend final : public Backend {
 public:
  RealEsrganBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")),
        model_(config.at("assets").at("model").get<std::string>(), config.at("assets").value("denoise", std::string()), device_,
               options_.value("threads", 4)),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (!model_.denoises()) defaults_.erase("denoise_strength");
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    return_freed_memory();
#ifndef _WIN32
    // Captured HIP graphs give this model no speed, and capturing one for every tile grew the process (RX 7900 XTX, 128 px
    // tiles: +25 MiB of host memory per 100 requests). ggml reads this at its first computation.
    if (device_.starts_with("ROCm")) setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
    queue_.start(true);
  }

  ~RealEsrganBackend() override { shutdown(); }
  std::string kind() const override { return "upscale"; }
  json info() const override {
    return {{"backend", "real-esrgan"}, {"task", "upscale"}, {"device", device_}, {"scale", model_.scale()},
            {"network", model_.description()}};
  }
  json stats() override { return json::object(); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    const bool video = !request.video.empty();
    settings["output_format"] = video ? "mp4" : "png";
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "this upscaler does not accept this setting");
      }
    }
    if (auto error = validate(settings)) return error;
    const auto& format = settings.at("output_format");
    if (video ? format != "mp4" : format != "png" && format != "jpg" && format != "jpeg" && format != "webp" &&
                                      format != "bmp" && format != "tif" && format != "tiff")
      return invalid("output_format", video ? "videos are returned as mp4" : "expected png, jpg, webp, bmp or tiff");
    if (video) {
      auto clip = std::make_shared<std::string>(std::move(request.video));
      return queue_.submit(request.deadline_ns, std::move(sink),
                           [this, clip = std::move(clip), ffmpeg = std::move(request.ffmpeg), settings = std::move(settings)] {
                             return rejecting([&] { return upscale_clip(*clip, ffmpeg, settings); });
                           },
                           handle);
    }
    if (settings.at("fps") != 0) return invalid("fps", "fps applies to videos");
    auto image = std::make_shared<media::SrImage>();
    std::string why;
    try {
      if (const char* from = picture_demuxer(request.reference))
        request.reference = convert_picture(request.ffmpeg, request.reference, from, "png");
    } catch (const std::exception& error) {
      return invalid("image", error.what());
    }
    if (!decode_image(request.reference, *image, &why)) return invalid("image", why);
    if ((format == "jpg" || format == "jpeg") && image->channels == 4)
      return invalid("output_format", "a picture with transparency is not saved as jpg; use png");
    // On a card, the PNG of one picture is made on the CPU: the next queued picture is upscaled during that time. It takes a
    // second seat (max_inflight 2), which the catalog gives CUDA and ROCm.
    auto ahead = std::make_shared<std::optional<media::SrImage>>();
    BufferedMediaQueue::Prepare prepare = [this, image, ahead, options = engine_options(settings)](const std::atomic<bool>& cancelled) {
      try {
        *ahead = model_.upscale(*image, options, [&] { return cancelled.load(); });
      } catch (...) {  // run() upscales it again and reports the error
      }
    };
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, image = std::move(image), ahead, ffmpeg = std::move(request.ffmpeg), settings = std::move(settings)] {
                           return rejecting([&] { return upscale(*image, ffmpeg, settings, std::move(*ahead)); });
                         },
                         handle, std::move(prepare));
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  // The engine and the video reader throw std::invalid_argument for what was asked of them wrongly: a 400, not a 500.
  template <class Run>
  static json rejecting(Run&& run) {
    try {
      return run();
    } catch (const std::invalid_argument& error) {
      throw MediaRejected(invalid("", error.what()));
    }
  }

  static Error validate(const json& settings) {
    const auto whole = [&](const char* field, int low, int high) {
      const auto& value = settings.at(field);
      return value.is_number_integer() && value.get<int64_t>() >= low && value.get<int64_t>() <= high;
    };
    if (!whole("tile", 0, 1 << 16)) return invalid("tile", "expected an integer from 0 (no tiles) to 65536");
    if (!whole("tile_pad", 0, 1024)) return invalid("tile_pad", "expected an integer from 0 to 1024");
    if (!whole("pre_pad", 0, 1024)) return invalid("pre_pad", "expected an integer from 0 to 1024");
    if (!whole("repeats", 1, 4)) return invalid("repeats", "expected an integer from 1 to 4");
    const auto& outscale = settings.at("outscale");
    if (!outscale.is_number() || !(outscale.get<double>() >= 0 && outscale.get<double>() <= 16))
      return invalid("outscale", "expected a number up to 16, or 0 for the network's scale");
    const auto& fps = settings.at("fps");
    if (!fps.is_number() || !(fps.get<double>() >= 0 && fps.get<double>() <= 1000))
      return invalid("fps", "expected a frame rate up to 1000, or 0 to keep the video's");
    const auto& alpha = settings.at("alpha_upsampler");
    if (alpha != "realesrgan" && alpha != "bicubic") return invalid("alpha_upsampler", "expected realesrgan or bicubic");
    if (settings.contains("denoise_strength")) {
      const auto& strength = settings.at("denoise_strength");
      if (!strength.is_number() || !(strength.get<double>() >= 0 && strength.get<double>() <= 1))
        return invalid("denoise_strength", "expected a number from 0 to 1");
    }
    return {};
  }

  static media::SrOptions engine_options(const json& settings) {
    media::SrOptions options;
    options.tile = settings.at("tile");
    options.tile_pad = settings.at("tile_pad");
    options.pre_pad = settings.at("pre_pad");
    options.repeats = settings.at("repeats");
    options.outscale = settings.at("outscale");
    options.alpha_network = settings.at("alpha_upsampler") == "realesrgan";
    if (settings.contains("denoise_strength")) options.denoise_strength = settings.at("denoise_strength");
    return options;
  }

  json effective(const json& settings, int width, int height) const {
    auto out = identity_;
    out.update(settings);
    out["model"] = name_;
    out["width"] = width;
    out["height"] = height;
    return out;
  }

  json upscale(const media::SrImage& image, const std::string& ffmpeg, const json& settings, std::optional<media::SrImage> ahead) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    const auto result = ahead ? std::move(*ahead)
                              : model_.upscale(image, engine_options(settings), [this] { return cancelled_.load(); });
    auto info = effective(settings, result.width, result.height);
    info.erase("fps");
    const auto format = settings.at("output_format").get<std::string>();
    auto picture = encode_png(result.bytes.data(), result.width, result.height, result.channels, result.deep ? 16 : 8);
    if (format != "png") {
      picture = convert_picture(ffmpeg, picture, "png_pipe", format, result.channels == 1);
    }
    return {{"image_b64", base64(picture)}, {"format", format}, {"effective", std::move(info)}, {"cache", json::array()}};
  }

  json upscale_clip(const std::string& clip, const std::string& ffmpeg, const json& settings) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    const auto result = upscale_video(
        ffmpeg, clip, model_, engine_options(settings), settings.at("fps").get<double>(),
        [this] { return cancelled_.load(); }, [this](int frames, int total) { queue_.progress(frames, total); });
    auto info = effective(settings, result.width, result.height);
    info["fps"] = result.fps;
    info["frames"] = result.frames;
    return {{"video_b64", base64(result.mp4)}, {"format", "mp4"}, {"effective", std::move(info)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  // inference_realesrgan.py's defaults, and sd.cpp's repeats.
  json defaults_{{"outscale", 0}, {"tile", 0}, {"tile_pad", 10}, {"pre_pad", 0}, {"alpha_upsampler", "realesrgan"},
                 {"denoise_strength", 0.5}, {"fps", 0}, {"repeats", 1}};
  media::RealEsrgan model_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_real_esrgan_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<RealEsrganBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
