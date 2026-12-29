#include "offload_option.h"
#include "buffered_media_queue.h"
#include "flux_image_3_pipeline.h"
#include "image_scale.h"
#include "latent_preview.h"
#include "png_encode.h"
#include "radeon.h"
#include "util.h"

#include <ggml-backend.h>
#include "ggml_cpu_backend.h"
#include <png.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace vc {
namespace {

using Device = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

Device open_device(const std::string& name, int threads) {
  if (threads < 1 || threads > 128) throw std::invalid_argument("invalid FLUX Image thread count");
  ggml_backend_load_all();
  Device result(ggml_backend_init_by_name(name.c_str(), nullptr), &ggml_backend_free);
  if (!result) throw std::runtime_error("FLUX Image device is unavailable " + name);
  if (media::is_cpu_backend(result.get())) media::set_cpu_threads(result.get(), threads);
  return result;
}

Device open_denoiser_blas(bool enabled, int threads, ggml_backend* image_backend) {
  Device blas(nullptr, &ggml_backend_free);
  if (!enabled) return blas;
  if (!media::is_cpu_backend(image_backend)) throw std::invalid_argument("FLUX Image cpu_blas requires a CPU device");
  blas.reset(ggml_backend_init_by_name("BLAS", nullptr));
  if (!blas) throw std::runtime_error("FLUX Image cpu_blas requires a GGML BLAS backend");
  const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(blas.get()));
  const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
  if (!set_threads) throw std::runtime_error("FLUX Image GGML BLAS backend cannot set its thread count");
  set_threads(blas.get(), threads);
  return blas;
}

struct RgbImage {
  unsigned width;
  unsigned height;
  std::vector<uint8_t> pixels;
};

// A picture of any size: scaled down to the 1024 pixels a side this engine takes, then cut around its centre to multiples
// of 16, as the publisher does (flux2/sampling.py default_prep).
RgbImage read_png(const std::string& bytes) {
  png_image png{};
  png.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&png, bytes.data(), bytes.size())) throw std::invalid_argument(png.message);
  const std::unique_ptr<png_image, decltype(&png_image_free)> release(&png, &png_image_free);
  if (png.width > 4096 || png.height > 4096) throw std::invalid_argument("FLUX Image references may have up to 4096 pixels a side");
  png.format = PNG_FORMAT_RGB;
  std::string pixels(PNG_IMAGE_SIZE(png), '\0');
  if (!png_image_finish_read(&png, nullptr, pixels.data(), 0, nullptr)) throw std::invalid_argument(png.message);
  int width = int(png.width), height = int(png.height);
  fit_side(pixels, width, height, 3, 1024);
  cut_sides(pixels, width, height, 3, 16);
  if (width < 64 || height < 64)
    throw std::invalid_argument("FLUX Image references need at least 64 pixels a side once the longest is scaled down to 1024");
  return {unsigned(width), unsigned(height), {pixels.begin(), pixels.end()}};
}

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_flux_image_request", std::move(detail), std::move(field));
}

// Publisher flux3/bbox.py to_canvas + generate.py caption without the upsampler: "<prompt> <rows as json.dumps>".
// Boxes are [y_min, x_min, y_max, x_max] in 0-1; rows carry them on the 0-1000 grid.
std::string box_caption(std::string prompt, const json& boxes) {
  const auto text = [](const json& value) { return value.dump(-1, ' ', false, json::error_handler_t::strict); };
  const auto grid = [&](const json& box) -> std::string {
    if (box.is_null() || (box.is_array() && box.empty())) return "null";
    if (!box.is_array() || box.size() != 4) throw std::invalid_argument("a box is [y_min, x_min, y_max, x_max]");
    std::string out = "[";
    for (size_t i = 0; i < 4; ++i) {
      if (!box[i].is_number()) throw std::invalid_argument("box coordinates must be numbers");
      // Python round(): ties to even, which nearbyint gives in the default rounding mode
      const auto value = std::nearbyint(std::clamp(box[i].get<double>(), 0.0, 1.0) * 1000.0);
      out += (i ? ", " : "") + std::to_string(int64_t(value));
    }
    return out + "]";
  };
  const auto field = [](const json& box, const char* key) { return box.contains(key) ? box.at(key) : json(); };
  const auto truthy = [](const json& value) {
    return !value.is_null() && !(value.is_string() && value.get_ref<const std::string&>().empty()) &&
           !(value.is_array() && value.empty()) && !(value.is_boolean() && !value.get<bool>()) &&
           !(value.is_number() && value.get<double>() == 0);
  };
  const auto as_text = [&](const json& value, const std::string& fallback) {
    if (!truthy(value)) return fallback;
    if (!value.is_string()) throw std::invalid_argument("box id, from and desc must be text");
    return value.get<std::string>();
  };
  std::string rows = "[";
  for (size_t i = 0; i < boxes.size(); ++i) {
    const auto& box = boxes[i];
    if (!box.is_object()) throw std::invalid_argument("each box must be an object");
    const auto id = text(as_text(field(box, "id"), "obj_" + std::to_string(i + 1)));
    const auto desc = text(as_text(field(box, "desc"), ""));
    if (i) rows += ", ";
    if (truthy(field(box, "bbox"))) {
      rows += "{\"id\": " + id + ", \"bbox\": " + grid(box.at("bbox")) + ", \"desc\": " + desc + "}";
    } else if (truthy(field(box, "src_bbox")) || truthy(field(box, "tgt_bbox"))) {
      rows += "{\"id\": " + id + ", \"from\": " + text(as_text(field(box, "from"), "")) + ", \"src_bbox\": " +
              grid(field(box, "src_bbox")) + ", \"tgt_bbox\": " + grid(field(box, "tgt_bbox")) + ", \"desc\": " + desc + "}";
    } else {
      throw std::invalid_argument("box " + std::to_string(i) + " has neither bbox nor src_bbox/tgt_bbox");
    }
  }
  while (!prompt.empty() && std::isspace(static_cast<unsigned char>(prompt.back()))) prompt.pop_back();
  return prompt + " " + rows + "]";
}

// Publisher flux3/bbox.py upsampling_input: the request the *_bbox system prompts expect.
std::string box_request(const std::string& prompt, const json& boxes) {
  auto begin = prompt.find_first_not_of(" \t\n\r\f\v");
  auto end = prompt.find_last_not_of(" \t\n\r\f\v");
  const auto stripped = begin == std::string::npos ? std::string() : prompt.substr(begin, end - begin + 1);
  return "ORIGINAL PROMPT:\n" + stripped +
         "\n\nLOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at "
         "the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, "
         "provenance value, null, and coordinate exactly:\n" + box_caption("", boxes).substr(1);
}

// Publisher bbox.reconcile, step 2: the user's boxes kept verbatim, adopting the upsampler's desc for each id.
// shortcut: no IoU renaming of re-planned boxes and no boxes the upsampler adds; port them if layout quality needs it.
std::string reconcile_boxes(const std::string& text, json boxes) {
  std::string caption = text;
  json rows = json::array();
  for (size_t i = text.size(); i-- > 0;) {
    if (text[i] != '[') continue;
    auto parsed = json::parse(text.substr(i), nullptr, false);
    if (parsed.is_discarded() || !parsed.is_array()) continue;
    rows = std::move(parsed);
    caption = text.substr(0, i);
    break;
  }
  for (size_t i = 0; i < boxes.size(); ++i) {
    auto& box = boxes[i];
    const auto& id = box.contains("id") && box["id"].is_string() && !box["id"].get_ref<const std::string&>().empty()
                         ? box["id"].get<std::string>() : "obj_" + std::to_string(i + 1);
    box["id"] = id;
    for (const auto& row : rows) {
      if (!row.is_object() || row.value("id", json()) != id || !row.contains("desc") || !row["desc"].is_string()) continue;
      auto desc = row["desc"].get<std::string>();
      const auto first = desc.find_first_not_of(" \t\n\r\f\v");
      if (first == std::string::npos) continue;
      box["desc"] = desc.substr(first, desc.find_last_not_of(" \t\n\r\f\v") - first + 1);
      break;
    }
  }
  return box_caption(caption, boxes);
}

media::FluxImage3WeightStorage weight_storage(const json& options) {
  const auto name = options.value("weight_storage", std::string("float32"));
  if (name == "float32") return media::FluxImage3WeightStorage::float32;
  if (name == "packed") return media::FluxImage3WeightStorage::packed;
  if (name == "bfloat16") return media::FluxImage3WeightStorage::bfloat16;
  throw std::invalid_argument("weight_storage must be float32, packed or bfloat16");
}

int activation_planes(const json& options) {
  const int planes = options.value("activation_planes", 0);
  if (planes == 0) return 0;
  if (planes != 2 && planes != 3) throw std::invalid_argument("activation_planes must be 0, 2 or 3");
  if (weight_storage(options) != media::FluxImage3WeightStorage::packed || options.value("float32_compute", false))
    throw std::invalid_argument("activation_planes needs weight_storage packed without float32_compute");
  return planes;
}

// Whether a recent Radeon's free memory cannot hold the denoiser and decoder, with 512 MiB for any request at all. The
// text encoder does not count: it is copied in layer by layer or runs on the CPU.
// shortcut: asked once, at load. A program that takes card memory later leaves a run without the option slow (FLUX.3 at
// 1024, 5 GB taken: 23 to 36 s a picture, main 26 to 89 s; 8 s with "auto"); ask per request if users meet it.
bool radeon_short_of_memory(const json& assets, const std::string& device) {
  ggml_backend_load_all();
  auto* found = ggml_backend_dev_by_name(device.c_str());
  if (!found || !media::is_recent_radeon(found)) return false;
  size_t free = 0, total = 0, needed = size_t(512) << 20;
  ggml_backend_dev_memory(found, &free, &total);
  for (const char* part : {"diffusion", "vae"}) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(assets.at(part).get<std::string>(), error);
    if (!error) needed += bytes;  // a directory of safetensors is left to the load to report
  }
  return needed > free;
}

// Automatic offload streams text layers while the denoiser stays resident. On AMD cards with up to 24 GB, part of the
// denoiser then also waits in system memory: the card gives back the room of six joint blocks ("streamed_layers": 6).
// Without the option, a Radeon that is short of memory from the start does the same.
json flux_options(json options, const json& assets) {
  if (!options.contains("offload") && radeon_short_of_memory(assets, options.value("device", "CUDA0")))
    options["offload"] = "auto";
  if (const auto offload = parse_offload(options); offload.streams())
    options["stream_text"] = true, options.emplace("streamed_layers", 6);
  else if (offload.mode == Offload::Mode::none)
    options.update({{"stream_text", false}, {"pin_text_weights", false}, {"streamed_layers", 0},
                    {"text_device", options.value("device", "CUDA0")}});
  return options;
}

media::FluxImage3Tuning flux_tuning(const json& options, ggml_backend* image_backend, ggml_backend* text_backend,
                                  const std::filesystem::path& text_path) {
  const bool automatic = parse_offload(options).streams();
  const bool pinnable = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(image_backend)) != nullptr;
  const bool text_q8 = options.value("text_q8", false);
  const bool map_cpu_text = automatic && !pinnable && media::is_cpu_backend(text_backend) &&
                            !options.value("text_float32", true) && !text_q8 && text_path.extension() == ".gguf";
  media::FluxImage3Tuning tuning{options.value("float32_compute", false), options.value("text_float32_compute", false),
          automatic ? pinnable : options.value("pin_text_weights", false), text_q8,
          options.value("prompt_cache_mb", size_t(0)) << 20, options.value("prompt_upsampler", false),
          activation_planes(options), options.value("float16_activations", false), map_cpu_text};
  tuning.bfloat16_matmuls = options.value("bfloat16_matmuls", false);
  tuning.float16_sums = options.value("float16_sums", false);
  tuning.bfloat16_conditioning = options.value("bfloat16_conditioning", false);
#if defined(__APPLE__) && TARGET_OS_OSX
  const bool direct_vae_encode = weight_storage(options) == media::FluxImage3WeightStorage::packed &&
                                 std::string_view(ggml_backend_name(image_backend)).starts_with("MTL");
#else
  constexpr bool direct_vae_encode = false;
#endif
  tuning.direct_vae_encode = options.value("direct_vae_encode", direct_vae_encode);
  tuning.fused_attention = options.value("fused_attention", false);
  tuning.cpu_repack = options.value("cpu_repack", false);
  tuning.streamed_layers = options.value("streamed_layers", 0);
  // "none" stops lending on a Radeon. An NVIDIA card lends with it too: q4_k at 1024x1024 needs that on 12 GB.
  tuning.lend_blocks = parse_offload(options).mode != Offload::Mode::none ||
                       std::string_view(ggml_backend_name(image_backend)).starts_with("CUDA");
  return tuning;
}

class FluxImageBackend final : public Backend {
 public:
  FluxImageBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.at("identity")),
        options_(flux_options(config.value("options", json::object()), config.at("assets"))),
        device_(options_.value("device", "CUDA0")), image_backend_(open_device(device_, options_.value("threads", 6))),
        text_backend_(open_device(options_.value("text_device", std::string("CPU")), options_.value("text_threads", 6))),
        denoiser_blas_(open_denoiser_blas(options_.value("cpu_blas", false), options_.value("threads", 6),
                                          image_backend_.get())),
        runtime_(config.at("assets").at("diffusion").get<std::string>(), config.at("assets").at("text").get<std::string>(),
                 config.at("assets").at("vae").get<std::string>(), image_backend_.get(), text_backend_.get(),
                 weight_storage(options_), options_.value("text_float32", true), options_.value("stream_text", false),
                 options_.value("direct_vae_decode", false), denoiser_blas_.get(),
                 flux_tuning(options_, image_backend_.get(), text_backend_.get(), config.at("assets").at("text").get<std::string>())),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    if (options_.value("prompt_upsampler", false)) {
      std::ifstream input(config.at("assets").at("upsampler_prompts").get<std::string>());
      if (!input) throw std::runtime_error("could not open the FLUX upsampler system prompts");
      upsampler_prompts_ = json::parse(input);
      for (const char* key : {"t2i", "t2i_bbox"}) upsampler_prompts_.at(key).get<std::string>();
    }
    queue_.start();
  }

  ~FluxImageBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  bool takes_preview() const override { return true; }
  json info() const override {
    return {{"backend", "flux-image-3"}, {"task", "image"}, {"device", device_}, {"reference_image", true}};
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
        return invalid(key, "the distilled FLUX Image backend does not accept this setting");
      }
    }
    if (auto error = validate(settings)) return error;
    if (settings.at("prompt_upsampling") == true) {
      if (upsampler_prompts_.is_null())
        return invalid("prompt_upsampling", "start the server with the prompt_upsampler option to upsample prompts");
      if (!request.reference.empty() || !request.image_references.empty())
        return invalid("prompt_upsampling", "edit upsampling needs the reference images in the upsampler; not supported");
    }
    if (!request.reference.empty()) request.image_references.push_back(std::move(request.reference));
    if (request.image_references.size() > 10) return invalid("images", "FLUX Image accepts up to ten references");
    std::vector<RgbImage> references;
    try {
      for (const auto& bytes : request.image_references) references.push_back(read_png(bytes));
    } catch (const std::exception& error) {
      return invalid("images", error.what());
    }
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, count = request.count, preview = request.preview, prompt = std::move(request.prompt), settings = std::move(settings),
                          references = std::move(references)]() mutable {
                           return queue_.images(count, settings, [&] { return generate(prompt, settings, references, preview); });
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
      if (extent < 64 || extent > 1024 || extent % 16)
        return invalid(field, "dimensions must have sides from 64 to 1024 and divisible by 16");
    }
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || steps.get<int64_t>() < 1 || steps.get<int64_t>() > 100)
      return invalid("steps", "expected an integer between 1 and 100");
    if (!settings.at("prompt_upsampling").is_boolean()) return invalid("prompt_upsampling", "expected true or false");
    const auto& shift = settings.at("flow_shift");
    if (!shift.is_number() || !(shift.get<double>() >= 0.01 && shift.get<double>() <= 20))
      return invalid("flow_shift", "expected a number from 0.01 to 20");
    if (settings.at("guidance_scale") != 1) return invalid("guidance_scale", "the distilled checkpoint uses guidance scale 1");
    if (const auto& boxes = settings.at("boxes"); !boxes.is_null()) {
      try {
        box_caption("", boxes);
      } catch (const std::exception& error) {
        return invalid("boxes", error.what());
      }
    }
    return {};
  }

  json generate(const std::string& prompt, const json& settings, const std::vector<RgbImage>& images, bool preview) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    const auto check_cancel = [this] {
      if (cancelled_.load()) throw std::runtime_error("FLUX Image generation cancelled");
    };
    std::vector<media::FluxImage3Reference> references;
    references.reserve(images.size());
    for (const auto& image : images) references.push_back({int(image.width), int(image.height), image.pixels});
    const int width = settings.at("width"), height = settings.at("height"), steps = settings.at("steps");
    const auto& boxes = settings.at("boxes");
    const bool boxed = !boxes.is_null() && !boxes.empty();
    auto caption = boxed ? box_caption(prompt, boxes) : prompt;
    if (settings.at("prompt_upsampling") == true) {
      // Publisher flux3/pup.py for text-to-image: greedy, presence penalty 1.5, at most 3584 new tokens.
      auto text = runtime_.upsample(upsampler_prompts_.at(boxed ? "t2i_bbox" : "t2i").get<std::string>(),
                                    boxed ? box_request(prompt, boxes) : prompt, 3584, 1.5f, check_cancel);
      const auto first = text.find_first_not_of(" \t\n\r\f\v");
      if (first == std::string::npos) throw std::runtime_error("the FLUX prompt upsampler returned an empty prompt");
      text = text.substr(first, text.find_last_not_of(" \t\n\r\f\v") - first + 1);
      caption = boxed ? reconcile_boxes(text, boxes) : text;
    }
    std::string picture;
    std::function<void(std::span<const float>)> show;
    if (preview) show = [&](std::span<const float> latent) {
      picture = preview_png(latent.data(), latent.size() / kFluxPreview.channels, width / 8, height / 8, kFluxPreview);
    };
    auto output = runtime_.generate(caption, width, height, steps, settings.at("seed").get<uint64_t>(), references, check_cancel,
                                    {}, settings.at("flow_shift").get<float>(),
                                    [&](int step) { queue_.progress(step, steps, std::move(picture)); }, show);
    check_cancel();
    auto effective = identity_;
    effective.update(settings);
    if (boxes.is_null()) effective.erase("boxes");
    if (caption != prompt) effective["prompt"] = caption;  // the caption the image model received, as the publisher reports it
    effective["model"] = name_;
    effective["steps_run"] = steps;
    return {{"image_b64", base64(encode_png(output.rgb.data(), width, height, 3))}, {"format", "png"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  json defaults_{{"width", 512}, {"height", 512}, {"steps", 16}, {"guidance_scale", 1}, {"seed", 417}, {"boxes", nullptr},
                 {"prompt_upsampling", false}, {"flow_shift", 16}};
  json upsampler_prompts_;
  Device image_backend_;
  Device text_backend_;
  Device denoiser_blas_;
  media::FluxImage3Pipeline runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_flux_image_3_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<FluxImageBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
