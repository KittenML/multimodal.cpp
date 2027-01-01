#include "offload_option.h"
#include "ggml_cpu_backend.h"
#include "latent_preview.h"
#include <utility>
#include "png_encode.h"
#include "buffered_media_queue.h"
#include "qwen_image_21_pipeline.h"
#include "util.h"

#include <limits>
#include <png.h>

#include <ggml-backend.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <utility>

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
  image.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;  // 16-bit with no gamma chunk is sRGB, not linear light
  media::QwenImage21Reference reference{{int(image.width), int(image.height)}, std::vector<uint8_t>(PNG_IMAGE_SIZE(image))};
  if (!png_image_finish_read(&image, nullptr, reference.rgba.data(), 0, nullptr)) throw std::invalid_argument(image.message);
  return reference;
}

Error invalid(std::string field, std::string message) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_qwen_image_request", std::move(message), std::move(field));
}

// Shared offload option: stream the denoising blocks that do not fit on the device beside what a request needs.
class Placement {
 public:
  Placement(const json& options, const std::string& device, const std::filesystem::path& root)
      : offload_(parse_offload(options)), fixed_(options.value("stream_denoise_blocks", false)),
        partial_(options.value("flash_attention", false)) {
    if (device == "CPU") offload_.mode = Offload::Mode::none;
    // Turbo in FP32 streams every block by its own settings: "auto" does not keep more on the device.
    if (fixed_ && offload_.mode == Offload::Mode::automatic) offload_.mode = Offload::Mode::unset;
    // An NVIDIA GPU without the option keeps every block on the card, as before, while that works. When the transformer
    // alone does not fit, or a load or request runs out of memory, the blocks are placed as with "auto".
    // shortcut: Windows pages instead of failing, so a card that holds the transformer but not the request still pages there.
    when_short_ = offload_.mode == Offload::Mode::unset && !fixed_ && partial_ && device.starts_with("CUDA");
    if (when_short_) offload_.mode = Offload::Mode::automatic;
    if (!offload_.streams()) return;
    media::load_backends();
    device_ = ggml_backend_dev_by_name(device.c_str());
    if (!device_) throw std::invalid_argument("Qwen Image device not found: " + device);
    available_ = free_at_start_ = free_memory();
    // Keep 1 GiB free: with two large references an RX 7900 XTX was 98% full, the driver paged and the denoiser took twice as long.
    available_ -= std::min(available_, size_t(1) << 30);
    if (offload_.mode == Offload::Mode::budget) available_ = std::min(available_, size_t(offload_.budget_mib) << 20);
    measured_ = available_;
    std::error_code missing;
    const auto gguf = std::filesystem::file_size(root / "transformer.gguf", missing);
    // shortcut: resident need = the whole transformer file + the measured rest of the largest 1024x1024 phase: 8,017 MiB for
    // an edit on an RX 7900 XTX with the direct VAE convolution; without it the im2col buffer needs the 16,204 MiB streamed
    // peak of an RTX 4090 + 2 GiB for edit references. Re-measure if the pack changes.
    // Metal keeps the larger figure, which streams the blocks on the same Macs as before the direct VAE convolution: the
    // smaller one was measured on ROCm with flash attention, and Metal computes the attention scores in parts only for
    // streamed blocks.
    const bool direct_vae = options.value("direct_vae_convolution", false) && !device.starts_with("MTL");
    const size_t rest_mib = direct_vae ? 8'192 : 16'204 + 2'048;
    transformer_ = missing ? size_t(15) << 30 : size_t(gguf);
    resident_ = (rest_mib << 20) + transformer_;
  }

  // How many blocks a request streams. resident_ covers one 1024x1024 reference. Each further cached reference token keeps its
  // keys and values: 0.55 MiB (measured).
  int streamed_blocks(size_t cached_tokens, bool edit) const {
    if (offload_.mode == Offload::Mode::none) return 0;
    if (!offload_.streams()) return fixed_ ? kBlocks : 0;
    const size_t resident = when_short_ && tokens_ < failed_ ? transformer_ : resident_;  // try first, estimate after
    if (resident + extra(cached_tokens) <= available_) return 0;
    return partial_ ? streamed_within(available_, need(cached_tokens, edit)) : kBlocks;
  }

  // Call them before and after a load for streaming: note what the model holds on the device besides copies of blocks.
  void unloaded() { others_ = offload_.streams() ? used_memory() : 0; }
  void loaded() {
    const size_t used = offload_.streams() ? used_memory() : 0;
    idle_ = used > others_ ? used - others_ : 0;
  }

  // Another program took memory after the copies were made. Linux and CUDA then show a full device. Windows moves the copies
  // out, so less is in use than they take.
  bool crowded(int streamed) const {
    const size_t copies = (kBlocks - streamed) * (transformer_ / kBlocks);
    return offload_.streams() && copies > 0 && (free_memory() < (size_t(7) << 28) || used_memory() < copies);
  }

  // The same for such a model without copies of blocks or request memory on the device. GGML keeps scratch memory of earlier
  // requests, more after an edit than after an image.
  int streamed_now(size_t cached_tokens, bool edit) const {
    const size_t used = used_memory(), needed = need(cached_tokens, edit);
    return streamed_within(available_ > used ? available_ - used : 0, needed > idle_ ? needed - idle_ : 0);
  }

  // Call it first for each request, with its picture and reference tokens. After a request for which the resident model had
  // no room, only smaller ones try it again: a large edit must not slow every later picture.
  void start_request(size_t picture_tokens, size_t cached_tokens) {
    tokens_ = picture_tokens + cached_tokens;
    cached_ = cached_tokens;
    available_ = tokens_ < too_large_ ? measured_ : 0;
  }

  // The resident model or its request did not fit after all, for example because another program took memory. False: nothing to change.
  bool give_up_resident() {
    if (!offload_.streams() || available_ == 0) return false;
    if (when_short_ && tokens_ < failed_) {
      failed_ = tokens_;
      // Next as "auto": what fits beside the request stays on the card. Where its estimate keeps everything there, which
      // just failed, do not run the same placement again.
      if (resident_ + extra(cached_) > available_) return true;
    }
    available_ = 0;
    too_large_ = tokens_;
    return true;
  }

  // The streamed model did not load either: let the next request try the resident one again.
  void allow_resident() {
    available_ = measured_;
    too_large_ = failed_ = std::numeric_limits<size_t>::max();
  }

  // Call it on each load that streams: says once that runs are slower, unless the user asked for streaming.
  void tell() const {
    if (when_short_ && !std::exchange(told_, true))
      std::fprintf(stderr, "note: Qwen Image does not fit in the free GPU memory: part of it waits in system memory and is "
                           "copied in while it runs, which is slower\n");
  }

 private:
  static constexpr int kBlocks = media::QwenImage21Pipeline::kDenoiseBlocks;

  static size_t extra(size_t cached_tokens) {
    return (cached_tokens > 4096 ? cached_tokens - 4096 : 0) * ((size_t(1) << 20) * 55 / 100);
  }
  // Measured at 1024x1024 with every block streamed, so with the two blocks that streaming itself takes, and 1 GiB more: with
  // 1.4 GiB free an RX 9070 XT took three times as long for the first decode after an edit.
  static size_t need(size_t cached_tokens, bool edit) { return (size_t(edit ? 10'240 : 5'888) << 20) + extra(cached_tokens); }
  int streamed_within(size_t memory, size_t request) const {
    const size_t kept = memory > request ? (memory - request) / (transformer_ / kBlocks) : 0;
    return kBlocks - int(std::min<size_t>(kept, kBlocks - 1));
  }
  size_t free_memory() const {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(device_, &free, &total);
    return free;
  }
  size_t used_memory() const {
    const size_t free = free_memory();
    return free_at_start_ > free ? free_at_start_ - free : 0;
  }

  Offload offload_;
  bool fixed_, partial_, when_short_ = false;
  mutable bool told_ = false;
  ggml_backend_dev_t device_ = nullptr;
  size_t transformer_ = 0, resident_ = 0, available_ = 0, measured_ = 0;
  size_t free_at_start_ = 0, others_ = 0, idle_ = 0;
  size_t tokens_ = 0, cached_ = 0, too_large_ = std::numeric_limits<size_t>::max();
  size_t failed_ = std::numeric_limits<size_t>::max();  // the smallest request that failed with every block resident
};

// The option resident_text: true keeps as many text encoder layers on the device as free memory allows, a number at most
// that many; false or unset streams every layer.
size_t resident_text_layers(const json& set) {
  const auto value = set.value("resident_text", json(false));
  if (value.is_number_unsigned()) return value.get<size_t>();
  return value.get<bool>() ? std::numeric_limits<size_t>::max() : 0;
}

class QwenImageBackend final : public Backend {
 public:
  QwenImageBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.at("identity")),
        noise_path_(config.value("options", json::object()).value("benchmark_noise", "")),
        device_(config.value("options", json::object()).value("device", "CPU")),
        limits_(media::qwen_image_21_limits(device_)),
        config_(config),
        placement_(options(), device_, config.at("assets").at("root").get<std::string>()),
        streams_(placement_.streamed_blocks(0, true) > 0),
        queue_([this] { cancelled_.store(true); }) {
    try {
      runtime_ = load();
    } catch (const std::exception&) {  // the card holds less than it seemed to
      if (streams_ || !placement_.give_up_resident()) throw;
      streams_ = true;
      runtime_ = load();
    }
    if (streams_) placement_.loaded();
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = check(defaults_)) throw std::invalid_argument(error.message);
    queue_.start(parse_offload(options()).mode != Offload::Mode::budget);  // encode_ahead takes 0.5 GB more
  }

  ~QwenImageBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  // The kept text encoder layers (resident_text) go back while another model is on the device.
  void share_device(bool shared) override {
    shared_ = shared;
    std::shared_lock lock(runtime_mutex_);
    if (runtime_) runtime_->share_device(shared);
  }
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
    if (auto error = check_resolution(settings)) return error;  // the references are scaled by it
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
          if (std::max(last.width, last.height) > 2 * limits_.output_resolution)
            return invalid("image", "Qwen Image reference aspect ratio is too large for this device");
          reference_tokens += size_t(last.width / 16) * (last.height / 16);
          if (reference_tokens >= limits_.latent_tokens)
            return invalid("image", "Qwen Image edit exceeds the combined latent token limit" + beyond_base_limits());
          references.push_back(std::move(reference));
        }
        // The picture follows the shape of the last reference. A side above the largest one shrinks the shape to it;
        // a side that the request sets stays as it is and does not shrink the other one.
        const bool free_width = !request.settings.contains("width"), free_height = !request.settings.contains("height");
        const auto output = media::qwen_image_21_output_extent({free_width ? last.width : 0, free_height ? last.height : 0},
                                                              limits_.side);
        if (free_width) settings["width"] = output.width;
        if (free_height) settings["height"] = output.height;
      } catch (const std::invalid_argument& error) {
        return invalid("image", error.what());
      }
    } else if (request.settings.contains("output_resolution")) {
      if (!request.settings.contains("width")) settings["width"] = settings.at("output_resolution");
      if (!request.settings.contains("height")) settings["height"] = settings.at("output_resolution");
    }
    // A schedule from the configuration fits its own step count only: a request for another count gets even steps.
    if (auto& own = settings.at("sigmas"); own.is_array() && !request.settings.contains("sigmas") &&
                                           request.settings.contains("steps") && settings.at("steps") != own.size())
      own = nullptr;
    if (auto error = check(settings)) return error;
    if (const auto& sigmas = settings.at("sigmas"); sigmas.is_array()) {
      if (request.settings.contains("steps") && settings.at("steps") != sigmas.size())
        return invalid("steps", "sigmas sets the number of steps: leave steps out or send " + std::to_string(sigmas.size()));
      settings["steps"] = sigmas.size();
    }
    const size_t target_tokens = size_t(settings.at("width").get<int>() / 16) * (settings.at("height").get<int>() / 16);
    if (target_tokens + reference_tokens > limits_.latent_tokens)
      return invalid("image", "Qwen Image edit exceeds the combined latent token limit" + beyond_base_limits());
    const auto deadline = request.deadline_ns;
    const auto prepared = std::make_shared<media::QwenImage21Prompt>();
    BufferedMediaQueue::Prepare prepare;
    if (references.empty())
      prepare = [this, prepared, prompt = request.prompt, settings](const std::atomic<bool>& cancelled) {
        *prepared = encode_ahead(prompt, settings, cancelled);
      };
    return queue_.submit(deadline, std::move(sink),
                         [this, prepared, count = request.count, prompt = std::move(request.prompt), settings = std::move(settings),
                          references = std::move(references), reference_tokens, preview = request.preview]() mutable {
                           // The pictures differ only in seed. Leave a prompt prepared on the other queue alone.
                           media::QwenImage21RepeatedInputs inputs;
                           const bool repeat = count > 1 && device_.starts_with("CUDA") && prepared->positive.empty() &&
                                               prepared->negative.empty() && !resident_text_layers(options());
                           return queue_.images(count, settings, [&] {
                             return generate(prompt, settings, references, reference_tokens, *prepared, preview,
                                             repeat ? &inputs : nullptr);
                           });
                         }, handle, std::move(prepare));
  }

  bool takes_preview() const override { return true; }
  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  json options() const { return config_.value("options", json::object()); }

  std::unique_ptr<media::QwenImage21Pipeline> load() const {
    const auto& assets = config_.at("assets");
    const auto root = assets.at("root").get<std::string>();
    const auto set = options();
    const auto on = [&](const char* name) { return set.value(name, false); };
    auto pipeline = std::make_unique<media::QwenImage21Pipeline>(
        root, assets.value("shared_root", root), set.value("threads", 4), device_, true, device_ != "CPU", on("discard_text_pages"),
        on("stream_edit_text"), on("accelerator_vision"), on("stream_text_weights"), on("cpu_blas"), streams_,
        on("cache_edit_prefix"), on("transpose_attention_values"), on("direct_vae_convolution"), on("bf16_denoise_gemm"),
        on("flash_attention"), on("accelerator_text"), on("float16_sums"), set.value("spare_denoise_blocks", 0),
        // Only beside a denoiser that is on the device whole, and never past a budget that the user set.
        streams_ || parse_offload(set).mode == Offload::Mode::budget ? 0 : resident_text_layers(set), on("page_lock_text"));
    if (streams_) placement_.tell();
    pipeline->shift_sigmas = set.value("shift_sigmas", true);
    if (shared_) pipeline->share_device(true);
    return pipeline;
  }

  // Why a request that the publisher's pipeline takes is refused here; empty where the full limits apply.
  std::string beyond_base_limits() const {
    return limits_.side == media::kQwenImage21FullLimits.side ? "" : " (larger requests need an NVIDIA GPU under Linux x86-64)";
  }

  Error check_resolution(const json& settings) const {
    const auto& resolution = settings.at("output_resolution");
    if (!resolution.is_number_integer() || resolution < 32 || resolution > limits_.output_resolution)
      return invalid("output_resolution", "expected an integer between 32 and " + std::to_string(limits_.output_resolution) +
                                              beyond_base_limits());
    return {};
  }

  Error check(const json& settings) const {
    for (const char* axis : {"width", "height"}) {
      const auto& value = settings.at(axis);
      if (!value.is_number_integer()) return invalid(axis, "dimensions must be integers");
      const auto size = value.get<int64_t>();
      if (size < 32 || size > limits_.side || size % 32)
        return invalid(axis, "dimensions must be multiples of 32 from 32 to " + std::to_string(limits_.side) + beyond_base_limits());
    }
    const auto& steps = settings.at("steps");
    if (!steps.is_number_integer() || steps.get<int64_t>() < 1 || steps.get<int64_t>() > 100)
      return invalid("steps", "expected an integer between 1 and 100");
    const auto& guidance = settings.at("guidance_scale");
    if (!guidance.is_number() || !(guidance.get<double>() > 0 && guidance.get<double>() <= 100))
      return invalid("guidance_scale", "expected a positive number no greater than 100");
    const auto& negative = settings.at("negative_prompt");
    if (!negative.is_null() && !negative.is_string()) return invalid("negative_prompt", "expected a text value");
    if (auto error = check_resolution(settings)) return error;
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

  // The prompt of the next request, while the current one runs. Empty when that fails: the request then reports the reason.
  media::QwenImage21Prompt encode_ahead(const std::string& prompt, const json& settings, const std::atomic<bool>& cancelled) {
    std::shared_lock lock(runtime_mutex_);
    if (!runtime_ || streams_) return {};
    try {
      const auto& negative = settings.at("negative_prompt");
      std::optional<std::string_view> negative_prompt;
      if (negative.is_string()) negative_prompt = negative.get_ref<const std::string&>();
      return runtime_->prepare(prompt, negative_prompt, settings.at("guidance_scale").get<float>(), [&] {
        if (cancelled) throw std::runtime_error("Qwen Image generation cancelled");
      });
    } catch (const std::exception&) {
      return {};
    }
  }

  json generate(const std::string& prompt, const json& settings, const std::vector<media::QwenImage21Reference>& references,
                size_t reference_tokens, const media::QwenImage21Prompt& prepared, bool preview,
                media::QwenImage21RepeatedInputs* repeated) {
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
    std::vector<float> sigmas;
    if (settings.at("sigmas").is_array()) sigmas = settings.at("sigmas").get<std::vector<float>>();
    const auto guidance = negative_prompt ? settings.at("guidance_scale").get<float>() : 1.0f;
    std::string picture;
    std::function<void(std::span<const float>)> show;
    if (preview) show = [&](std::span<const float> latent) {
      picture = preview_png(latent.data(), latent.size() / kQwenPreview.channels, width / 16, height / 16, kQwenPreview);
    };
    const auto render = [&] {
      try {
        return runtime_->generate(prompt, width, height, steps, settings.at("seed").get<uint64_t>(), check_cancel, noise,
                                  references, settings.at("output_resolution").get<int>(), negative_prompt, guidance, sigmas,
                                  prepared, [&](int step) { queue_.progress(step, steps, std::exchange(picture, {})); }, show,
                                  repeated);
      } catch (const media::QwenImage21PromptTooLong& error) {  // only the pipeline can count the tokens
        throw MediaRejected(invalid("prompt", error.what() + beyond_base_limits()));
      }
    };
    const size_t cached_tokens = reference_tokens * (negative_prompt && guidance > 1.0f ? 2 : 1);  // guidance caches them per prompt
    placement_.start_request(size_t(width / 16) * size_t(height / 16), cached_tokens);
    constexpr int all = media::QwenImage21Pipeline::kDenoiseBlocks;
    const auto reload = [&](bool streams) {
      std::lock_guard lock(runtime_mutex_);
      if (repeated) *repeated = {};
      runtime_.reset();  // free the old placement first
      placement_.unloaded();
      streams_ = streams;
      staged_blocks_ = wanted_blocks_ = all;
      try {
        runtime_ = load();
        if (streams) placement_.loaded();
      } catch (const std::exception&) {
        if (streams) placement_.allow_resident();
        throw;
      }
    };
    const auto place = [&] {
      const int streamed = placement_.streamed_blocks(cached_tokens, !references.empty());
      if (!runtime_ || (streamed > 0) != streams_) {
        try {
          reload(streamed > 0);
        } catch (const std::exception&) {
          if (streamed || !placement_.give_up_resident()) throw;
          return reload(true);
        }
      }
      if (!streams_ || (streamed == wanted_blocks_ && !placement_.crowded(staged_blocks_))) return;
      wanted_blocks_ = streamed;
      staged_blocks_ = runtime_->stream_denoise_blocks(all);  // frees the copies, to see what there is room for
      if (streamed < all)
        staged_blocks_ = runtime_->stream_denoise_blocks(
            std::max(streamed, placement_.streamed_now(cached_tokens, !references.empty())));
    };
    const auto image = [&] {
      for (;;) {  // each failure leaves less on the device
        place();
        try {
          return render();
        } catch (const media::QwenImage21OutOfMemory&) {
          if (repeated) *repeated = {};
          if (streams_ && staged_blocks_ < all)
            staged_blocks_ = runtime_->stream_denoise_blocks(all);  // no reload: only without the copies
          else if (streams_ || !placement_.give_up_resident())
            throw;
        }
      }
    }();
    check_cancel();
    auto effective = identity_;
    effective.update(settings);
    effective["guidance_scale"] = guidance;
    if (!negative_prompt) effective.erase("negative_prompt");
    if (sigmas.empty()) effective.erase("sigmas");
    if (references.empty()) effective.erase("output_resolution");
    effective["model"] = name_;
    effective["steps_run"] = steps;
    return {{"image_b64", base64(encode_png(image.rgba.data(), width, height, 4))},
            {"format", "png"}, {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json defaults_{{"width", 512}, {"height", 512}, {"steps", 12}, {"guidance_scale", 1}, {"seed", 417},
                 {"output_resolution", 1024}, {"negative_prompt", nullptr}, {"sigmas", nullptr}};
  std::string noise_path_;
  std::string device_;
  media::QwenImage21Limits limits_;  // on this device
  json config_;
  Placement placement_;
  bool streams_;  // the loaded model has its denoising blocks in host memory
  std::atomic<bool> shared_{false};  // another model is on the device (share_device)
  int staged_blocks_ = media::QwenImage21Pipeline::kDenoiseBlocks;  // how many the next request streams; the others have a copy on the device
  int wanted_blocks_ = staged_blocks_;  // how many it would be with the memory that was free at the start
  std::shared_mutex runtime_mutex_;  // replacing runtime_ waits for encode_ahead
  std::unique_ptr<media::QwenImage21Pipeline> runtime_;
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
