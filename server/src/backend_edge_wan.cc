#include "buffered_media_queue.h"
#include "latent_preview.h"
#include "ltx_weights.h"
#include "mp4_encode.h"
#include "offload_option.h"
#include "util.h"
#include "vc/h264.h"
#include "video_input.h"

#include <edge-dit.h>
#include <png.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <stdexcept>

namespace vc {
namespace {

void set_environment_default(const char* name, const char* value) {
#if defined(_WIN32)
  size_t needed = 0;
  if (getenv_s(&needed, nullptr, 0, name) == 0 && needed == 0) _putenv_s(name, value);
#else
  setenv(name, value, 0);
#endif
}

// Caller audio for LTX audio-to-video, interleaved float PCM.
struct ReferenceAudio {
  std::vector<float> pcm;
  int rate = 0, channels = 0;
};

struct ReferenceImage {
  uint32_t width = 0, height = 0;
  std::vector<uint8_t> rgb;
};

// Video editing: the source and what to redo of it. Inactive without frames.
struct Retake {
  SourceVideo source;
  float start = 0, end = 0;  // seconds
  bool video = true, audio = true, keep_source = true;
  explicit operator bool() const { return source.frames > 0; }
};

// The frames the engine redoes: whole latents (one frame, then groups of eight) that overlap the window, by the
// publisher's rule (edge_ltx_retake.patch).
std::pair<int, int> redone_frames(const Retake& retake) {
  int from = retake.source.frames, to = 0;
  if (!retake.video) return {0, 0};
  for (int k = 0; 8 * k - 7 < retake.source.frames; ++k) {
    const int first = std::max(0, 8 * k - 7), past = 8 * k + 1;
    if (static_cast<double>(past) / retake.source.fps > retake.start &&
        static_cast<double>(first) / retake.source.fps < retake.end) {
      from = std::min(from, first);
      to = std::max(to, std::min(past, retake.source.frames));
    }
  }
  return {from, to};
}

// The sound latents the engine redoes, as seconds: latent i covers [max(0, 4i - 3), 4i + 1) x 10 ms.
std::pair<double, double> redone_sound(const Retake& retake) {
  const double total = static_cast<double>(retake.source.frames) / retake.source.fps;
  double from = total, to = 0;
  for (int i = 0; 4 * i - 3 < total * 100; ++i) {
    const double first = std::max(0, 4 * i - 3) * 0.01, past = (4 * i + 1) * 0.01;
    if (past > retake.start && first < retake.end) {
      from = std::min(from, first);
      to = std::max(to, std::min(past, total));
    }
  }
  return {from, to};
}

// Interleaved sound as 48 kHz stereo, clamped: mono is duplicated.
std::vector<float> stereo_48k(const std::vector<float>& pcm, int rate, int channels) {
  const size_t frames = pcm.size() / channels;
  std::array<std::vector<float>, 2> channel;
  for (int c = 0; c < 2; ++c) {
    channel[c].resize(frames);
    for (size_t f = 0; f < frames; ++f) channel[c][f] = pcm[f * channels + std::min(c, channels - 1)];
    channel[c] = vc::resample(channel[c], rate, 48000);
  }
  std::vector<float> out(channel[0].size() * 2);
  for (size_t s = 0; s < channel[0].size(); ++s)
    for (int c = 0; c < 2; ++c) out[s * 2 + c] = std::clamp(channel[c][s], -1.f, 1.f);
  return out;
}

bool decode_png(std::string_view input, ReferenceImage& out) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  auto cleanup = std::unique_ptr<png_image, decltype(&png_image_free)>(&image, &png_image_free);
  if (!png_image_begin_read_from_memory(&image, input.data(), input.size()) ||
      !image.width || !image.height || image.width > 4096 || image.height > 4096) return false;
  image.format = PNG_FORMAT_RGB;
  image.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;  // 16-bit with no gamma chunk is sRGB, not linear light
  out.rgb.resize(PNG_IMAGE_SIZE(image));
  if (!png_image_finish_read(&image, nullptr, out.rgb.data(), 0, nullptr)) return false;
  out.width = image.width;
  out.height = image.height;
  return true;
}

}  // namespace

std::string encode_edge_mp4(ed_video_t video, int width, int height, int fps, bool include_audio,
                            std::shared_future<ed_video_t> complete = {}) {
  return encode_mp4(video, width, height, fps, include_audio, std::move(complete));
}

namespace {

class EdgeVideoBackend final : public Backend {
 public:
  EdgeVideoBackend(const std::string& name, const json& cfg)
      : name_(name), ltx_(cfg.value("backend", "") == "edge-ltx"), identity_(cfg.at("identity")), assets_(cfg.at("assets")), context_(nullptr, &ed_free_context),
        worker_([this] { ed_context_request_cancel(context_.get()); }) {
    if (!identity_.is_object()) throw std::invalid_argument("Edge-dit model identity must be an object");
    defaults_ = {{"width", ltx_ ? 768 : 512}, {"height", ltx_ ? 448 : 320}, {"num_frames", ltx_ ? 49 : 9},
                 {"fps", 24}, {"steps", ltx_ ? 20 : 6},
                 {"seed", 84037}, {"guidance_scale", ltx_ ? 3.0 : 6.0}, {"audio", ltx_}, {"negative_prompt", ""}};
    // Publisher Wan exposes the flow shift (sample_shift) and the solver (sample_solver), UniPC by default.
    if (!ltx_) defaults_.update({{"flow_shift", 3.0}, {"sampler", "unipc"}});
    else defaults_.update({{"strength", 0.75}});  // how firmly the first and last frame are held
    defaults_.update(cfg.value("defaults", json::object()));
    const auto options = video_offload(cfg.value("options", json::object()));  // offload_option.h
    distilled_ = ltx_ && options.value("distilled", false);
    two_stages_ = distilled_ && assets_.contains("latent_upscaler");
    if (distilled_) defaults_.update({{"steps", 8}, {"guidance_scale", 1.0}});
    max_pixels_ = options.value("max_output_pixels", max_video_pixels);
    if (max_pixels_ <= 0) throw std::invalid_argument("Edge-dit max_output_pixels must be positive");
    if (const auto error = check_settings(defaults_)) throw std::invalid_argument(error.message);

    // CPU LTX memory route (edge_ltx_cpu_memory.patch): weights stay in a shared read-only mapping of the GGUF
    // files and each phase releases its pages. An ED_CPU_MAPPED_WEIGHTS already in the environment wins.
    if (ltx_ && options.value("mapped_weights", false)) set_environment_default("ED_CPU_MAPPED_WEIGHTS", "1");
    ed_context_params_t params{};
    ed_context_params_init(&params);
    params.diffusion_model_path = assets_.at("diffusion").get_ref<const std::string&>().c_str();
    params.vae_path = assets_.at("vae").get_ref<const std::string&>().c_str();
    const auto* encoder = assets_.at("text_encoder").get_ref<const std::string&>().c_str();
    if (ltx_) {
      check_weights(params.diffusion_model_path);
      if (two_stages_) params.latent_upscaler_path = assets_.at("latent_upscaler").get_ref<const std::string&>().c_str();
      params.llm_path = encoder;
      params.embeddings_connectors_path = params.diffusion_model_path;
      params.audio_vae_path = assets_.at("audio_vae").get_ref<const std::string&>().c_str();
    } else {
      params.t5xxl_path = encoder;
    }
    params.n_threads = options.value("threads", 4);
    params.weight_type = ED_DTYPE_AUTO;
    params.auto_allocate = true;
    params.max_vram_gb = options.value("max_vram_gb", 21.0f);
    params.dit_offload = options.value("dit_offload", false);
    params.text_encoder_offload = options.value("text_encoder_offload", ltx_);
    params.vae_offload = options.value("vae_offload", false);
    // Wan: hold the text encoder, DiT and VAE on the device only for their phase (lowest memory, ~2 s of reloads per request).
    if (!ltx_) params.stage_weights = options.value("stage_weights", false);
    // Wan + stage_weights: use weights in place from a mapping of the GGUF files when their type needs no conversion
    // (no copy; clean file pages stay out of the process footprint, which is what phones count).
#if defined(_WIN32)
    if (!ltx_ && options.value("mmap_weights", false))
      throw std::invalid_argument("Wan mmap_weights is unavailable on Windows");
#else
    if (!ltx_) params.mmap_weights = options.value("mmap_weights", false);
#endif
    params.vae_tiling.enabled = options.value("vae_tiling", true);
    params.vae_tiling.force_disable = !params.vae_tiling.enabled;
    params.vae_tiling.rel_size_x = params.vae_tiling.rel_size_y = options.value("vae_tile_size", 2.0f);
    // Low host memory: offloaded weights stream from the model files (page cache), not pinned copies.
    if (options.value("mapped_weights", false)) set_environment_default("ED_MAPPED_WEIGHTS", "1");
    // Low GPU memory: stream the DiT in segments of this many MB through a 3-slot ring (cond + uncond per pass).
    if (const int segment_mb = options.value("dit_segment_mb", 0); segment_mb > 0) {
      set_environment_default("ED_LTX_DIT_SEGMENT_MB", std::to_string(segment_mb).c_str());
      set_environment_default("ED_ASYNC_OFFLOAD", "3");
      set_environment_default("ED_ASYNC_OFFLOAD_SLOTS", "3");
      set_environment_default("ED_LTX_CFG_PAIR", "1");
    }
    // edge-dit's budgeted placement keeps what fits resident and stages the rest per graph segment.
    if (const auto offload = parse_offload(options); offload.mode == Offload::Mode::none) {
      params.auto_allocate = false;
    } else if (offload.mode == Offload::Mode::budget) {
      // On a CPU there is no device memory to place weights in: staging keeps the peak low.
      const char* device = std::getenv("ED_BACKEND");
      params.stage_weights = params.stage_weights && device && std::string_view(device) == "cpu";
      // LTX DiT larger than the budget: keep as many blocks resident as fit, stream the rest through the async
      // prefetch ring (edge_ltx_stream_resident.patch; ignored by SDK builds without it).
      if (ltx_) {
        set_environment_default("ED_LTX_STREAM_RESIDENT", "1");
        set_environment_default("ED_ASYNC_OFFLOAD", "3");
      }
    }
    // Wan on a CPU that stages its parts and tiles as usual, with a DiT of 8 GiB or more (F16, BF16) and a 16-bit VAE: a
    // clip up to 768x448 (48x28 latents) and 25 frames decodes whole, faster than in tiles (edge_wan_cpu_whole_frames.patch;
    // other builds ignore it) at the same peak memory. A 32-bit VAE raised the peak, so it keeps tiles.
    std::error_code size_error;
    if (!ltx_ && params.stage_weights && params.vae_tiling.rel_size_x == 2.0f &&
        std::filesystem::file_size(params.diffusion_model_path, size_error) >= uint64_t{8} << 30 && !size_error &&
        std::filesystem::file_size(params.vae_path, size_error) < uint64_t{2} << 30) {
      params.vae_tiling.tile_size_x = 48;
      params.vae_tiling.tile_size_y = 28;
    }
    context_.reset(ed_create_context(&params));
    if (!context_)
      throw std::runtime_error(ltx_ ? "could not load Edge-dit LTX model components"
                                    : "could not load Edge-dit Wan model components");
    const auto* version = ed_context_version_name(context_.get());
    const std::string_view expected = ltx_ ? "ltxav" : "wan2.2-ti2v";
    if (!version || std::string_view(version) != expected || !ed_context_supports_video(context_.get()))
      throw std::invalid_argument("the Edge-dit model pack does not match the configured backend");
#ifdef ED_CANCEL_CHECK
    ed_set_cancel_check([](void* worker) { return static_cast<BufferedMediaQueue*>(worker)->cancelled(); }, &worker_);
#endif
    worker_.start(ltx_);  // a second thread decodes the next video to edit while the request before it runs
  }

  ~EdgeVideoBackend() override { shutdown(); }
  std::string kind() const override { return "video"; }
  json info() const override {
    auto properties = json{{"backend", ltx_ ? "edge-ltx" : "edge-wan"},
                           {"task", "video"}, {"reference_image", true}};
#ifdef ED_VIDEO_RETAKE
    if (ltx_) properties["video_editing"] = true;
#endif
    if (ltx_) {
      properties["generated_audio"] = true;
      properties["end_reference_image"] = true;
      properties["audio_reference"] = true;
    }
    return properties;
  }
  json stats() override { return json::object(); }

#ifdef ED_WAN_PREVIEW
  bool takes_preview() const override {
    if (!ltx_) return true;
#ifdef ED_LTX_DEV_PREVIEW
    if (!distilled_) return true;
#endif
#ifdef ED_LTX_PREVIEW
    if (distilled_) return true;
#endif
    return false;
  }
#endif

  Error start_media(MediaParams&& args, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (args.preview && (!args.reference.empty() || !args.end_reference.empty() || !args.audio_reference.empty() ||
                         !args.video_reference.empty()))
      return invalid_setting("preview", "previews require text to video without references");
    const bool editing = !args.video_reference.empty();
    if (editing) {
#ifndef ED_VIDEO_RETAKE
      return invalid_setting("video_reference", "this build of the video engine cannot edit videos: use an NVIDIA card on Linux");
#endif
      if (!ltx_) return invalid_setting("video_reference", "video editing needs an LTX-2.5 model");
    }
    auto settings = defaults_;
    for (const auto& [key, value] : args.settings.items()) {
      if (key == "model_revision" || key == "dtype" || key == "quant") {
        if (!identity_.contains(key) || identity_.at(key) != value)
          return invalid_setting(key, "requested model identity differs from the loaded pack");
      } else if (settings.contains(key) || key == "noise_seed") {
        settings[key] = value;
      } else {
        return invalid_setting(key, ltx_ ? "LTX does not accept this setting" : "Wan does not accept this setting");
      }
    }
    if (settings.contains("noise_seed")) {
      if (args.settings.contains("seed") && settings.at("seed") != settings.at("noise_seed"))
        return invalid_setting("noise_seed", "noise_seed disagrees with seed");
      settings["seed"] = settings.at("noise_seed");
    }
    const bool size_known = !editing || args.settings.contains("width");
    if (const auto error = check_settings(settings, editing, size_known)) return error;
    if (editing && args.settings.contains("strength"))
      return invalid_setting("strength", "strength holds reference images; video editing keeps everything outside its time range");
    if (editing && args.settings.contains("width") != args.settings.contains("height"))
      return invalid_setting("size", "give both width and height, or neither");
    ReferenceImage reference, end_reference;
    if (!args.reference.empty() && !decode_png(args.reference, reference))
      return invalid_setting("image", "provide a readable PNG reference image up to 4096 pixels on each side");
    if (!args.end_reference.empty()) {
      if (!ltx_) return invalid_setting("end_image", "this Wan checkpoint supports a first reference image");
      if (!args.reference.empty() && settings.at("num_frames") == 1)
        return invalid_setting("num_frames", "first and last reference images require more than one frame");
      if (!decode_png(args.end_reference, end_reference))
        return invalid_setting("end_image", "provide a readable PNG reference image up to 4096 pixels on each side");
    }
    ReferenceAudio audio;
    if (!args.audio_reference.empty()) {
      if (!ltx_) return invalid_setting("audio_reference", "this Wan checkpoint generates video only");
      std::string reason;
      if (!vc::decode_wav(args.audio_reference, &audio.pcm, &audio.rate, &reason, &audio.channels) || !reason.empty() ||
          audio.channels < 1 || audio.channels > 2 || audio.rate < 4000 || audio.rate > 192000)
        return invalid_setting("audio_reference", "provide a mono or stereo PCM or float WAV at 4 to 192 kHz");
      const auto skip = static_cast<size_t>(std::llround(args.audio_start_time * audio.rate)) * audio.channels;
      audio.pcm.erase(audio.pcm.begin(), audio.pcm.begin() + std::min(skip, audio.pcm.size()));
      const double needed = settings.at("num_frames").get<double>() / settings.at("fps").get<double>();
      if (audio.pcm.size() / audio.channels < static_cast<size_t>(std::ceil(needed * audio.rate)))
        return invalid_setting("audio_reference", "the audio after audio_start_time must cover the whole clip");
      if (!std::all_of(audio.pcm.begin(), audio.pcm.end(), [](float sample) { return std::isfinite(sample); }))
        return invalid_setting("audio_reference", "the audio has samples that are not finite numbers");
      // The engine encodes the clip's length of audio at 16 kHz and needs more than 512 samples of it.
      if (std::ceil(std::llround(needed * audio.rate) * 16000.0 / audio.rate) <= 512)
        return invalid_setting("num_frames", "audio guidance needs a clip longer than 32 ms: more frames or a lower fps");
    }
    struct Queued {
      MediaParams args;
      json settings;
      Retake retake;
      bool decoded = false;  // the video to edit, into retake and settings; failed: why that did not work
      std::exception_ptr failed;
    };
    const auto queued = std::make_shared<Queued>();
    queued->args = std::move(args);
    queued->settings = std::move(settings);
    // The video to edit is decoded after it is queued, so that a disconnect, the deadline or a shutdown can end it:
    // while the request before it runs, or else at the start of its own job.
    const auto read = [this, queued](const std::function<bool()>& cancelled) {
      try {
        if (const auto error = read_source(queued->args, queued->settings, queued->retake, cancelled))
          throw MediaRejected(error);
      } catch (...) {
        queued->failed = std::current_exception();
      }
      queued->decoded = true;
    };
    BufferedMediaQueue::Prepare ahead;
    if (editing)
      ahead = [read](const std::atomic<bool>& cancelled) {
        if (!cancelled) read([&] { return cancelled.load(); });
      };
    return worker_.submit(queued->args.deadline_ns, std::move(sink),
                          [this, queued, read, editing, reference = std::move(reference),
                           end_reference = std::move(end_reference), audio = std::move(audio)]() mutable {
                            if (editing) {
                              if (!queued->decoded) read([this] { return worker_.cancelled(); });
                              if (worker_.cancelled()) return json();  // the queue answers for a cancelled request
                              if (queued->failed) std::rethrow_exception(queued->failed);
                            }
                            return run(queued->args.prompt, queued->settings, reference, end_reference, audio, queued->retake, queued->args.preview);
                          }, handle, std::move(ahead));
  }

  void cancel(uint64_t id, int reason) override { worker_.cancel(id, reason); }
  void shutdown() override { worker_.stop(); }

 private:
  Error invalid_setting(std::string name, std::string message) const {
    return Error::make(MM_ERR_INVALID_REQUEST, 400, ltx_ ? "invalid_ltx_request" : "invalid_wan_request",
                       std::move(message), std::move(name));
  }

  // Decodes the video to edit and makes the request's size, length and frame rate its own.
  Error read_source(const MediaParams& args, json& settings, Retake& retake, const std::function<bool()>& cancelled) {
    VideoRequest request;
    if (args.settings.contains("width")) {
      request.width = settings.at("width").get<int>();
      request.height = settings.at("height").get<int>();
    }
    if (args.settings.contains("num_frames")) request.frames = settings.at("num_frames").get<int>();
    request.max_pixels = max_pixels_;
    if (args.deadline_ns > 0)
      request.max_decode_seconds = std::min(request.max_decode_seconds, static_cast<double>(args.deadline_ns - now_ns()) / 1e9);
    if (const auto why = decode_source_video_isolated(args.video_reference, request, retake.source, cancelled);
        !why.empty())
      return invalid_setting("video_reference", why);
    const auto& source = retake.source;
    if (args.settings.contains("fps") && settings.at("fps").get<double>() != source.fps)
      return invalid_setting("fps", "video editing keeps the source's frame rate, " + std::to_string(source.fps));
    settings["width"] = source.width;
    settings["height"] = source.height;
    settings["fps"] = source.fps;
    settings["num_frames"] = source.padded_frames();
    if (!args.settings.contains("audio")) settings["audio"] = !source.pcm.empty();
    if (!args.retake_video && !settings.at("audio").get<bool>())
      return invalid_setting("retake_video", "nothing to redo: the picture is kept and the output has no sound");
    if (const auto error = check_settings(settings, true)) return error;
    const double duration = static_cast<double>(source.frames) / source.fps;
    if (!retake_range(args.retake_start_time, args.retake_end_time, duration, retake.start, retake.end)) {
      if (!(retake.start < static_cast<float>(duration)))
        return invalid_setting("retake_start_time", "starts after the video ends, at " + std::to_string(duration) + " seconds");
      return invalid_setting("retake_end_time", "expected a time after retake_start_time");
    }
    retake.video = args.retake_video;
    retake.audio = args.retake_audio;
    retake.keep_source = args.retake_keep_source;
    return {};
  }

  // The dev and distilled files load the same way, and with the other one's steps they only make bad clips.
  void check_weights(const std::string& path) const {
    const auto found = identify_ltx_weights(path);
    if (found == LtxWeights::unknown) {
      log_json({{"level", "warn"}, {"event", "ltx_weights_unknown"}, {"model", name_},
                {"message", "not the published dev or distilled LTX-2.5 weights (a fine-tune?); running the model id's recipe"}});
    } else if ((found == LtxWeights::distilled) != distilled_) {
      throw std::invalid_argument(path + ": this file holds the " + (distilled_ ? "dev" : "distilled") +
                                  " LTX-2.5 model, but the model id is " + name_ + "; use " +
                                  (distilled_ ? "ltx-2.5-dev, or set options.distilled to false"
                                              : "ltx-2.5-distilled, or set options.distilled to true"));
    }
  }

  Error check_settings(const json& settings, bool editing = false, bool size_known = true) const {
    const int64_t width = settings.at("width").get<int64_t>(), height = settings.at("height").get<int64_t>();
    const int64_t frames = settings.at("num_frames").get<int64_t>();
    const auto fps = settings.at("fps").get<double>();
    if (width < 32 || height < 32 || width > 4096 || height > 4096 || width % 32 || height % 32)
      return invalid_setting("width", ltx_ ? "LTX dimensions must be multiples of 32 between 32 and 4096"
                                           : "Wan dimensions must be multiples of 32 between 32 and 4096");
    if (const auto why = vc::h264_size_error(width, height, two_stages_ && !editing ? 64 : 32); size_known && !why.empty())
      return invalid_setting("height", why);
    if (frames < 1 || frames > 625 || (frames - 1) % (ltx_ ? 8 : 4))
      return invalid_setting("num_frames", ltx_ ? "LTX takes one frame plus a multiple of eight"
                                                : "Wan takes one frame plus a multiple of four");
    if (clip_too_large(width, height, frames, max_pixels_, size_known))
      return invalid_setting("num_frames", "clip exceeds this model's pixel limit");
    if (fps < 1 || fps > 120 || fps != std::floor(fps))
      return invalid_setting("fps", ltx_ ? "LTX uses an integer frame rate from 1 to 120"
                                         : "Wan uses an integer frame rate from 1 to 120");
    if (!ltx_ && settings.at("audio").get<bool>()) return invalid_setting("audio", "this Wan checkpoint generates video only");
    if (distilled_ && (settings.at("steps") != 8 || settings.at("guidance_scale") != 1.0))
      return invalid_setting(settings.at("steps") != 8 ? "steps" : "guidance_scale",
                             "the distilled LTX model has fixed steps and no guidance: leave steps at 8 and guidance_scale at 1");
    if (two_stages_ && !editing && (width % 64 || height % 64))
      return invalid_setting("width", "the distilled LTX model starts at half size, so its dimensions must be multiples of 64");
    if (ltx_) {
      const auto strength = settings.at("strength").get<double>();
      return strength >= 0 && strength <= 1 ? Error{} : invalid_setting("strength", "expected a number from 0 to 1");
    }
    const auto shift = settings.at("flow_shift").get<double>();
    if (!(shift >= 0.01 && shift <= 20)) return invalid_setting("flow_shift", "expected a number from 0.01 to 20");
    if (settings.at("sampler") != "unipc" && settings.at("sampler") != "euler")
      return invalid_setting("sampler", "Wan samplers are unipc and euler");
    return {};
  }

  ed_status_t generate(ed_video_generation_params_t& params, ed_video_t& video, bool preview) {
    std::promise<void> finished;
    auto watch = std::async(std::launch::async, [&, done = finished.get_future()] {
      for (int last = -1; done.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;) {
        const int steps = ed_context_progress_total_steps(context_.get());
        const int step = ed_context_progress_current_step(context_.get());  // -1 until the first one starts
        if (preview && step > 0) break;  // the other steps come with their previews
        if (steps && step > last && step <= steps) worker_.progress(last = step, steps);
      }
    });
    // Ends the watch before its future is destroyed, which waits for it, also when the engine throws.
    const auto stop = std::shared_ptr<void>(nullptr, [&](void*) { finished.set_value(); });
#ifdef ED_WAN_PREVIEW
    if (preview) {
      struct Frame {
        EdgeVideoBackend& backend;
        std::exception_ptr error;
      } frame{*this, {}};
      const auto receive = [](void* opaque, int step, int steps, const float* latent, const int64_t shape[4]) noexcept {
        auto& state = *static_cast<Frame*>(opaque);
        if (state.error) return;
        try {
          // The channels span the whole clip. Take the same instant in every channel.
          const auto& factors = state.backend.ltx_ ? kLtxPreview : kWanPreview;
          if (shape[3] != factors.channels || shape[0] < 1 || shape[1] < 1 || shape[2] < 1)
            throw std::runtime_error("unexpected video preview dimensions");
          const size_t frame_size = size_t(shape[0] * shape[1]), frames = size_t(shape[2]);
          const auto* middle = latent + frames / 2 * frame_size;
          state.backend.worker_.progress(step, steps, preview_png(middle, frame_size * frames, int(shape[0]), int(shape[1]), factors));
        } catch (...) {  // Keep exceptions on this side of the C interface.
          state.error = std::current_exception();
          ed_context_request_cancel(state.backend.context_.get());
        }
      };
      const auto status = ed_generate_video_with_preview(context_.get(), &params, &video, receive, &frame);
      if (frame.error) std::rethrow_exception(frame.error);
      return status;
    }
#endif
    return ed_generate_video(context_.get(), &params, &video);
  }

  json run(const std::string& prompt, const json& settings, ReferenceImage& reference, ReferenceImage& end_reference,
           const ReferenceAudio& audio, Retake& retake, bool preview) {
    ed_video_generation_params_t params{};
    ed_video_generation_params_init(&params);
    params.prompt = prompt.c_str();
    params.negative_prompt = settings.at("negative_prompt").get_ref<const std::string&>().c_str();
    params.width = settings.at("width").get<int>();
    params.height = settings.at("height").get<int>();
    params.frames = settings.at("num_frames").get<int>();
    params.fps = settings.at("fps").get<int>();
    params.seed = settings.at("seed").get<int64_t>();
    params.sample.steps = settings.at("steps").get<int>();
    params.sample.cfg_scale = settings.at("guidance_scale").get<float>();
    // At guidance 1 the negative prompt cancels out, but Wan would still run its pass and take 1.7 times as long.
    if (params.sample.cfg_scale == 1) params.negative_prompt = "";
    // The publisher's distilled recipe: 8 fixed ancestral steps (edge_ltx_distilled.patch), at half size when the x2
    // latent upscaler is there, and then these 3 at full size.
    static constexpr std::array<float, 4> kFullSizeSigmas = {0.909375f, 0.725f, 0.421875f, 0.f};
    params.sample.sampler = distilled_                                   ? ED_SAMPLER_EULER_A
                            : !ltx_ && settings.at("sampler") == "unipc" ? ED_SAMPLER_UNIPC
                                                                         : ED_SAMPLER_EULER;
    // Video editing runs in one pass at the source's size, as the publisher's retake does.
    const bool two_stages = two_stages_ && !retake;
    if (two_stages) {
      params.width /= 2;
      params.height /= 2;
      params.hires_enabled = true;
      params.hires_sigmas = kFullSizeSigmas.data();
      params.hires_sigmas_count = kFullSizeSigmas.size();
    }
    params.sample.scheduler = ltx_ ? ED_SCHEDULER_LTX2 : ED_SCHEDULER_DISCRETE;
    params.sample.cache_mode = ED_CACHE_DISABLED;
    if (!ltx_) params.sample.flow_shift = settings.at("flow_shift").get<float>();
    else params.strength = settings.at("strength").get<float>();
    ed_image_t image{reference.width, reference.height, 3, reference.rgb.data()};
    ed_image_t end_image{end_reference.width, end_reference.height, 3, end_reference.rgb.data()};
    if (!reference.rgb.empty()) params.init_image = &image;
    if (!end_reference.rgb.empty()) params.end_image = &end_image;
    const ed_audio_t source{static_cast<uint32_t>(audio.rate), static_cast<uint32_t>(audio.channels),
                            audio.channels ? audio.pcm.size() / audio.channels : 0, audio.pcm.data()};
    if (!audio.pcm.empty()) {
      params.ref_audios = &source;
      params.ref_audio_count = 1;
    }
#ifdef ED_VIDEO_RETAKE
    std::vector<ed_image_t> source_frames;
    ed_ref_video_t source_video{};
    if (retake) {
      auto& from = retake.source;
      const size_t frame_bytes = static_cast<size_t>(from.width) * from.height * 3;
      for (int i = 0; i < from.padded_frames(); ++i)
        source_frames.push_back({static_cast<uint32_t>(from.width), static_cast<uint32_t>(from.height), 3,
                                 from.rgb.data() + i * frame_bytes});
      source_video.frames = source_frames.data();
      source_video.frame_count = static_cast<int>(source_frames.size());
      source_video.fps = from.fps;
      if (!from.pcm.empty())
        source_video.audio = {static_cast<uint32_t>(from.rate), static_cast<uint32_t>(from.channels),
                              from.pcm.size() / from.channels, from.pcm.data()};
      params.ref_videos = &source_video;
      params.ref_video_count = 1;
      params.retake_start = retake.start;
      params.retake_end = retake.end;
      params.retake_keep_video = !retake.video;
      params.retake_keep_audio = !retake.audio;
    }
#endif
    ed_video_t video{};
    const auto cleanup = std::unique_ptr<ed_video_t, decltype(&ed_free_video)>(&video, &ed_free_video);
    const bool with_audio = settings.at("audio").get<bool>();
    const int width = settings.at("width").get<int>(), height = settings.at("height").get<int>();  // params: half in two passes
    std::future<std::string> file;  // when this request fails, `complete` goes first and ends the encoder; this waits for it
    std::promise<ed_video_t> complete;
#ifdef ED_VIDEO_FRAMES_READY
    auto encode = [&](const ed_video_t& frames) {
      file = std::async(std::launch::async, encode_edge_mp4, retake ? edited_frames(frames, retake) : frames, width, height,
                        params.fps, with_audio, complete.get_future().share());
    };
    params.frames_ready = [](const ed_video_t* frames, void* start) { (*static_cast<decltype(encode)*>(start))(*frames); };
    params.frames_ready_user_data = &encode;
#endif
    const auto status = generate(params, video, preview);
    if (status != ED_STATUS_OK) {
      const auto* message = ed_get_last_error(context_.get());
      throw std::runtime_error(message ? message : "Edge-dit video generation failed");
    }
    if (worker_.cancelled()) return json();
    if (!video.frames || video.frame_count != params.frames || (!ltx_ && video.audio_sample_count))
      throw std::runtime_error("Edge-dit returned unexpected video length or audio");
    if (!audio.pcm.empty()) attach_source_audio(video, audio.pcm, audio.rate, audio.channels, double(params.frames) / params.fps);
    ed_video_t output = video;  // shares the engine's buffers, which `cleanup` frees
    if (retake) {
      const auto& from = retake.source;
      const double seconds = static_cast<double>(from.frames) / from.fps;
      if (with_audio && !retake.audio && !from.pcm.empty()) attach_source_audio(video, from.pcm, from.rate, from.channels, seconds);
      else if (with_audio && retake.keep_source && !from.pcm.empty()) keep_source_sound(video, retake);
      if (!file.valid()) edited_frames(video, retake);  // else the encoder already has them
      output = video;
      output.frame_count = std::min(video.frame_count, from.frames);
      output.audio_sample_count = std::min(video.audio_sample_count, static_cast<int>(std::llround(seconds * 48000)));
    }
    auto effective = identity_;
    effective.update(settings);
    effective["model"] = name_;
    effective["frames"] = output.frame_count;
    effective["steps_run"] = params.sample.steps + (two_stages ? params.hires_sigmas_count - 1 : 0);
    if (retake) {
      const auto [first, past] = redone_frames(retake);
      effective["retake"] = {{"start_time", retake.start}, {"end_time", retake.end}, {"video", retake.video},
                             {"audio", retake.audio}, {"keep_source", retake.keep_source}, {"frames", {first, past}}};
      effective.erase("strength");
    }
    complete.set_value(output);
    return {{"video_b64", file.valid() ? file.get() : encode_edge_mp4(output, width, height, params.fps, with_audio)},
            {"format", "mp4"},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  // The frames of an edited video: the source's own outside the redone latents (all of them when the picture is kept),
  // and no more than the source had. Writes into the engine's frames.
  static ed_video_t edited_frames(const ed_video_t& video, const Retake& retake) {
    const auto& source = retake.source;
    const size_t frame_bytes = static_cast<size_t>(source.width) * source.height * 3;
    const auto [first, past] = redone_frames(retake);
    for (int i = 0; i < std::min(video.frame_count, source.frames); ++i)
      if (!retake.video || (retake.keep_source && (i < first || i >= past)))
        std::memcpy(video.frames[i].data, source.rgb.data() + i * frame_bytes, frame_bytes);
    auto out = video;
    out.frame_count = std::min(video.frame_count, source.frames);
    return out;
  }

  // The source's sound outside the redone latents, with 10 ms from one to the other inside them.
  static void keep_source_sound(ed_video_t& video, const Retake& retake) {
    const auto source = stereo_48k(retake.source.pcm, retake.source.rate, retake.source.channels);
    const auto [from, to] = redone_sound(retake);
    const int64_t first = std::llround(from * 48000), past = std::llround(to * 48000);
    const int64_t total = std::llround(static_cast<double>(retake.source.frames) / retake.source.fps * 48000);
    constexpr int64_t fade = 480;
    const int64_t samples = std::min<int64_t>(video.audio_sample_count, static_cast<int64_t>(source.size() / 2));
    for (int64_t s = 0; s < samples; ++s) {
      float kept = 1;  // the source's share
      if (s >= first && s < past) {
        kept = 0;
        if (first > 0 && s - first < fade) kept = 1.f - static_cast<float>(s - first + 1) / (fade + 1);
        if (past < total && past - s <= fade) kept = std::max(kept, 1.f - static_cast<float>(past - s) / (fade + 1));
      }
      for (int c = 0; c < 2; ++c)
        video.audio[s * 2 + c] = kept * source[s * 2 + c] + (1 - kept) * video.audio[s * 2 + c];
    }
  }

  // The publisher's A2Vid and retake pipelines return the caller's waveform when the sound is kept, not a vocoded one.
  // The MP4 track is 48 kHz stereo, so other rates are resampled and mono is duplicated.
  static void attach_source_audio(ed_video_t& video, const std::vector<float>& source, int rate, int channels, double seconds) {
    std::free(video.audio);
    video.audio = nullptr;
    const auto stereo = stereo_48k(source, rate, channels);
    const auto samples = std::min(stereo.size() / 2, static_cast<size_t>(std::llround(seconds * 48000)));
    auto* pcm = static_cast<float*>(std::malloc(samples * 2 * sizeof(float)));
    if (!pcm) throw std::bad_alloc();
    std::copy_n(stereo.data(), samples * 2, pcm);
    video.audio = pcm;
    video.audio_sample_count = static_cast<int>(samples);
    video.audio_channels = 2;
    video.audio_sample_rate = 48000;
  }

  std::string name_;
  bool ltx_, distilled_ = false, two_stages_ = false;
  json identity_, assets_, defaults_;
  int64_t max_pixels_ = 0;
  std::unique_ptr<ed_context_t, decltype(&ed_free_context)> context_;
  BufferedMediaQueue worker_;
};

}  // namespace

bool edge_ltx_retake_compiled() {
#ifdef ED_VIDEO_RETAKE
  return true;
#else
  return false;
#endif
}

std::unique_ptr<Backend> make_edge_wan_backend(const std::string& name, const json& cfg, std::string* error) {
  try {
    return std::make_unique<EdgeVideoBackend>(name, cfg);
  } catch (const std::exception& problem) {
    *error = problem.what();
    return nullptr;
  }
}

}  // namespace vc
