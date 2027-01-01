// The JSON fields of an image or video request. A field that the task does not use is refused, so a misspelled or
// unsupported setting never passes without effect.
#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace vc {

// The first field that cannot be used, with the reason; nothing when all of them can.
inline std::optional<std::pair<std::string, std::string>> refused_media_field(const nlohmann::json& body,
                                                                              std::string_view task) {
  using Names = std::vector<std::string_view>;
  static const Names image{
      "model", "prompt", "image", "size", "width", "height", "steps", "seed", "guidance_scale", "negative_prompt",
      "mask", "strength", "output_resolution", "min_generation_area", "boxes", "prompt_upsampling", "flow_shift", "sigmas", "task",
      "cfg_normalization", "cfg_truncation", "max_sequence_length", "publisher_precision", "pack_weights",
      "mu", "std", "alpha", "snapback", "mask_only", "n", "response_format", "model_revision", "dtype", "quant", "embed_settings",
      "uncond_skip_layers", "slg_layers", "slg_scale", "slg_start", "slg_stop"};
  static const Names video{
      "model", "prompt", "task", "image", "end_image", "audio_reference", "audio_start_time", "video_reference",
      "retake_start_time", "retake_end_time", "retake_video", "retake_audio", "retake_keep_source", "size", "width", "height",
      "num_frames", "fps", "steps", "seed", "noise_seed", "guidance_scale", "guidance_scale_2", "boundary_ratio", "flow_shift", "sampler", "strength", "negative_prompt",
      "audio",
      "n", "response_format", "model_revision", "dtype", "quant"};
  // OpenAI image fields without a counterpart in these models: accepted, without effect.
  static const Names openai{"quality", "style", "background", "moderation", "input_fidelity"};
  const auto among = [](const Names& names, std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  const bool video_task = task == "video";
  const auto& accepted = video_task ? video : image;
  for (const auto& [key, value] : body.items()) {
    if (value.is_null() || key == "user" || among(accepted, key) || (!video_task && among(openai, key))) continue;
    if (key == "stream") {
      if (value.is_boolean()) continue;
      return {{key, "expected true or false"}};
    }
    if (key == "preview") {
      if (value.is_boolean()) continue;
      return {{key, "expected true or false"}};
    }
    if (key == "output_format" && !video_task) {
      if (value == "png") continue;
      return {{key, "images are returned as png"}};
    }
    if (key == "output_compression" && !video_task) {
      if (value == 100) continue;
      return {{key, "png output is lossless; send 100 or leave output_compression out"}};
    }
    std::string reason = "'" + key + "' is not a field of " + (video_task ? "a video" : "an image") +
                         " request. Accepted fields: ";
    for (const auto name : accepted) (reason += name) += ", ";
    reason.resize(reason.size() - 2);
    return {{key, std::move(reason)}};
  }
  return {};
}

}  // namespace vc
