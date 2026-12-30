// Which JSON fields an image or video request accepts (server/src/media_fields.h).
#include "media_fields.h"
#include "video_input.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using nlohmann::json;

static void accepted(const char* task, const json& body) {
  if (const auto refused = vc::refused_media_field(body, task))
    throw std::runtime_error(std::string(task) + " refused " + refused->first + ": " + refused->second);
}

static void refused(const char* task, const char* field, const json& value, std::string_view reason) {
  const auto result = vc::refused_media_field({{"model", "m"}, {"prompt", "a kite"}, {field, value}}, task);
  if (!result || result->first != field || result->second.find(reason) == std::string::npos)
    throw std::runtime_error(std::string(task) + " should refuse " + field + " and say: " + std::string(reason));
}

static void expect(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

// The limits of a video to edit (server/src/video_input.h).
static void video_edit_limits() {
  constexpr auto most = vc::max_video_pixels;
  // Without a size in the request the pixel limit waits for the video's own: 473 frames fit at 256x256.
  expect(!vc::clip_too_large(768, 448, 473, most, false), "an edit without a size is judged before it is decoded");
  expect(!vc::clip_too_large(256, 256, 473, most), "473 frames at 256x256");
  // The longest clips docs/models/ltx.md names.
  expect(!vc::clip_too_large(768, 448, 465, most) && vc::clip_too_large(768, 448, 473, most), "465 frames at 768x448");
  expect(!vc::clip_too_large(1920, 1056, 73, most) && vc::clip_too_large(1920, 1056, 81, most), "73 frames at 1080p");
  // The range as the engine gets it: two times that floats cannot tell apart leave nothing to redo.
  float from = 0, to = 0;
  expect(vc::retake_range(1.0, 2.0, 1.96, from, to) && from == 1.f && to == 1.96f, "a range past the end");
  expect(!vc::retake_range(1.0, 1.00000001, 1.96, from, to), "an end a hair after the start");
  expect(!vc::retake_range(1.9599999999, 5.0, 1.96, from, to), "a start just before the video's end");
  expect(!vc::retake_range(1.96, 5.0, 1.96, from, to), "a start at the video's end");
}

// Every setting a catalog entry lets `multimodal run` send must be a field the server takes, or each run is refused.
static void catalog_settings_are_fields() {
  for (const auto& file : std::filesystem::directory_iterator(MM_CATALOG_DIR)) {
    if (file.path().extension() != ".json") continue;
    const auto model = json::parse(std::ifstream(file.path()));
    const auto kind = model.value("kind", "");
    if (kind != "image" && kind != "video") continue;
    const auto params = model.value("params", json::object());  // items() refers to it: not a temporary
    for (const auto& [name, param] : params.items())
      if (const auto field = param.value("server", ""); !field.empty())
        accepted(kind.c_str(), {{field, param.value("default", json(true))}});
  }
}

int main() {
  try {
    video_edit_limits();
    catalog_settings_are_fields();
    accepted("image", {{"model", "m"}, {"prompt", "a kite"}, {"image", {"AA==", "AA=="}}, {"size", "auto"}, {"steps", 4},
                       {"seed", -1}, {"guidance_scale", 2}, {"negative_prompt", "blur"}, {"output_resolution", 512},
                        {"boxes", json::array()}, {"flow_shift", 8}, {"sigmas", {1, 0.5}}, {"publisher_precision", true}, {"pack_weights", "on"}, {"n", 1},
                        {"mask", "AA=="}, {"strength", 0.6}, {"response_format", "b64_json"}});  // models that take neither refuse them
    accepted("video", {{"model", "m"}, {"prompt", "a kite"}, {"task", "flf2v"}, {"image", "AA=="}, {"end_image", "AA=="},
                       {"num_frames", 9}, {"fps", 24}, {"noise_seed", 7}, {"flow_shift", 3}, {"strength", 0.5}, {"audio", true}});
    // What OpenAI image clients send for the only output this server has, and fields that change nothing here.
    accepted("image", {{"user", "u"}, {"quality", "high"}, {"style", "vivid"}, {"background", "auto"}, {"moderation", "low"},
                       {"input_fidelity", "high"}, {"output_format", "png"}, {"output_compression", 100}, {"stream", false},
                       {"mask", nullptr}, {"task", "t2i"}});
    accepted("image", {{"stream", true}});
    accepted("video", {{"stream", true}, {"preview", true}});
    refused("video", "preview", "yes", "expected true or false");

    refused("image", "num_inference_steps", 50, "Accepted fields: model, prompt, image, size,");
    refused("image", "true_cfg_scale", 4, "'true_cfg_scale' is not a field of an image request");
    refused("video", "mask", "AA==", "is not a field of a video request");
    refused("image", "end_image", "AA==", "is not a field of an image request");
    refused("image", "output_format", "webp", "returned as png");
    refused("image", "output_compression", 50, "send 100");
    refused("image", "stream", "yes", "expected true or false");
    refused("video", "sample_solver", "unipc", "Accepted fields: model, prompt, task, image, end_image,");
    refused("video", "seconds", "4", "is not a field of a video request");
    refused("video", "boxes", json::array(), "is not a field of a video request");
    refused("video", "output_resolution", 512, "is not a field of a video request");
    refused("video", "quality", "high", "is not a field of a video request");
    refused("video", "stream", "yes", "expected true or false");
    refused("video", "pack_weights", "on", "is not a field of a video request");
    refused("video", "publisher_precision", true, "is not a field of a video request");
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  std::cout << "Media request fields passed\n";
}
