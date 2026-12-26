// Which JSON fields an image or video request accepts (server/src/media_fields.h).
#include "media_fields.h"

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

int main() {
  try {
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
    accepted("video", {{"stream", true}});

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
