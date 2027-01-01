// BiRefNet Lite behind the images route: one picture in, the picture with its background transparent out.
#include "birefnet.h"
#include "buffered_media_queue.h"
#include "image_backend.h"
#include "png_encode.h"
#include "util.h"

#include <algorithm>
#include <stdexcept>

namespace vc {
namespace {

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_birefnet_request", std::move(detail), std::move(field));
}

media::BirefnetOptions engine_options(const json& options, ggml_backend* device) {
  media::BirefnetOptions result;
  result.gpu = ggml_backend_dev_type(ggml_backend_get_device(device)) != GGML_BACKEND_DEVICE_TYPE_CPU;
  result.threads = options.value("threads", 6);
  result.f32_math = options.value("f32_math", false);
  // As in the command line tool: larger tiles save copies on a GPU, whose kernel takes at most 65535 pixels a step.
  result.tile = options.value("tile", result.gpu ? 32768 : 4096);
  if (result.tile < 1 || (result.gpu && result.tile > 65535)) throw std::invalid_argument("invalid BiRefNet tile size");
  return result;
}

class BirefnetBackend final : public Backend {
 public:
  BirefnetBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")), backend_(open_device(device_, options_.value("threads", 6), "BiRefNet")),
        model_(config.at("assets").at("model").get<std::string>(), backend_.get(), engine_options(options_, backend_.get())),
        session_(model_, backend_.get()), queue_([] {}) {  // one graph: nothing to interrupt within a picture
    queue_.start();
  }
  ~BirefnetBackend() override { shutdown(); }

  std::string kind() const override { return "image"; }
  json info() const override {
    return {{"backend", "birefnet"}, {"task", "image"}, {"device", device_}, {"reference_image", true}};
  }
  json stats() override { return json::object(); }
  bool takes_prompt() const override { return false; }
  bool keeps_picture() const override { return true; }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    bool mask_only = false;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (key == "mask_only") {
        if (!value.is_boolean()) return invalid(key, "expected true or false");
        mask_only = value.get<bool>();
      } else {
        return invalid(key, "BiRefNet does not accept this setting");
      }
    }
    if (!request.prompt.empty()) return invalid("prompt", "BiRefNet takes no prompt");
    if (request.count != 1) return invalid("n", "one picture per request");
    if (request.image_references.size() + !request.reference.empty() != 1)
      return invalid("image", "send one picture");
    if (request.reference.empty()) request.reference = std::move(request.image_references.front());
    media::QwenImage21Reference picture;
    try {
      picture = decode_picture(request.reference);
    } catch (const std::invalid_argument& error) {
      return invalid("image", error.what());
    }
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, mask_only, picture = std::move(picture), profile = png_profile(request.reference)] {
                           return cut_out(picture, mask_only, profile);
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  json cut_out(const media::QwenImage21Reference& picture, bool mask_only, const std::string& profile) {
    const int width = picture.extent.width, height = picture.extent.height;
    const size_t pixels = size_t(width) * height;
    // As the publisher: the network sees the RGB values, and its mask replaces any transparency the picture had.
    std::vector<uint8_t> rgb(3 * pixels);
    for (size_t i = 0; i < pixels; ++i) std::copy_n(&picture.rgba[4 * i], 3, &rgb[3 * i]);
    const auto mask = session_.mask(rgb.data(), width, height);
    std::string png;
    if (mask_only) {
      png = encode_png(mask.data(), width, height, 1);
    } else {
      std::vector<uint8_t> cutout = picture.rgba;
      for (size_t i = 0; i < pixels; ++i) cutout[4 * i + 3] = mask[i];
      png = encode_png(cutout.data(), width, height, 4, 8, profile);
    }
    auto effective = identity_;
    effective.update({{"mask_only", mask_only}, {"width", width}, {"height", height}, {"model", name_}});
    return {{"image_b64", base64(png)}, {"format", "png"}, {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  Device backend_;
  media::BirefnetModel model_;
  media::BirefnetSession session_;
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_birefnet_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<BirefnetBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc
