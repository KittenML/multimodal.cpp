// What the image backends share: opening the device, the offload default and reading a PNG.
#pragma once

#include "ggml_cpu_backend.h"
#include "offload_option.h"
#include "qwen_image_21_pipeline.h"

#include <ggml-backend.h>
#include <png.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vc {

using Device = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

inline Device open_device(const std::string& name, int threads, const std::string& model) {
  if (threads < 1 || threads > 128) throw std::invalid_argument("invalid " + model + " thread count");
  media::load_backends();
  Device result(ggml_backend_init_by_name(name.c_str(), nullptr), &ggml_backend_free);
  if (!result) throw std::runtime_error(model + " device is unavailable " + name);
  if (media::is_cpu_backend(result.get())) media::set_cpu_threads(result.get(), threads);
  return result;
}

// Without the "offload" option, Metal streams what does not fit in its working set (a 16 GB Mac cannot hold the text
// encoder beside the transformer), and other devices keep every weight on the device.
inline int64_t offload_budget(const nlohmann::json& options, ggml_backend* device) {
  const auto offload = parse_offload(options);
  auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
  if (offload.mode == Offload::Mode::unset && registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL") return 0;
  return offload.runtime_budget_mib();
}

inline media::QwenImage21Reference decode_picture(const std::string& bytes) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size())) throw std::invalid_argument(image.message);
  const std::unique_ptr<png_image, decltype(&png_image_free)> release(&image, &png_image_free);
  if (image.width == 0 || image.height == 0 || uint64_t(image.width) * image.height > 64'000'000)
    throw std::invalid_argument("expected a picture of at most 64 megapixels");
  // A 16-bit PNG that names no gamma holds sRGB values. libpng alone takes them for linear light and brightens them.
  image.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;
  image.format = PNG_FORMAT_RGBA;
  media::QwenImage21Reference picture{{int(image.width), int(image.height)}, std::vector<uint8_t>(PNG_IMAGE_SIZE(image))};
  if (!png_image_finish_read(&image, nullptr, picture.rgba.data(), 0, nullptr)) throw std::invalid_argument(image.message);
  return picture;
}

}  // namespace vc
