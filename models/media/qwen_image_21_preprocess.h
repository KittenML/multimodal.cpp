#pragma once

#include "qwen_image_21_pipeline.h"

namespace vc::media {

// Pillow-exact 8-bit resize: Lanczos by default, bicubic when requested.
std::vector<uint8_t> qwen_image_21_resize_rgba(const QwenImage21Reference& reference, QwenImage21Extent target,
                                               bool bicubic = false);

}  // namespace vc::media
