// Multimodal.cpp shim for audio.cpp's espeak_data.h: packed eSpeak data archives are not supported; pass an
// espeak-ng-data directory (AUDIOCPP_ESPEAK_DATA or the system install) instead.
#pragma once
#include <filesystem>
#include <stdexcept>

namespace engine::audio {
inline std::filesystem::path materialize_espeak_data(const std::filesystem::path& package) {
  throw std::runtime_error("packed eSpeak data is not supported; use an espeak-ng-data directory: " + package.string());
}
}  // namespace engine::audio
