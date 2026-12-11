#pragma once
// Multimodal.cpp shim: the pinned audio.cpp file packs eSpeak data into GGUF/.bin
// archives. The Sano lane always passes a plain espeak-ng-data directory, so
// the archive path is unsupported here and fails loudly instead of silently.
#include <filesystem>
#include <stdexcept>
namespace engine::audio {
inline std::filesystem::path materialize_espeak_data(const std::filesystem::path & package) {
    throw std::runtime_error("multimodal sano: packed eSpeak data is unsupported: " + package.string());
}
}
