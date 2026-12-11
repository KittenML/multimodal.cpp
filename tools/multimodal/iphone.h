#pragma once

#include "runner.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace mm::iphone {

// Request-body limit of the runner on the phone. Uploads decoded on the computer (16 kHz mono WAV for speech
// recognition: about 34 minutes) must fit it.
constexpr std::size_t max_body_mb = 64;

// The phone's CPU platform for catalog cpu_platforms and $cpu_platform patches, and the cores $cpu_limit counts.
constexpr const char* cpu_platform = "ios-arm64";
constexpr unsigned cpu_cores = 6;

// --device iphone or --device iphone:UDID
bool requested(std::string_view device);

// Starts `runner` inside the Multimodal runner app on the iPhone: installs and signs the app when needed, copies the
// config's weights to the app once, launches the app and forwards a local port to its server.
RunnerHandle start_runner(const std::string& runner, const std::filesystem::path& config, const RunOptions& options);

// Weights already copied to the phone's runner app (names relative to the release files directory).
std::vector<std::string> phone_files(const std::string& device, const std::filesystem::path& home);
// Copies weights to the phone's runner app (installing the app first when needed). Returns the bytes copied.
std::uintmax_t push_files(const std::string& device, const std::filesystem::path& home,
                          const std::filesystem::path& files_dir, const std::vector<std::string>& files);
// Deletes weights from the phone's runner app. Returns the number of files removed.
std::size_t remove_files(const std::string& device, const std::filesystem::path& home,
                         const std::vector<std::string>& files);

}  // namespace mm::iphone
