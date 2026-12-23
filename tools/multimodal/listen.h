#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <string>

namespace mm {

// Prints the microphones that FFmpeg finds, as --mic takes them.
void list_microphones();
// Sends the microphone to the live transcription of the runner on `port` and prints what it hears, until `interrupted`
// says so or the input ends. `log` takes FFmpeg's complaints. `status` says when to speak, `preview` shows the words
// that are still being heard, and `json_events` prints every event of the server instead of the text.
void listen_to_microphone(int port, const nlohmann::json& session, const std::string& mic,
                          const std::filesystem::path& log, bool json_events, bool status, bool preview,
                          const std::function<bool()>& interrupted);

}  // namespace mm
