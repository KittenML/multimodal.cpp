#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace mm {

// Prints the microphones of this computer, as --mic takes them.
void list_microphones();
// A runner's port, and the settings of a live session with its model.
struct LiveModel {
  int port;
  nlohmann::json session;
};
// Sends the microphone to the live transcription of `speech` and prints what it hears, until `interrupted` says so or
// the input ends. With `diarizer`, which hears the same, it prints who says it. `log` takes FFmpeg's complaints.
// `status` says when to speak, `preview` shows the words that are still being heard, and `json_events` prints every
// event of the server instead of the text.
void listen_to_microphone(const LiveModel& speech, const std::optional<LiveModel>& diarizer, const std::string& mic,
                          const std::filesystem::path& log, bool json_events, bool word_times, bool status, bool preview,
                          const std::function<bool()>& interrupted);

}  // namespace mm
