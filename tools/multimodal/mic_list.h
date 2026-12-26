// The microphones in what FFmpeg prints when it is asked for them. Apart from listen.cc, so that a test can read
// what FFmpeg prints on a computer that it does not have.
#pragma once

#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mm {

struct Microphone {
  std::string mic;   // what --mic takes: a number or a name
  std::string name;  // what people call it, when that is not `mic`
  bool standard = false;  // the one that is used without --mic
};

// The lines of `said`, without their ends.
inline std::vector<std::string> said_lines(std::string_view said) {
  std::vector<std::string> lines;
  std::istringstream in{std::string(said)};
  for (std::string line; std::getline(in, line);) {
    if (line.ends_with('\r')) line.pop_back();
    lines.push_back(std::move(line));
  }
  return lines;
}

// From `ffmpeg -f avfoundation -list_devices true -i ""`, which ends with an error even when all is well: it has
// nothing to open. Nothing when FFmpeg did not get as far as the microphones.
inline std::optional<std::vector<Microphone>> avfoundation_microphones(std::string_view said) {
  std::optional<std::vector<Microphone>> found;
  for (const auto& line : said_lines(said)) {
    if (line.ends_with("AVFoundation audio devices:")) {
      found.emplace();
      continue;
    }
    if (!found) continue;  // the cameras and screens come first
    // "[AVFoundation indev @ 0x...] [0] MacBook Pro Microphone", and after the last of these, the error.
    const auto number = line.find("] [");
    const auto end = number == std::string::npos ? number : line.find("] ", number + 3);
    if (!line.starts_with("[AVFoundation") || end == std::string::npos) break;
    found->push_back({line.substr(number + 3, end - number - 3), line.substr(end + 2)});
  }
  return found;
}

// The lines of `ffmpeg -sources`: "* name [what people call it]", the default marked with the star, with " (none)" at the
// end from FFmpeg 5 on. Nothing when FFmpeg could not list them, as when no sound server runs.
inline std::optional<std::vector<Microphone>> ffmpeg_sources(std::string_view said) {
  std::optional<std::vector<Microphone>> found;
  for (const auto& line : said_lines(said)) {
    if (line.starts_with("Auto-detected sources for ")) found.emplace();
    else if (line.starts_with("Cannot list sources")) return std::nullopt;
    else if (found && (line.starts_with("* ") || line.starts_with("  "))) {
      const auto open = line.find(" [", 2), close = line.rfind(']');
      if (open == std::string::npos || close == std::string::npos || close < open) continue;
      found->push_back({line.substr(2, open - 2), line.substr(open + 2, close - open - 2), line.front() == '*'});
    }
  }
  return found;
}

// `ffmpeg -sources pulse` without the monitors, which record what the speakers play.
inline std::optional<std::vector<Microphone>> pulse_microphones(std::string_view said) {
  auto found = ffmpeg_sources(said);
  if (found) std::erase_if(*found, [](const Microphone& source) { return source.mic.ends_with(".monitor"); });
  return found;
}

// `ffmpeg -sources alsa`: the default device of each sound card, and not the card's other names or ALSA's plugins.
// FFmpeg keeps only the last line of what ALSA says of a device, which does not name the card, so none is given.
inline std::optional<std::vector<Microphone>> alsa_microphones(std::string_view said) {
  const auto sources = ffmpeg_sources(said);
  if (!sources) return std::nullopt;
  std::vector<Microphone> found;
  for (const auto& source : *sources)
    if (source.mic.starts_with("sysdefault:")) found.push_back({"alsa:" + source.mic, ""});
  return found;
}

// A microphone's name as Windows gives it: it keeps only the first 31 characters, and `cut` says that it may have.
struct WaveName {
  std::string name;
  bool cut = false;
};

// Which of `names` --mic means on Windows: a name, its number in the list, the start of a name, or, for a name that
// Windows cut, the whole name as Windows settings shows it.
inline std::optional<std::size_t> named_microphone(const std::vector<WaveName>& names, std::string_view mic) {
  for (std::size_t i = 0; i < names.size(); ++i)
    if (names[i].name == mic) return i;
  if (!mic.empty() && mic.size() <= 3 && mic.find_first_not_of("0123456789") == std::string_view::npos)
    if (const std::size_t number = std::stoul(std::string(mic)); number < names.size()) return number;
  for (std::size_t i = 0; i < names.size(); ++i)
    if (names[i].name.starts_with(mic)) return i;
  for (std::size_t i = 0; i < names.size(); ++i)
    if (names[i].cut && mic.starts_with(names[i].name)) return i;
  return std::nullopt;
}

// The list as --list-mics prints it. `numbers`: --mic takes the number in front of a name as well as the name.
inline std::string microphone_list(const std::vector<Microphone>& microphones, bool numbers) {
  std::string text = numbers ? "Microphones, for --mic NUMBER or NAME:\n" : "Microphones, for --mic NAME:\n";
  for (const auto& microphone : microphones) {
    text += "  " + microphone.mic;
    if (!microphone.name.empty()) text += "  " + microphone.name;
    if (microphone.standard) text += "  (default)";
    text += '\n';
  }
  return text;
}

}  // namespace mm
