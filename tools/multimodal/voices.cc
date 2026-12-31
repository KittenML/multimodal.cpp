#include "voices.h"

#include "cli_options.h"
#include "download.h"
#include "vc/wav_scan.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <system_error>

namespace mm {
namespace fs = std::filesystem;
namespace {

fs::path voice_file(const std::string& name, const char* extension) {
  return voices_dir() / utf8_path(name + extension);
}

// Complete or absent, never half written.
void write_whole(const fs::path& path, std::string_view data) {
  auto part = path;
  part += ".part";
  std::ofstream file(part, std::ios::binary | std::ios::trunc);
  file.write(data.data(), static_cast<std::streamsize>(data.size()));
  file.close();
  if (!file) throw fs::filesystem_error("could not write", part, std::make_error_code(std::errc::io_error));
  fs::rename(part, path);
}

}  // namespace

// Outside the model cache on Linux and macOS: people and cleaning tools empty ~/.cache.
fs::path user_data_dir() {
#ifndef _WIN32
  const char* custom = std::getenv("MULTIMODAL_HOME");
  const char* home = std::getenv("HOME");
  if (!(custom && *custom) && home && *home) return fs::path(home) / ".multimodal";
#endif
  return multimodal_home();
}

fs::path voices_dir() {
  return user_data_dir() / "voices";
}

// A name is a file name on every system, and UTF-8.
bool valid_voice_name(std::string_view name) {
  try {
    (void)json(name).dump();
  } catch (const json::type_error&) {
    return false;
  }
  // Windows keeps these names for devices, also with an extension.
  auto device = std::string(name.substr(0, name.find('.')));
  std::transform(device.begin(), device.end(), device.begin(), [](unsigned char c) { return std::toupper(c); });
  if (device == "CON" || device == "PRN" || device == "AUX" || device == "NUL" ||
      (device.size() == 4 && (device.starts_with("COM") || device.starts_with("LPT")) && device[3] >= '0' && device[3] <= '9'))
    return false;
  return !name.empty() && name.size() <= 100 && name.front() != '.' && name.front() != ' ' && name.back() != '.' &&
         name.back() != ' ' && std::all_of(name.begin(), name.end(), [](unsigned char c) {
           return c >= 32 && c != 127 && std::string_view("/\\:*?\"<>|").find(static_cast<char>(c)) == std::string_view::npos;
         });
}

std::vector<std::string> saved_voices() {
  std::vector<std::string> names;
  std::error_code error;
  for (fs::directory_iterator file(voices_dir(), error), end; !error && file != end; file.increment(error)) {
    if (file->path().extension() != ".wav") continue;
    const auto stem = file->path().stem().u8string();
    std::string name(stem.begin(), stem.end());
    if (valid_voice_name(name)) names.push_back(std::move(name));
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::optional<SavedVoice> saved_voice(const std::string& name) {
  std::error_code error;
  if (!valid_voice_name(name) || !fs::is_regular_file(voice_file(name, ".wav"), error)) return std::nullopt;
  std::ifstream file(voice_file(name, ".txt"), std::ios::binary);
  std::string words(std::istreambuf_iterator<char>(file), {});
  words.erase(words.find_last_not_of(" \t\r\n") + 1);
  return SavedVoice{voice_file(name, ".wav"), std::move(words)};
}

void save_voice(const std::string& name, std::string_view wav, std::string_view words) {
  fs::create_directories(voices_dir());
  if (words.empty()) fs::remove(voice_file(name, ".txt"));
  else write_whole(voice_file(name, ".txt"), words);
  write_whole(voice_file(name, ".wav"), wav);
}

bool remove_voice(const std::string& name) {
  if (!valid_voice_name(name) || !fs::remove(voice_file(name, ".wav"))) return false;
  fs::remove(voice_file(name, ".txt"));
  return true;
}

VoiceFields voice_fields(const Model& model) {
  VoiceFields fields;
  if (model.kind != "speech") return fields;
  for (const auto& [role, input] : model.inputs.items()) {
    if (role == "ref_audio" || role == "reference_audio" || input.value("server", "") == "reference_audio_b64")
      fields.audio = role;
    if (role == "ref_text" || input.value("server", "") == "reference_text") fields.words_input = role;
  }
  for (const auto& [name, param] : model.params) {
    if (param.server == "reference_text") fields.words = name;
    if (param.server == "control.x_vector_only_mode") fields.sound_only = name;
  }
  return fields;
}

bool built_in_voice(const Model& model, const std::string& name) {
  const auto voice = model.params.find("voice");
  if (voice == model.params.end()) return false;
  if (std::ranges::find(voice->second.values, name) != voice->second.values.end()) return true;
  for (const auto& [tag, precision] : model.precisions)
    if (std::ranges::find(precision.voices, name) != precision.voices.end()) return true;
  return false;
}

std::string_view copying_precision(const Model& model) {
  const auto role = voice_fields(model).audio;
  if (role.empty() || !model.inputs.at(role).contains("precisions")) return {};
  return model.inputs.at(role).at("precisions").at(0).get_ref<const std::string&>();
}

std::optional<RecordingProblem> recording_problem(const Model& model, const Precision& precision, std::string_view wav,
                                                  bool has_words) {
  const auto role = voice_fields(model).audio;
  if (role.empty()) return std::nullopt;
  const auto& input = model.inputs.at(role);
  if (const auto only = input.value("precisions", std::vector<std::string>{});
      !only.empty() && std::ranges::find(only, precision.tag) == only.end())
    return RecordingProblem{model.id + ":" + precision.tag + " does not copy a voice", "use " + model.id + ":" + only.front()};
  if (const auto most = input.value("max_seconds", 0); most > 0) {
    vc_wav sound;
    if (wav.size() > (6u << 20) || vc_wav_scan(reinterpret_cast<const unsigned char*>(wav.data()), wav.size(), &sound) != VC_WAV_OK ||
        sound.data_truncated || sound.rate < 8000 || sound.rate > 48000)
      return RecordingProblem{"the recording to copy is not a WAV file that " + model.name + " can read", "save it as 16-bit PCM WAV at 8 to 48 kHz"};
    const auto seconds = static_cast<double>(vc_wav_frames(&sound)) / sound.rate;
    if (const auto least = input.value("min_seconds", 0); seconds < least || seconds > most) {
      std::ostringstream length;
      length << std::fixed << std::setprecision(1) << seconds;
      return RecordingProblem{"the recording is " + length.str() + " seconds long, and " + model.name + " copies " +
                                  std::to_string(least) + " to " + std::to_string(most) + " seconds",
                              "5 to " + std::to_string(most) + " seconds of one person works best"};
    }
  }
  if (input.value("needs_words", false) && !has_words)
    return RecordingProblem{model.name + " needs the words spoken in the recording",
                            "add them as reference_text, or with --in ref_text=FILE"};
  return std::nullopt;
}

}  // namespace mm
