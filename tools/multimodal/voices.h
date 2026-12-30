#pragma once

#include "catalog.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mm {

// A saved voice is two files in voices_dir(): NAME.wav with the recording and, if they are known, NAME.txt with its words.
struct SavedVoice {
  std::filesystem::path audio;
  std::string words;
};

// The names a model's catalog entry gives to the recording it copies, the recording's words (as a parameter and as an
// input), and copying without words.
struct VoiceFields {
  std::string audio, words, words_input, sound_only;
};

std::filesystem::path user_data_dir();
std::filesystem::path voices_dir();
bool valid_voice_name(std::string_view name);
std::vector<std::string> saved_voices();
std::optional<SavedVoice> saved_voice(const std::string& name);
void save_voice(const std::string& name, std::string_view wav, std::string_view words);
bool remove_voice(const std::string& name);

// audio is empty for a model that copies no voice.
VoiceFields voice_fields(const Model& model);
bool built_in_voice(const Model& model, const std::string& name);

}  // namespace mm
