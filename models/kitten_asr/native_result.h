#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "../../core/src/registry/json_lite.h"

namespace vc::kitten_asr {

std::optional<std::string> canonical_language(std::string_view hint);
std::string trim(std::string_view text);
// The chat text before and after the audio.
struct ChatText {
  std::string head, tail;
};
ChatText chat_text(const std::string& prompt, const std::string& reference, const std::string& language, bool enhanced);
json::Value decode_result(std::string_view raw, const std::string& language, const std::string& reference,
                          bool enhanced);
json::Value transcription_result(std::string_view text, const std::string& language,
                                 const std::string& reference, bool enhanced);
json::Value decode_error(std::string message, bool invalid_language = false);

}  // namespace vc::kitten_asr
