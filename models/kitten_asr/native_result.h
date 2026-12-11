#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "../../core/src/registry/json_lite.h"

namespace vc::kitten_asr {

std::optional<std::string> canonical_language(std::string_view hint);
std::string trim(std::string_view text);
json::Value decode_result(std::string_view raw, const std::string& language, const std::string& prompt,
                          bool enhanced);
json::Value transcription_result(std::string_view text, const std::string& language,
                                 const std::string& prompt, bool enhanced);
json::Value decode_error(std::string message, bool invalid_language = false);

}  // namespace vc::kitten_asr
