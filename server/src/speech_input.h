#pragma once

#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace vc {

struct SpeechInputError {
  const char* code;
  const char* message;
};

inline std::optional<SpeechInputError> validate_speech_input(const nlohmann::json& body) {
  const auto input = body.find("input");
  if (input == body.end() || !input->is_string())
    return SpeechInputError{"invalid_request_error", "input is required and must be a string"};
  if (input->get_ref<const std::string&>().find_first_not_of(" \t\r\n") == std::string::npos)
    return SpeechInputError{"invalid_input", "input must not be blank"};
  return std::nullopt;
}

}  // namespace vc
