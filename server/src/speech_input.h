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

// The field of a speech request that a refusal is about. Some engines name a group of settings, or nothing.
inline std::string speech_refused_field(const std::string& param, const std::string& message, const nlohmann::json& sampler,
                                        const nlohmann::json& control) {
  if ((param == "sampler" || (param.empty() && message.starts_with("sampler"))) && !sampler.empty()) return sampler.begin().key();
  if (param == "control_json" || (param == "control" && !control.empty())) {
    for (const auto& [name, value] : control.items())
      if (message.find(name) != std::string::npos) return name;
    return control.size() == 1 ? control.begin().key() : "control";
  }
  return param;
}

}  // namespace vc
