// The limits of a Wan request's settings, apart from the backend so that a test can check them without weights.
#pragma once

#include "host.h"

#include <cmath>
#include <string>
#include <utility>

namespace vc {

inline Error wan_invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_wan_request", std::move(detail), std::move(field));
}

inline Error check_wan_settings(const json& settings) {
  const auto integer = [&](const char* field, int64_t low, int64_t high) {
    const auto& value = settings.at(field);
    return value.is_number_integer() && value.get<int64_t>() >= low && value.get<int64_t>() <= high;
  };
  const auto number = [&](const char* field, double low, double high) {
    const auto& value = settings.at(field);
    return value.is_number() && value.get<double>() >= low && value.get<double>() <= high;
  };
  for (const char* field : {"width", "height"})
    if (!integer(field, 16, 4096) || settings.at(field).get<int>() % 16)
      return wan_invalid(field, "expected a multiple of 16 up to 4096");
  if (settings.at("width").get<int64_t>() * settings.at("height").get<int64_t>() > 1280 * 720)
    return wan_invalid("width", "at most 1280x720 pixels");
  if (!integer("num_frames", 1, 625) || (settings.at("num_frames").get<int>() - 1) % 4)
    return wan_invalid("num_frames", "expected 4n + 1 frames, at most 625");
  // The server hands fps over as a double.
  if (!number("fps", 1, 120) || settings.at("fps").get<double>() != std::floor(settings.at("fps").get<double>()))
    return wan_invalid("fps", "expected an integer from 1 to 120");
  if (!integer("steps", 1, 250)) return wan_invalid("steps", "expected an integer from 1 to 250");
  if (!settings.at("seed").is_number_integer()) return wan_invalid("seed", "expected an integer");
  if (!number("guidance_scale", 0.01, 100)) return wan_invalid("guidance_scale", "expected a number from 0.01 to 100");
  if (settings.contains("boundary_ratio")) {  // Wan2.2 A14B's two transformers
    if (!number("guidance_scale_2", 0.01, 100)) return wan_invalid("guidance_scale_2", "expected a number from 0.01 to 100");
    if (!number("boundary_ratio", 0, 1)) return wan_invalid("boundary_ratio", "expected a number from 0 to 1");
  }
  if (!number("flow_shift", 0.01, 20)) return wan_invalid("flow_shift", "expected a number from 0.01 to 20");
  const auto& sampler = settings.at("sampler");
  if (sampler != "unipc" && sampler != "euler") return wan_invalid("sampler", "expected unipc or euler");
  if (!settings.at("negative_prompt").is_string()) return wan_invalid("negative_prompt", "expected text");
  return {};
}

}  // namespace vc
