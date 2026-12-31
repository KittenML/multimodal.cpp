// The sampler fields of a request as options of audio.cpp.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "multimodal.h"

namespace vc::ggml_tts {

struct Sampling {
  std::vector<std::pair<const char*, std::string>> options;
  std::string error;           // why the value of `field` is refused
  const char* field = nullptr;
  const char* unsupported = nullptr;  // a field that the model does not have
};

// The request field of the first sampler setting in `bits`.
inline const char* sampler_name(uint32_t bits) {
  for (const auto& [bit, name] : {std::pair<uint32_t, const char*>{MM_SAMPLER_HAS_PRESET, "preset"},
                                  {MM_SAMPLER_HAS_TEMPERATURE, "temperature"}, {MM_SAMPLER_HAS_TOP_P, "top_p"},
                                  {MM_SAMPLER_HAS_TOP_K, "top_k"}, {MM_SAMPLER_HAS_MIN_P, "min_p"},
                                  {MM_SAMPLER_HAS_MAX_NEW_TOKENS, "max_tokens"},
                                  {MM_SAMPLER_HAS_REPETITION_PENALTY, "repetition_penalty"},
                                  {MM_SAMPLER_HAS_CFG_SCALE, "cfg_scale"}})
    if (bits & bit) return name;
  return "sampler";
}

// `has` tells which options the model lists. A field that it does not list is refused, not dropped.
template <class Has>
Sampling sampling_options(const mm_sampler& sp, Has has) {
  Sampling out;
  uint32_t known = 0;
  const auto add = [&](uint32_t bit, const char* option, bool valid, std::string value, const char* why = nullptr) {
    known |= bit;
    if (!(sp.present & bit) || out.field) return;
    if (!valid) {
      out.field = option;
      out.error = std::string("invalid ") + option + (why ? why : "");
    } else if (!has(option)) {
      out.unsupported = option;
    } else {
      out.options.emplace_back(option, std::move(value));
    }
  };
  const auto real = [](double v) { char b[32]; std::snprintf(b, sizeof b, "%.9g", v); return std::string(b); };
  add(MM_SAMPLER_HAS_PRESET, "preset", sp.preset == 1 || sp.preset == 2, sp.preset == 2 ? "expressive" : "stable",
      ": use stable or expressive");
  add(MM_SAMPLER_HAS_TEMPERATURE, "temperature", sp.temperature >= 0 && sp.temperature <= 5, real(sp.temperature));
  add(MM_SAMPLER_HAS_TOP_P, "top_p", sp.top_p > 0 && sp.top_p <= 1, real(sp.top_p));
  add(MM_SAMPLER_HAS_TOP_K, "top_k", sp.top_k >= 0, std::to_string(sp.top_k));
  add(MM_SAMPLER_HAS_MIN_P, "min_p", sp.min_p >= 0 && sp.min_p <= 1, real(sp.min_p));
  add(MM_SAMPLER_HAS_REPETITION_PENALTY, "repetition_penalty", sp.repetition_penalty > 0 && sp.repetition_penalty <= 5,
      real(sp.repetition_penalty));
  add(MM_SAMPLER_HAS_MAX_NEW_TOKENS, "max_tokens", true, std::to_string(sp.max_new_tokens));  // its caller has a limit
  if (sp.present & ~known) out.unsupported = sampler_name(sp.present & ~known);
  return out;
}

}  // namespace vc::ggml_tts
