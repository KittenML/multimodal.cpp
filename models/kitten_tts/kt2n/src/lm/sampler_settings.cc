// Sampler presets, the request parse and the finish names of include/kt2n/lm.h: host code shared by every backend.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>

#include "kt2n/lm.h"

namespace kt2n::lm {

SamplerSettings preset(SamplerMode mode) {
  SamplerSettings s;
  switch (mode) {
    case SamplerMode::kRelease: s.temperature = 0.7f; s.top_p = 0.9f; s.top_k = 100; s.min_p = 0.05f; break;
    case SamplerMode::kStable: s.temperature = 0.8f; s.top_p = 0.8f; s.top_k = 50; s.min_p = 0.0f; break;
    case SamplerMode::kExpressive:
    case SamplerMode::kAdvanced: s.temperature = 0.9f; s.top_p = 0.9f; s.top_k = 50; s.min_p = 0.0f; break;
  }
  return s;
}

namespace {

std::string py_float(double v) {
  // Python's str(float) for the range ends used in the messages (0.3, 2.0, 0.5, 1.0, 0.0).
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f", v);
  return buf;
}

bool check_range(const char* name, double v, double lo, double hi, bool integer, std::string* msg) {
  const bool ok = std::isfinite(v) && v >= lo && v <= hi && (!integer || v == std::floor(v));
  if (!ok) {
    if (integer) {
      *msg = std::string(name) + " must be an integer between " + std::to_string(static_cast<long long>(lo)) +
             " and " + std::to_string(static_cast<long long>(hi)) + ".";
    } else {
      *msg = std::string(name) + " must be a number between " + py_float(lo) + " and " + py_float(hi) + ".";
    }
  }
  return ok;
}

}  // namespace

std::string resolve_sampler(const SamplerRequest& req, SamplerMode no_settings_default, SamplerSettings* out,
                            std::string* param) {
  std::string msg;
  auto fail = [&](const char* p) {
    if (param) *param = p;
    return msg;
  };
  SamplerMode base = no_settings_default;
  if (req.mode) {
    std::string m = *req.mode;
    m.erase(0, m.find_first_not_of(" \t\r\n"));
    m.erase(m.find_last_not_of(" \t\r\n") + 1);
    std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (m == "stable") {
      base = SamplerMode::kStable;
    } else if (m == "expressive") {
      base = SamplerMode::kExpressive;
    } else {
      msg = "mode must be one of: stable, expressive.";
      return fail("mode");
    }
  } else if (req.temperature || req.top_p || req.top_k || req.min_p) {
    base = SamplerMode::kExpressive;  // the documented mode default
  }
  if (req.temperature && !check_range("temperature", *req.temperature, 0.3, 2.0, false, &msg)) return fail("temperature");
  if (req.top_p && !check_range("top_p", *req.top_p, 0.5, 1.0, false, &msg)) return fail("top_p");
  if (req.top_k && !check_range("top_k", *req.top_k, 0, 200, true, &msg)) return fail("top_k");
  if (req.min_p && !check_range("min_p", *req.min_p, 0.0, 0.5, false, &msg)) return fail("min_p");
  if (req.max_new_tokens && !check_range("max_new_tokens", *req.max_new_tokens, 500, 12000, true, &msg)) {
    return fail("max_new_tokens");
  }
  SamplerSettings s = preset(base);
  if (req.temperature) s.temperature = static_cast<float>(*req.temperature);
  if (req.top_p) s.top_p = static_cast<float>(*req.top_p);
  if (req.top_k) s.top_k = static_cast<int32_t>(*req.top_k);
  if (req.min_p) s.min_p = static_cast<float>(*req.min_p);
  s.max_new_tokens = req.max_new_tokens ? static_cast<int32_t>(*req.max_new_tokens) : 0;
  if (out) *out = s;
  return "";
}

const char* finish_name(Finish f) {
  switch (f) {
    case Finish::kNone: return "none";
    case Finish::kEos: return "eos";
    case Finish::kStop: return "stop";
    case Finish::kBudget: return "budget";
    case Finish::kMaxNewTokens: return "max_new_tokens";
    case Finish::kCeiling: return "ceiling";
    case Finish::kCancelled: return "cancelled";
  }
  return "?";
}

}  // namespace kt2n::lm
