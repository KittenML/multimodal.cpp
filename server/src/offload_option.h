// The shared "offload" model option: keep weights that do not fit in device memory in host memory and stream them in.
//   absent    the model's own memory settings, unchanged
//   "none"    every weight resident on the device
//   "auto"    stream what does not fit in the device's free memory
//   {"device_budget_mib": N}  stream what does not fit in N MiB of device memory
#pragma once

#include <cstdint>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace vc {

struct Offload {
  enum class Mode { unset, none, automatic, budget } mode = Mode::unset;
  int64_t budget_mib = 0;  // Mode::budget only
  bool streams() const { return mode == Mode::automatic || mode == Mode::budget; }
  // For runtimes that take one number: -1 = no streaming, 0 = budget from free memory, N = N MiB.
  int64_t runtime_budget_mib() const { return mode == Mode::budget ? budget_mib : mode == Mode::automatic ? 0 : -1; }
};

inline Offload parse_offload(const nlohmann::json& options) {
  const auto value = options.find("offload");
  if (value == options.end()) return {};
  if (value->is_string()) {
    if (*value == "none") return {Offload::Mode::none};
    if (*value == "auto") return {Offload::Mode::automatic};
  } else if (value->is_object() && value->size() == 1 && value->contains("device_budget_mib") &&
             value->at("device_budget_mib").is_number_integer() && value->at("device_budget_mib").get<int64_t>() > 0) {
    return {Offload::Mode::budget, value->at("device_budget_mib").get<int64_t>()};
  }
  throw std::invalid_argument(R"(option "offload" must be "auto", "none" or {"device_budget_mib": N} with N > 0)");
}

}  // namespace vc
