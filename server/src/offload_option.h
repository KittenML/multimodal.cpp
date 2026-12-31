// The shared "offload" model option: keep weights that do not fit in device memory in host memory and stream them in.
//   absent    the model's own memory settings, unchanged
//   "none"    every weight resident on the device
//   "auto"    the same, but what does not fit in the device's free memory streams: never more than without the option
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

// The settings of the video runtime, whose budget is the smaller of max_vram_gb and the free memory at any time. So the
// model's own settings already are "auto". "none" and a size replace them.
inline nlohmann::json video_offload(nlohmann::json options) {
  const auto offload = parse_offload(options);
  if (offload.mode == Offload::Mode::none || offload.mode == Offload::Mode::budget)
    options.update({{"max_vram_gb", double(offload.budget_mib) / 1024}, {"dit_offload", false},
                    {"text_encoder_offload", false}, {"vae_offload", false}});
  return options;
}

// The settings of FLUX.2: its text encoder waits in host memory with a size, or when the device is short of memory.
inline nlohmann::json flux2_offload(nlohmann::json options, bool short_of_memory) {
  const auto offload = parse_offload(options);
  if (offload.mode == Offload::Mode::none)
    options.update({{"stream_text", false}, {"pin_text_weights", false}, {"text_device", options.value("device", "CUDA0")}});
  else if (offload.mode == Offload::Mode::budget)
    options["stream_text"] = true;
  else if (short_of_memory && !options.contains("stream_text"))
    options.update({{"stream_text", true}, {"pin_text_weights", !options.value("device", "CUDA0").starts_with("MTL")},
                    {"told_slower", true}});
  return options;
}

}  // namespace vc
