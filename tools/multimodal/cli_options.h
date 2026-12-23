#pragma once

#include "catalog.h"
#include "runner.h"

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm {

struct CliError : std::runtime_error {
  CliError(int code, std::string message, std::string hint);
  int code;
  std::string hint;
};

struct Assignment {
  std::string name, value, flag;
};

struct CliOptions {
  std::string command, model, positional, output, device, offload, task;
  bool has_positional = false;
  std::string host = "127.0.0.1";
  int port = 8000;
  std::string keep_alive = "5m", max_memory, models;  // max_memory: empty = the default, 24GB
  int threads = 0;
  bool help = false, json = false, quiet = false, verbose = false, all = false, stream = false, play = false, no_ui = false;
  std::vector<Assignment> params, inputs;
  std::vector<std::string> more;  // recordings after the first one
};

struct Device {
  std::string backend, label, name;
  int index = 0;
  // "iphone" or "iphone:UDID" when the model runs on a connected iPhone (backend is then the phone's metal or cpu).
  std::string phone;
};

CliOptions parse_cli(int argc, char** argv);
void check_cpu();
std::filesystem::path utf8_path(std::string_view value);
std::string utf8(const std::filesystem::path& path);
// tag (a requested precision) only matters for --device iphone, which uses the phone's CPU for CPU-only precisions.
Device select_device(const std::string& requested, const Model* model = nullptr, std::string_view tag = {});
// GET /v1/system: the hardware that runs the models, main memory and disk, in GB. What cannot be read is left out.
json system_info(const Device& device, const std::filesystem::path& home);
json offload_value(const std::string& value);
const Precision& select_precision(const Model& model, std::string_view precision, const Device& device,
                                  std::string_view display_id = {});
// --device iphone: a CPU-only precision of a model that has Metal precisions has no runner in the iPhone app.
void check_phone_precision(const Model& model, const Precision& precision, const Device& device,
                           std::string_view display_id);
void check_architecture(const Model& model, const Precision& precision, const Device& device,
                        std::string_view display_id);
// A runner on the iPhone that ran out of memory (std::bad_alloc, a failed allocation or mapping, or iOS stopping the
// app at its memory limit) becomes one clear error: what the model needs, what the app may use, and smaller precisions.
std::optional<RunnerError> phone_memory_error(const RunnerError& error, const Model& model, const Precision& precision,
                                              const std::filesystem::path& files_dir, std::string_view display_id);
// Puts --offload into a runner's model entry, and the placement that Wan needs on a small Radeon card.
void set_offload(json& entry, const json& offload, const Device& device);
void warn_low_memory(const Model& model, const Precision& precision, const Device& device, const std::string& offload,
                     std::string_view display_id);
std::string model_hint(const Catalog& catalog, std::string_view query);
std::string params_hint(const Model& model);
std::string inputs_hint(const Model& model);
json parse_params(const Model& model, const std::vector<Assignment>& options);
std::string prepare_inputs(const Model& model, const CliOptions& options, json& inputs);
std::string resolve_task(const Model& model, const CliOptions& options, const json& inputs);
// `multimodal mcp`: answers an assistant on stdin and stdout until stdin ends.
int mcp_main(const Catalog& catalog, const std::filesystem::path& home, const std::filesystem::path& files_dir);

}  // namespace mm
