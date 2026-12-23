#pragma once

#include "catalog.h"
#include "runner.h"

#include <filesystem>
#include <functional>
#include <memory>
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
  std::string phone{};
  // For a GPU that a request chose: what CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES shows its runner. Empty: all.
  std::string visible{};
};

// A GPU or the processor of this computer, which a request or the page can choose.
struct Choice {
  std::string id, name, uuid;
  double memory_gb = 0;  // GiB of a graphics card's own memory
};

CliOptions parse_cli(int argc, char** argv);
void check_cpu();
std::filesystem::path utf8_path(std::string_view value);
std::string utf8(const std::filesystem::path& path);
// tag (a requested precision) only matters for --device iphone, which uses the phone's CPU for CPU-only precisions.
Device select_device(const std::string& requested, const Model* model = nullptr, std::string_view tag = {});
// Each GPU (cuda:N, rocm:N or metal) that this package can use, then "cpu". Asked once.
const std::vector<Choice>& device_choices();
// The device that a request names, which has to be one of device_choices().
Device chosen_device(const std::string& requested);
// Whether this install has what it takes to run the precision on the device.
bool runs_on(const Precision& precision, const Device& device);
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
// The length of the first sentence of `text` with the space after it, or 0 while its end has not arrived.
std::size_t sentence_end(std::string_view text);
// Standard input, a sentence at a time. A thread reads it, so the writer is never held up and Ctrl-C ends a wait.
class SentenceInput {
 public:
  explicit SentenceInput(std::function<bool()> stop) : stop_(std::move(stop)) {}
  std::string next();  // empty at the end of the input, or once stop() is true
  bool used() const { return shared_ != nullptr; }
  struct Shared;

 private:
  std::function<bool()> stop_;
  std::shared_ptr<Shared> shared_;
  bool said_ = false;
};
// With `live`, text from standard input is returned a sentence at a time, the first one here.
std::string prepare_inputs(const Model& model, const CliOptions& options, json& inputs, SentenceInput* live = nullptr);
std::string resolve_task(const Model& model, const CliOptions& options, const json& inputs);
// `multimodal mcp`: answers an assistant on stdin and stdout until stdin ends.
int mcp_main(const Catalog& catalog, const std::filesystem::path& home, const std::filesystem::path& files_dir);

}  // namespace mm
