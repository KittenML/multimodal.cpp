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
  std::string text_encoder;  // --text-encoder
  bool has_positional = false;
  std::string host = "127.0.0.1", mic;
  std::vector<std::string> allow_origins;  // pages besides loopback ones that may use `serve`
  int port = 8000;
  std::string keep_alive = "5m", max_memory, models;  // max_memory: empty = default_max_memory()
  int threads = 0;
  int count = 1;  // run -n: how many images
  bool intermediate = false;  // a picture that an upscaler reads next: where it was written is no result
  bool help = false, json = false, quiet = false, verbose = false, all = false, stream = false, play = false, no_ui = false,
       list_mics = false, yes = false,  // yes: download without asking
       extras = false;                  // pull --extras: also the files that only some settings need
  std::vector<Assignment> params, inputs;
  std::vector<std::string> more;  // recordings after the first one
  std::string listed_path;  // the file that a list named, when the upload is a copy of it
  std::string listed_name;  // the name that a list gave the recording
  double listed_offset = 0;  // where in that file the upload starts, in seconds
};

struct Device {
  std::string backend, label, name;
  int index = 0;
  // "iphone" or "iphone:UDID" when the model runs on a connected iPhone (backend is then the phone's metal or cpu).
  std::string phone{};
  // For a GPU that a request chose: what CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES shows its runner. Empty: all.
  std::string visible{};
  // Why the CPU was chosen in a GPU package whose GPU is hidden or cannot run the model, or "".
  std::string cpu_reason{};
  // --offload streams weights from system memory, and removal is not about this card: both take the published default.
  bool keep_default = false;
};

// A GPU or the processor of this computer, which a request or the page can choose.
struct Choice {
  std::string id, name, uuid;
  double memory_gb = 0;  // GiB of a graphics card's own memory, or what the GPU of a Mac can use
};

// Whether the runner streams this precision's weights by the catalog's own settings, so that it can need less memory
// than a precision with smaller files.
bool streams_by_default(const Precision&, const std::string& backend);
// Whether the catalog's memory figure of this precision for the backend is a measurement.
bool measured_on(const Precision&, std::string_view backend);
CliOptions parse_cli(int argc, char** argv);
void check_cpu();
std::filesystem::path utf8_path(std::string_view value);
std::string utf8(const std::filesystem::path& path);
// tag (a requested precision) matters for --device iphone, which uses the phone's CPU for CPU-only precisions, and with
// no --device on a GPU that cannot run the model or that precision, which leaves it to the CPU if main memory holds it.
// served: a running `multimodal serve` takes the job. Its loaded models hold the card, so free memory is not judged.
// running: false for a download or a removal, which may name a GPU that is hidden.
Device select_device(const std::string& requested, const Model* model = nullptr, std::string_view tag = {},
                     std::string_view text_encoder = {}, bool served = false, bool running = true);
// The Metal package in a macOS virtual machine whose virtual GPU ggml's kernels do not run on. The CPU is used there.
bool unusable_virtual_gpu();
// Each GPU (cuda:N, rocm:N or metal) that this package can use, then "cpu". Asked until the drivers answer.
std::vector<Choice> device_choices();
// The device that a request names, which has to be one of device_choices().
Device chosen_device(const std::string& requested);
// The GPU's compute capability ("8.9") or gfx target ("gfx1100"); "" for the processor or a GPU that does not answer.
std::string gpu_kind(const Device& device);
// Whether `pull` and `run` accept the precision on the device. Report a missing runner only on compatible hardware.
bool runs_on(const Precision& precision, const Device& device, bool* missing_runner = nullptr);
// Whether they accept it on any device of this computer, or of the iPhone named as --device iphone[:UDID].
bool runs_here(const Model& model, const Precision& precision, const std::string& phone = {});
// GET /v1/system: the hardware that runs the models, main memory and disk, in GB. What cannot be read is left out.
json system_info(const Device& device, const std::filesystem::path& home);
// serve's budget without --max-memory, in GiB, for a server that was started with --device `requested` (empty: none).
double default_max_memory(const std::string& requested);
json offload_value(const std::string& value);
void check_offload(const Model& model, const Precision& precision, const Device& device, const json& offload);
// What a request that asks for `asked` gets, or "" for what the server gives the model without it: a request can only lower that.
// `limited`: the user chose the server's `limit_gib`.
std::string request_offload(const std::string& asked, const json& server, double limit_gib, bool limited, const Model& model,
                            const Precision& precision, const Device& device);
// The --offload size that lowers the graphics memory of this model on this device, or "".
std::string saving_offload(const Model& model, const Precision& precision, const Device& device);
// --text-encoder and the text_encoder request field: the precision with that text encoder, or an error naming them.
const Precision& select_text_encoder(const Model& model, const Precision& precision, const std::string& name);
// Without a precision, the model's default, or a smaller verified one when the default does not fit the GPU: `why`
// then says which figures decided it. This is what `pull` and `rm` mean by a name alone.
const Precision& select_precision(const Model& model, std::string_view precision, const Device& device,
                                  std::string_view display_id = {}, std::string* why = nullptr);
// What `run` and a request take: without a precision, the one above if it is downloaded, else the largest downloaded one
// that is smaller and runs on the device (`why` says so), else the one above.
const Precision& precision_to_run(const Model& model, std::string_view precision, const Device& device,
                                  std::string_view text_encoder = {}, std::string_view display_id = {},
                                  std::string* why = nullptr);
// Reads the card's free memory now, for select_precision() to use for the rest of this process.
void note_free_memory(const Device& device);
// What to do about an NVIDIA ("cuda") or AMD ("rocm") GPU that is in this computer and has no working driver. "" when the
// driver works, when there is no such GPU, and off Linux.
std::string driver_fix(const std::string& backend);
// A line about this computer's GPU: the CPU package does not use it (and what to run), or nvidia-smi fails or does not
// answer with the driver loaded. "" when there is nothing to say.
std::string gpu_note();
bool in_a_container();  // Docker or Podman, on Linux
// --device iphone: a CPU-only precision of a model that has Metal precisions has no runner in the iPhone app.
void check_phone_precision(const Model& model, const Precision& precision, const Device& device,
                           std::string_view display_id);
void check_architecture(const Model& model, const Precision& precision, const Device& device,
                        std::string_view display_id,
                        bool running = true);  // false: only downloading, which needs no driver
// A runner on the iPhone that ran out of memory (std::bad_alloc, a failed allocation or mapping, or iOS stopping the
// app at its memory limit) becomes one clear error: what the model needs, what the app may use, and smaller precisions.
std::optional<RunnerError> phone_memory_error(const RunnerError& error, const Model& model, const Precision& precision,
                                              const std::filesystem::path& files_dir, std::string_view display_id);
// Puts --offload into a runner's model entry, and the placement that Wan needs on a small Radeon card.
void set_offload(json& entry, const json& offload, const Device& device);
// Whether a load would stream beside what the card already holds instead of failing: a runner that streams by itself
// (FLUX.2, Z-Image, Qwen Image) on an NVIDIA card with less free memory than it needs.
bool streams_on_a_full_card(const Model&, const Precision&, const Device&);
// Whether this model takes --offload. Refuses a size that it cannot keep to on this device. `option`: what the user called it.
bool check_offload(const Model& model, const Precision& precision, const Device& device, const std::string& offload,
                   std::string_view display_id, const std::string& option = "--offload");
// Whether an out-of-memory hint names --offload 8GB: this runner reads the option on this device, and does not move all
// it can by itself.
bool offload_size_helps(json config, const Device& device);
// Says on standard error when a model is unlikely to fit in memory; never stops. `loading`: it loads now, not only pulls.
void warn_low_memory(const Model& model, const Precision& precision, const Device& device, const std::string& offload,
                     std::string_view display_id, bool loading);
// After a GPU ran out of memory: names the largest smaller precision whose measured memory fits beside what other programs
// hold, or "". `loaded`: the runner that failed still holds the weights of `precision`.
std::string smaller_precision_hint(const Model& model, const Precision& precision, const Device& device, bool loaded);
// The model to begin with for a kind of work: the usual one, or one that a --kitten or --only package has instead.
// "" when the package has none.
std::string first_model(const Catalog& catalog, std::string_view kind);
// How to get every model, for the owner of a --kitten or --only package. "" in a full package.
std::string full_package_hint(const Catalog& catalog);
std::string model_hint(const Catalog& catalog, std::string_view query);
std::string params_hint(const Model& model);
std::string inputs_hint(const Model& model);
json parse_params(const Model& model, const std::vector<Assignment>& options);
// Sets *live, and reads nothing, when --play is to speak piped text as it arrives.
std::string prepare_inputs(const Model& model, const CliOptions& options, json& inputs, bool* live = nullptr);
std::string resolve_task(const Model& model, const CliOptions& options, const json& inputs);
// `multimodal mcp`: answers an assistant on stdin and stdout until stdin ends.
int mcp_main(const Catalog& catalog, const std::filesystem::path& home, const std::filesystem::path& files_dir);

}  // namespace mm
