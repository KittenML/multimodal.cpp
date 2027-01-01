#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace mm {

using json = nlohmann::json;

struct Param {
  std::string name, type, flag, server;
  json def;
  std::map<std::string, json> backend_def;  // backends whose default differs
  // Numbers that the engine itself refuses: outside min and max, or not above "above". Also for one backend, where the
  // status can be "unsupported" too.
  json engine_limits = json::object();
  std::map<std::string, json, std::less<>> backend_limits;
  std::optional<double> min, max, above;
  std::vector<std::string> values;
  std::optional<double> step;
  std::string status;
  bool load = false;  // a runner's option too: it loads the model as the first request wants it
};

struct MemoryPeak {
  double gb;
  std::string source, scope;
  double minimum_gb = 0;  // least free memory that a clip was made with, for a model that streams its weights; 0: gb
  bool minimum_gb_linux_only = false;  // minimum_gb is reached where an allocation is refused, not on Windows or WSL
};

// A file that only some settings need ("extra_files": {file: {param: value}}, the value alone or a list of values). It is
// not part of the model's download: `run` gets it for the first request with such a setting, and `pull` ahead of time,
// with the setting or with --extras for all of them.
struct Extra {
  std::string file, param;
  json value;
  std::string precision;  // the tag whose own file it is; empty: every precision's
  std::string setting() const;  // param=value, the first of a list
};

struct Precision {
  std::string tag;
  std::string runner;  // the model's runner unless this precision names its own
  bool stream = false;  // streamed output; the model's outputs.stream unless this precision overrides it
  std::vector<std::string> backends, default_on, files;
  std::vector<std::string> voices;  // when this runner's presets differ from the model's voice parameter
  std::vector<Extra> extras;        // extra files in this precision's own format
  double memory_gb = 0;
  json server_config;
  std::string source, convert_command;
  json runner_env;
  std::vector<std::string> sha256_sidecars;
  std::string memory_gb_source;
  std::map<std::string, MemoryPeak, std::less<>> memory_by_backend;
  // Effective CUDA floor for the current platform, with optional platform-specific overrides.
  std::optional<std::pair<int, int>> cuda_min_compute_capability;
  std::map<std::string, std::pair<int, int>, std::less<>> cuda_min_compute_capability_by_platform;
  // On this platform, a newer GPU takes the general default instead of this platform default (not tested there).
  std::optional<std::pair<int, int>> cuda_default_max_compute_capability;
  std::vector<std::string> rocm_gfx;
  // CPU builds that ship this precision's runner support (cpu_platform() names); empty means every platform.
  std::vector<std::string> cpu_platforms;
  bool cpu_elsewhere = false;  // listed for CPU, but not on this platform
  // The CPU default on this platform, in place of the general one (the catalog's cpu_default_platforms).
  bool cpu_default = false;
  // GPU backends that ship only on these platforms (cpu_platform() names). Elsewhere they leave backends.
  std::map<std::string, std::vector<std::string>, std::less<>> backend_platforms;
  // On this platform the CPU takes it when the GPU has less memory free than it needs (cpu_if_gpu_memory_short).
  bool cpu_if_gpu_memory_short = false;
  // The name in the model's text_encoders of the one this precision loads, and copies of it that load each other one.
  // text_encoder is set on such a copy only.
  std::string default_encoder, text_encoder;
  std::map<std::string, std::shared_ptr<const Precision>, std::less<>> other_encoders;
  // A voice that loads its own weights. The default keeps the unmodified precision.
  std::string voice;
  std::map<std::string, std::shared_ptr<const Precision>, std::less<>> voice_packs;
  // Catalog-owned backend file sets. Backends in one set share one durable projection and identity.
  std::string backend_file_set;
  std::vector<std::string> backend_file_set_backends;
  std::map<std::string, std::shared_ptr<const Precision>, std::less<>> backend_file_variants;
  // Itself as it ran from a pack converted on this computer, before the files it lists were published
  // ("converted_config" in the catalog). Null without one.
  std::shared_ptr<const Precision> earlier;
};

struct Model {
  std::string id, name, kind, runner, server_model, route, license, source;
  std::vector<std::string> aliases, tasks;
  json inputs, outputs, features;
  std::map<std::string, Param> params;
  std::map<std::string, Precision> precisions;
  std::string license_url, convert_command;
  std::vector<std::string> text_encoders;  // names a precision's text encoder can be swapped for
  std::vector<std::string> text_tags;  // directions that a speech model takes in its text: "[sad]", "<sigh>", "(((word)))"
  bool gated = false;
  std::vector<Extra> extras;  // the ones that every precision shares; a precision can have its own
  json manifest;

  bool accepts_local_weights() const { return id == "whisper-turbo" || id == "kokoro"; }
};

// What a license lets a user do, in one line. The page translates these lines (ui/i18n.js).
struct LicenseUse {
  std::string_view license, terms, use;  // terms: "open", "conditions" or "noncommercial"
};
const LicenseUse* license_use(std::string_view license);  // null for a license the table does not have
std::string download_license_notice(const Model& model, const Precision& precision);

struct Catalog {
  static Catalog load(const std::filesystem::path& dir);
  const Model* find(std::string_view id_or_alias) const;
  // The precision that an older single-precision name stands for ("aliases" of a precision), or "".
  std::string_view alias_precision(std::string_view alias) const;
  std::vector<const Model*> all() const;

 private:
  std::map<std::string, Model, std::less<>> models_;
  std::map<std::string, std::pair<std::string, std::string>, std::less<>> aliases_;  // model ID, precision or ""
};

// The extra files that these params need with this precision; every one of them when `params` is null.
std::vector<Extra> extra_files(const Model&, const Precision&, const json& params);
// Names the "[words]" and "<word>" in the text that a model with text_tags does not know; "" without one.
std::string unknown_tags(const Model&, std::string_view text);
std::string default_precision(const Model&, std::string_view backend);
// The precision with the named text encoder: itself for "" or its own, a copy for another. Null when there is no such one.
const Precision* with_text_encoder(const Precision&, std::string_view name);
// Select a voice pack from a listed precision. An omitted voice, Amy or default keeps that precision.
const Precision* with_voice(const Precision&, std::string_view name);
// Select a catalog-owned file projection after voice selection. An unconfigured precision stays unchanged;
// an unknown backend on a configured precision returns null. This does not change download or cache behavior.
const Precision* with_backend_files(const Precision&, std::string_view backend);
// Metadata for a named upstream voice, including voices without a runnable pack.
const json* catalog_voice(const Model&, std::string_view name);
const Precision* select_voice_pack(const Model&, const Precision&, std::string_view name);
std::string voice_blocker(const Model&, std::string_view name);
// The phone records its files without recording which text encoder was selected for a precision.
bool phone_precision_cached(const Precision&, const std::set<std::string>& files);
std::vector<std::string> unshared_phone_files(const Catalog&, const Model&, const Precision&,
                                             const std::set<std::string>& files);
// Resolve "$cpu_platform" patches and "$cpu_limit" for another machine (the iPhone: "ios-arm64", 6 cores).
// `quota` stands in for a container's CPU quota in whole CPUs (0: none), `cores` for its physical cores (0: cpus).
void set_target_platform(std::string_view cpu_platform, unsigned cpus, unsigned quota = 0, unsigned cores = 0);
// Clamp physical RAM (zero when unknown) to the effective limit on standard Linux cgroup mounts.
std::uint64_t cgroup_ram(std::uint64_t bytes, const std::filesystem::path& system_root);
// Catalog budgets and device probes use GiB. Text and SI suffixes use decimal GB.
inline constexpr double gib_in_gb = 1.073741824;
inline constexpr double runner_context_gib = 0.5 / gib_in_gb;  // a runner's GPU context, beside its measured memory
double memory_gb(const Precision&, std::string_view backend);
double minimum_memory_gb(const Precision&, std::string_view backend);
// serve's budget without --max-memory, in GiB: 24 GB, or what this computer has when that is less. A graphics card's
// models are counted against the card, so the larger of main memory (`ram`, bytes; 0: unknown) and the cards' total
// (`cards_gib`) counts.
double default_max_memory_gib(std::uint64_t ram, double cards_gib);
// What Metal lets a program use of a Mac's memory (`ram`, bytes) for the GPU, in bytes: Metal's recommendedMaxWorkingSetSize,
// which takes 30 to 40 ms to ask for. Apple names 21 GB of 32 GB and 48 GB of 64 GB (Tech Talk 10580); newer systems allow a
// little more. `limit_mb` is the user's own limit, the sysctl iogpu.wired_limit_mb (0: none).
std::uint64_t metal_memory(std::uint64_t ram, std::uint64_t limit_mb);
std::string format_memory_gb(double gib);
// card: the GPU's compute capability ("8.9") or gfx target ("gfx1100"), for the settings under "$card"; "": none.
json runner_config(const Model&, const Precision&, std::string_view backend,
                   const std::filesystem::path& files_dir, std::string_view card = {});
// Models with `source: convert` are converted on a computer (tools/get_model.py prints the folder it writes); copying
// that folder's contents to converted_dir lets the CLI run them there, including on phones, which have no Python.
bool needs_conversion(const Model&, const Precision&);
std::filesystem::path converted_dir(const std::filesystem::path& home, const Model&, const Precision&);
// Folders a converted pack uses outside itself ("$file:../..." in the config for `backend`, e.g. a frontend runtime
// the converter prepares beside the pack), relative to the pack: they are copied too, to the same place beside dir.
std::vector<std::filesystem::path> conversion_extras(const Precision&, std::string_view backend);
// Whether dir holds a converted pack: not empty, with every "$file:" path of the config for `backend`.
bool converted(const Precision&, std::string_view backend, const std::filesystem::path& dir);
// The precision to run on `backend`: its earlier form while that pack is on this computer, so nothing is downloaded again.
const Precision& installed_form(const std::filesystem::path& home, const Model&, const Precision&, std::string_view backend);
// Installed for listing: converted for at least one of the precision's backends.
bool converted_any(const Precision&, const std::filesystem::path& dir);
std::string conversion_hint(const Precision&, std::string_view backend, const std::filesystem::path& dir);
// Point a runner config at GPU `index`: the multimodal engine entry and any "CUDA<n>"/"ROCm<n>" model device option.
void select_gpu(json& config, std::string_view backend, int index);
// Wan on a Radeon card, in GiB. The transformer stays on the GPU between requests where 4 GiB of the budget remain beside
// it, but the decoder needs 6 GiB of workspace beside its weights: on a 16 GB card a clip then fails after its last step.
// True where only the transformer fits, so that every part has to be loaded for its phase.
inline bool wan_loads_by_phase(double transformer, double decoder, double card, double budget) {
  return transformer + 4 <= std::min(card, budget) && transformer + decoder + 6 > card;
}
// The setting with the limits that the engine has too, on this backend.
Param param_on(const Param& param, std::string_view backend);
// Why the engine refuses this value, or nothing. The speech route sends on every other number, also one that the
// command line and the page do not offer.
std::string engine_error(const Model& model, const Param& param, const json& value, std::string_view backend);
json param_default(const Param&, std::string_view backend, const Precision* precision = nullptr);
std::map<std::string, std::string> runner_environment(const Precision&, std::string_view backend,
                                                      const std::filesystem::path& files_dir);
// The catalog name of a parameter given by that name or by its API name ("num_frames" for Wan's "frames"); an unknown
// name comes back unchanged.
std::string param_name(const Model&, std::string_view name);
// --threads for one entry of a runner config: every CPU thread count the model has.
bool takes_threads(const json& model_config);  // whether its engine has a CPU thread count
void set_threads(json& model_config, int threads);
// Of a request's settings those that the catalog marks with "load": options for the runner that it starts.
json load_options(const Model&, const json& request);
// Why the picture of a video is too large to save, or nothing. `params` may leave out a side.
std::string video_size_error(const Model&, const json& params, std::string_view backend = {});
std::string validate_request(const Model&, const json& params, const json& inputs,
                             std::string_view task, const Precision* precision = nullptr, std::string_view backend = {},
                             std::string* field = nullptr);
void use_listed_voice(const Model&, json& params, const Precision* precision = nullptr);

// Pulled entries may be model IDs or model:precision pairs.
std::string render_list(const Catalog&, const std::vector<std::string>& pulled = {}, bool show_all = false,
                        const std::function<bool(const Model&, const Precision&)>& runnable = {});
std::string render_show(const Model&);
// The "data" array of GET /v1/models/loaded, for `multimodal ps`.
std::string render_loaded(const json& models);
// Tests only: parse catalogs as the package for another platform would (cpu_platforms names such as
// "android-arm64"), on a chip with SME2 or without. An empty name restores this build's platform.
void override_cpu_platform(std::string platform, bool sme2 = false);

} // namespace mm
