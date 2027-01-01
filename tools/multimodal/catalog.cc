#include "catalog.h"
#include "android.h"
#include "vc/h264.h"
#include "vc/platform/usable_cpus.h"
#include "vc/voice_alias.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <vector>
#include <windows.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif

namespace mm {
namespace {

const char* cpu_platform();

bool contains(const std::vector<std::string>& values, std::string_view value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

bool phone_files_cached(const Precision& precision, const std::set<std::string>& files) {
  return !precision.files.empty() &&
         std::ranges::all_of(precision.files, [&](const auto& file) { return files.contains(file); });
}

std::string join(const std::vector<std::string>& values, std::string_view separator = ", ") {
  std::string out;
  for (const auto& value : values) {
    if (!out.empty()) out += separator;
    out += value;
  }
  return out;
}

// The model's runner first, then any other runner a precision names.
std::vector<std::string> runners(const Model& model) {
  std::vector<std::string> names{model.runner};
  for (const auto& [tag, precision] : model.precisions)
    if (!contains(names, precision.runner)) names.push_back(precision.runner);
  return names;
}

std::string keys(const json& object) {
  std::vector<std::string> names;
  for (const auto& entry : object.items()) names.push_back(entry.key());
  return names.empty() ? "none" : join(names);
}

std::string number(double value) {
  // Keep exact integer limits such as a 32-bit seed usable as command-line arguments.
  if (std::abs(value) < 0x1p53 && value == std::trunc(value)) return std::to_string(static_cast<int64_t>(value));
  std::ostringstream out;
  out << value;
  return out.str();
}

// On Windows, also under WSL, the driver moves GPU memory to system memory before it refuses an allocation.
bool gpu_memory_pages() {
#ifdef _WIN32
  return true;
#else
  static const bool wsl = [] {
    std::ifstream file("/proc/sys/kernel/osrelease");
    std::string release;
    file >> release;
    return release.find("icrosoft") != std::string::npos;  // "Microsoft" (WSL 1) or "microsoft" (WSL 2)
  }();
  return wsl;
#endif
}

// The python.org installer for Windows provides python, not python3.
std::string host_python(std::string command) {
#ifdef _WIN32
  if (command.starts_with("python3 ")) command.erase(6, 1);
#endif
  return command;
}

void replace_string(json& value, const std::string& from, const std::string& to) {
  if (value.is_object() || value.is_array()) {
    for (auto& item : value) replace_string(item, from, to);
  } else if (value.is_string() && value.get_ref<const std::string&>() == from) {
    value = to;
  }
}

// text_encoders: {name: {file, memory_gb of its weights}}. A precision's own is the one whose file it lists; a copy of
// the precision lists another file instead, and needs that much more or less memory.
void add_text_encoders(Model& model, const json& encoders) {
  if (!encoders.is_object()) throw std::runtime_error("text_encoders must be an object");
  for (const auto& [name, encoder] : encoders.items()) model.text_encoders.push_back(name);
  for (auto& [tag, precision] : model.precisions) {
    for (const auto& [own, mine] : encoders.items()) {
      const auto file = mine.at("file").get<std::string>();
      if (!contains(precision.files, file)) continue;
      std::map<std::string, std::shared_ptr<const Precision>, std::less<>> others;
      precision.default_encoder = own;
      // An encoder that streams is never whole on the device (FLUX.3), so its size does not move the peak.
      const bool streamed = precision.server_config.value("options", json::object()).value("stream_text", false);
      for (const auto& [name, theirs] : encoders.items()) {
        if (name == own) continue;
        const auto other = theirs.at("file").get<std::string>();
        const double more = streamed ? 0 : theirs.at("memory_gb").get<double>() - mine.at("memory_gb").get<double>();
        auto copy = std::make_shared<Precision>(precision);
        copy->text_encoder = name;
        std::replace(copy->files.begin(), copy->files.end(), file, other);
        replace_string(copy->server_config, "$file:" + file, "$file:" + other);
        if (copy->memory_gb > 0) {
          if (copy->memory_gb + more > 0) copy->memory_gb += more;
          copy->memory_gb_source = "estimate";
        }
        for (auto& [backend, peak] : copy->memory_by_backend) {
          // On a Mac the minimum is of a model that reads its text encoder from the file: another size does not move it.
          const double gb = peak.gb + more;
          const double least = peak.minimum_gb <= 0 ? 0 : backend == "metal" ? std::min(peak.minimum_gb, gb) : peak.minimum_gb + more;
          // Retain the baseline when a file-size delta cannot estimate both the peak and any minimum.
          if (gb > 0 && (peak.minimum_gb <= 0 || least > 0)) peak.gb = gb, peak.minimum_gb = least;
          peak.source = "estimate";
        }
        others.emplace(name, std::move(copy));
      }
      precision.other_encoders = std::move(others);
    }
  }
}

// Optional file sets are inert until a caller explicitly selects one. Their stable names can later identify
// separate cache records and pull jobs; backends with identical files must share a set.
void add_backend_file_sets(Precision& precision, const json& entry) {
  const auto sets = entry.find("backend_file_sets");
  if (sets == entry.end()) return;
  if (!sets->is_object() || sets->empty()) throw std::runtime_error("backend_file_sets needs a nonempty object");
  if (precision.earlier || !precision.other_encoders.empty())
    throw std::runtime_error("backend_file_sets cannot combine with converted or text encoder variants");
  const auto listed = entry.at("backends").get<std::vector<std::string>>();
  std::set<std::string> used_backends, used_files;
  std::vector<std::set<std::string>> file_sets;
  std::map<std::string, std::shared_ptr<const Precision>, std::less<>> variants;
  for (const auto& [name, spec] : sets->items()) {
    if (name.empty() || name.front() == '-' || name.front() == '_' ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") != name.npos || !spec.is_object())
      throw std::runtime_error("invalid backend file set name or object: " + name);
    if (spec.size() != 2 || !spec.contains("backends") || !spec.contains("files"))
      throw std::runtime_error("backend file set accepts only backends and files: " + name);
    const auto backends = spec.at("backends").get<std::vector<std::string>>();
    const auto files = spec.at("files").get<std::vector<std::string>>();
    if (backends.empty() || files.empty()) throw std::runtime_error("backend file set needs backends and files: " + name);
    std::set<std::string> unique_files;
    for (const auto& file : files) {
      if (!contains(precision.files, file) || !unique_files.insert(file).second)
        throw std::runtime_error("backend file set must contain unique listed files: " + name);
      used_files.insert(file);
    }
    if (std::ranges::find(file_sets, unique_files) != file_sets.end())
      throw std::runtime_error("identical backend file sets must share a name");
    file_sets.push_back(std::move(unique_files));
    auto copy = std::make_shared<Precision>(precision);
    copy->backend_file_set = name;
    std::erase_if(copy->backends, [&](const auto& backend) { return !contains(backends, backend); });
    std::erase_if(copy->default_on, [&](const auto& backend) { return !contains(copy->backends, backend); });
    copy->files = files;
    std::erase_if(copy->sha256_sidecars, [&](const auto& file) { return !contains(files, file); });
    for (const auto& backend : backends) {
      if (!contains(listed, backend) || !used_backends.insert(backend).second)
        throw std::runtime_error("backend file set has an unknown or repeated backend: " + backend);
      variants.emplace(backend, copy);
    }
  }
  if (used_backends.size() != listed.size() || used_files.size() != precision.files.size())
    throw std::runtime_error("backend file sets must cover all listed backends and files");
  precision.backend_file_variants = std::move(variants);
}

// A voice can narrow a precision's platforms, including when loaded for a different platform.
void narrow_voice_platforms(std::vector<std::string>& platforms, std::vector<std::string> requested) {
  if (!platforms.empty())
    std::erase_if(requested, [&](const auto& platform) { return !contains(platforms, platform); });
  if (requested.empty()) throw std::runtime_error("voice pack platform restriction has no supported platforms");
  platforms = std::move(requested);
}

void add_voice_packs(const Model& model, Precision& precision, const json& entry) {
  const auto packs = entry.find("voice_packs");
  if (packs == entry.end()) return;
  const auto voices = model.params.find("voice");
  if (!packs->is_object() || voices == model.params.end() || voices->second.type != "enum")
    throw std::runtime_error("voice_packs needs an object and an enum voice parameter");
  const auto listed_backends = entry.at("backends").get<std::vector<std::string>>();
  const auto& listed_voices = precision.voices.empty() ? voices->second.values : precision.voices;
  std::map<std::string, std::shared_ptr<const Precision>, std::less<>> variants;
  for (const auto& [name, pack] : packs->items()) {
    if (name.empty() || name == "amy" || name == "default" || !contains(listed_voices, name) ||
        name.front() == '-' || name.front() == '_' ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") != name.npos)
      throw std::runtime_error("invalid alternate voice pack name: " + name);
    auto copy = std::make_shared<Precision>(precision);
    copy->voice = name;
    copy->voices = {name, "default"};
    copy->earlier.reset();  // the original converted pack can hold a different voice
    copy->files = pack.at("files").get<std::vector<std::string>>();
    if (copy->files.empty() || contains(copy->files, ""))
      throw std::runtime_error("voice pack needs files for " + name);
    std::erase_if(copy->sha256_sidecars, [&](const auto& file) { return !contains(copy->files, file); });
    const auto backends = pack.at("backends").get<std::vector<std::string>>();
    if (backends.empty() || !std::ranges::all_of(backends, [&](const auto& backend) {
          return contains(listed_backends, backend);
        }))
      throw std::runtime_error("voice pack backends must be a subset of the precision's backends for " + name);
    std::erase_if(copy->backends, [&](const auto& backend) { return !contains(backends, backend); });
    std::erase_if(copy->backend_platforms, [&](const auto& item) { return !contains(backends, item.first); });
    if (!contains(backends, "cpu")) copy->cpu_platforms.clear();
    if (const auto cpu = pack.find("cpu_platforms"); cpu != pack.end()) {
      if (!contains(backends, "cpu")) throw std::runtime_error("voice pack cpu_platforms needs the cpu backend");
      narrow_voice_platforms(copy->cpu_platforms, cpu->get<std::vector<std::string>>());
      if (!contains(copy->cpu_platforms, cpu_platform())) std::erase(copy->backends, std::string("cpu"));
    }
    if (const auto limits = pack.find("backend_platforms"); limits != pack.end()) {
      if (!limits->is_object()) throw std::runtime_error("voice pack backend_platforms must be an object");
      for (const auto& [backend, platforms] : limits->items()) {
        if (backend == "cpu" || !contains(backends, backend))
          throw std::runtime_error("voice pack backend_platforms needs a listed GPU backend");
        auto& supported = copy->backend_platforms[backend];
        narrow_voice_platforms(supported, platforms.get<std::vector<std::string>>());
        if (!contains(supported, cpu_platform())) std::erase(copy->backends, backend);
      }
    }
    copy->cpu_elsewhere = contains(backends, "cpu") && !contains(copy->backends, "cpu");
    copy->cpu_default = copy->cpu_default && contains(copy->backends, "cpu");
    std::erase_if(copy->default_on, [&](const auto& backend) { return !contains(copy->backends, backend); });
    if (const auto config = pack.find("server_config"); config != pack.end()) {
      if (!config->is_object()) throw std::runtime_error("voice pack server_config must be an object");
      copy->server_config.merge_patch(*config);
    }
    copy->server_config["default_voice"] = name;
    // The base pack's reservation is an estimate for other weights, even if it was measured for the base.
    if (copy->memory_gb > 0) copy->memory_gb_source = "estimate";
    for (auto& [backend, peak] : copy->memory_by_backend) peak.source = "estimate";
    variants.emplace(name, std::move(copy));
  }
  precision.voice_packs = std::move(variants);
}

// A setting's backends, without the platform names: "cuda-windows" stands in for "cuda" on Windows, as in server_config.
json backends_here(const json& patches) {
  const auto platform = std::string("-") + cpu_platform();
  auto here = json::object();
  for (const auto& [name, patch] : patches.items())
    if (name.ends_with(platform)) here[name.substr(0, name.size() - platform.size())] = patch;
    else if (name.find('-') == name.npos && !patches.contains(name + platform)) here[name] = patch;
  return here;
}

Model load_model(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open manifest");
  // Every command reads all manifests before it does anything: from one block of memory, not character by character.
  std::string text(std::filesystem::file_size(path), '\0');
  stream.read(text.data(), static_cast<std::streamsize>(text.size()));
  auto doc = json::parse(text);
  if (doc.value("schema", "") != "multimodal.model.v1")
    throw std::runtime_error("expected schema multimodal.model.v1");

  Model model;
  model.id = doc.at("id");
  if (model.id.empty() || path.stem() != model.id)
    throw std::runtime_error("manifest file name must match the model ID");
  model.name = doc.at("name");
  model.kind = doc.at("kind");
  model.runner = doc.at("runner");
  model.server_model = doc.at("server_model");
  model.route = doc.at("route");
  model.license = doc.at("license");
  model.license_url = doc.value("license_url", "");
  model.gated = doc.value("gated", false);
  model.source = doc.value("source", "hf");
  model.convert_command = host_python(doc.value("convert_command", ""));
  model.aliases = doc.at("aliases").get<std::vector<std::string>>();
  model.tasks = doc.at("tasks").get<std::vector<std::string>>();
  model.inputs = doc.at("inputs");
  model.outputs = doc.at("outputs");
  model.features = doc.at("features");
  model.text_tags = doc.value("text_tags", std::vector<std::string>{});
  if (!model.inputs.is_object() || !model.outputs.is_object() || !model.features.is_object() ||
      !doc.at("params").is_object() || !doc.at("precisions").is_object())
    throw std::runtime_error("inputs, outputs, features, params and precisions must be objects");

  for (auto& [name, entry] : doc.at("params").items()) {
    if (entry.contains("$backend")) entry["$backend"] = backends_here(entry.at("$backend"));
    Param param;
    param.name = name;
    param.type = entry.at("type");
    param.flag = entry.value("flag", "");
    param.server = entry.value("server", name);
    param.def = entry.value("default", json{});
    const auto by_backend = entry.value("$backend", json::object());
    for (const auto& [backend, patch] : by_backend.items()) {
      if (patch.contains("default")) param.backend_def[backend] = patch.at("default");
      if (patch.contains("min") || patch.contains("max") || patch.contains("above") || patch.contains("status") || patch.contains("values"))
        param.backend_limits[backend] = patch;
    }
    param.engine_limits = entry.value("engine", json::object());
    if (entry.contains("min")) param.min = entry.at("min").get<double>();
    if (entry.contains("max")) param.max = entry.at("max").get<double>();
    if (entry.contains("step")) param.step = entry.at("step").get<double>();
    param.values = entry.value("values", std::vector<std::string>{});
    param.status = entry.value("status", "");
    param.load = entry.value("load", false);
    model.params.emplace(name, std::move(param));
  }
  std::vector<std::string> own_cpu_default;  // platforms that already have a cpu_default_platforms precision
  const auto extra_files_of = [&](const json& owner) {
    std::vector<Extra> result;
    const auto extras = owner.value("extra_files", json::object());  // items() does not keep a temporary alive
    for (const auto& [file, when] : extras.items()) {
      if (!when.is_object() || when.size() != 1 || !model.params.contains(when.begin().key()) ||
          (when.begin().value().is_array() && when.begin().value().empty()))
        throw std::runtime_error("extra_files needs one param and its value for " + file);
      result.push_back({file, when.begin().key(), when.begin().value()});
    }
    return result;
  };
  for (const auto& [tag, entry] : doc.at("precisions").items()) {
    Precision precision;
    precision.tag = tag;
    precision.runner = entry.value("runner", model.runner);
    precision.stream = entry.value("stream", model.outputs.value("stream", false));
    if (entry.contains("voices")) {
      precision.voices = entry.at("voices").get<std::vector<std::string>>();
      const auto voice = model.params.find("voice");
      if (voice == model.params.end() || voice->second.type != "enum" || precision.voices.empty() ||
          (!voice->second.def.is_null() && !contains(precision.voices, voice->second.def.get<std::string>())))
        throw std::runtime_error(tag + " voices must list the presets including the default voice");
    }
    precision.backends = entry.at("backends").get<std::vector<std::string>>();
    precision.default_on = entry.at("default_on").get<std::vector<std::string>>();
    precision.cpu_platforms = entry.value("cpu_platforms", std::vector<std::string>{});
    if (!precision.cpu_platforms.empty()) {
      if (!contains(precision.backends, "cpu")) throw std::runtime_error(tag + " cpu_platforms needs the cpu backend");
      if (!contains(precision.cpu_platforms, cpu_platform())) {
        precision.cpu_elsewhere = true;
        std::erase(precision.backends, std::string("cpu"));
        std::erase(precision.default_on, std::string("cpu"));
      }
    }
    // Platforms where this precision is the CPU default, because the general one does not fit there.
    for (const auto& name : entry.value("cpu_default_platforms", std::vector<std::string>{})) {
      if ((!contains(precision.backends, "cpu") && !precision.cpu_elsewhere) ||
          (!precision.cpu_platforms.empty() && !contains(precision.cpu_platforms, name)))
        throw std::runtime_error(tag + " cpu_default_platforms needs the cpu backend on " + name);
      if (contains(own_cpu_default, name)) throw std::runtime_error(tag + " is a second CPU default on " + name);
      own_cpu_default.push_back(name);
      if (name == cpu_platform()) precision.cpu_default = true;
    }
    precision.files = entry.at("files").get<std::vector<std::string>>();
    precision.extras = extra_files_of(entry);
    for (auto& extra : precision.extras) extra.precision = tag;
    precision.memory_gb = entry.value("memory_gb", 0.0);
    precision.memory_gb_source = entry.value("memory_gb_source", "");
    const auto memory_peak = [](const json& peak) {
      return MemoryPeak{peak.at("memory_gb").get<double>(), peak.at("memory_gb_source").get<std::string>(),
                        peak.value("memory_gb_scope", ""), peak.value("minimum_gb", 0.0),
                        peak.value("minimum_gb_linux_only", false)};
    };
    if (const auto peaks = entry.find("memory_by_backend"); peaks != entry.end()) {
      for (const auto& [backend, peak] : peaks->items())
        if (!backend.ends_with("-windows")) precision.memory_by_backend.emplace(backend, memory_peak(peak));
      // "cuda-windows": a Windows runner with other settings ("cuda-windows" in server_config) uses other memory.
      if (std::string_view(cpu_platform()) == "windows")
        for (const auto& [backend, peak] : peaks->items())
          if (backend.ends_with("-windows"))
            precision.memory_by_backend.insert_or_assign(backend.substr(0, backend.size() - 8), memory_peak(peak));
    }
    if (const auto peaks = entry.find("cpu_memory_by_platform"); peaks != entry.end() && contains(precision.backends, "cpu")) {
      if (const auto peak = peaks->find(cpu_platform()); peak != peaks->end())
        precision.memory_by_backend.insert_or_assign("cpu", memory_peak(*peak));
    }
    if (const auto peaks = entry.find("cuda_memory_by_platform"); peaks != entry.end()) {
      if (const auto peak = peaks->find(cpu_platform()); peak != peaks->end())
        precision.memory_by_backend.insert_or_assign("cuda", memory_peak(*peak));
    }
    precision.cpu_if_gpu_memory_short =
        contains(entry.value("cpu_if_gpu_memory_short", std::vector<std::string>{}), cpu_platform());
    precision.server_config = entry.value("server_config", json::object());
    if (!precision.server_config.is_object())
      throw std::runtime_error(tag + " server_config must be an object");
    precision.source = entry.value("source", model.source);
    precision.convert_command = host_python(entry.value("convert_command", model.convert_command));
    if (precision.source == "convert" && precision.convert_command.empty())
      throw std::runtime_error(tag + " requires a conversion command");
    precision.runner_env = entry.value("runner_env", json::object());
    precision.sha256_sidecars = entry.value("sha256_sidecars", std::vector<std::string>{});
    const auto cuda_floor = [&](const json& capability) {
      if (!contains(precision.backends, "cuda") || !capability.is_array() || capability.size() != 2 ||
          !capability[0].is_number_integer() || !capability[1].is_number_integer() ||
          capability[0].get<int>() < 1 || capability[1].get<int>() < 0) {
        throw std::runtime_error("cuda_min_compute_capability must be [major, minor] for a CUDA precision");
      }
      return capability.get<std::pair<int, int>>();
    };
    if (const auto capability = entry.find("cuda_min_compute_capability"); capability != entry.end())
      precision.cuda_min_compute_capability = cuda_floor(*capability);
    if (const auto* field = "cuda_min_compute_capability_by_platform"; entry.contains(field)) {
      const auto& capabilities = entry.at(field);
      const auto platforms = entry.find("backend_platforms");
      if (!capabilities.is_object() || capabilities.empty() || platforms == entry.end() ||
          !platforms->is_object() || !platforms->contains("cuda") || !platforms->at("cuda").is_array())
        throw std::runtime_error(std::string(field) + " requires backend_platforms.cuda and its platform floors");
      const auto names = platforms->at("cuda").get<std::vector<std::string>>();
      if (capabilities.size() != names.size())
        throw std::runtime_error(std::string(field) + " must cover every listed CUDA platform");
      for (const auto& platform : names) {
        if (!capabilities.contains(platform))
          throw std::runtime_error(std::string(field) + " is missing " + platform);
        if (!precision.cuda_min_compute_capability_by_platform.emplace(platform, cuda_floor(capabilities.at(platform))).second)
          throw std::runtime_error(std::string(field) + " has a duplicate CUDA platform " + platform);
      }
      if (const auto it = precision.cuda_min_compute_capability_by_platform.find(cpu_platform());
          it != precision.cuda_min_compute_capability_by_platform.end())
        precision.cuda_min_compute_capability = it->second;
    }
    if (const auto* field = "cuda_default_max_compute_capability_by_platform"; entry.contains(field)) {
      const auto& capabilities = entry.at(field);
      if (!capabilities.is_object() || capabilities.empty())
        throw std::runtime_error(std::string(field) + " must map platforms to [major, minor]");
      for (const auto& [platform, capability] : capabilities.items()) {
        const auto newest = cuda_floor(capability);
        if (platform == cpu_platform()) precision.cuda_default_max_compute_capability = newest;
      }
    }
    if (entry.contains("rocm_gfx")) {
      precision.rocm_gfx = entry.at("rocm_gfx").get<std::vector<std::string>>();
      const auto valid = [](const std::string& gfx) {
        return gfx.starts_with("gfx") && gfx.size() > 3 &&
               gfx.find_first_not_of("0123456789abcdef", 3) == std::string::npos;
      };
      if (!contains(precision.backends, "rocm") || precision.rocm_gfx.empty() ||
          !std::all_of(precision.rocm_gfx.begin(), precision.rocm_gfx.end(), valid)) {
        throw std::runtime_error("rocm_gfx must contain gfx targets for a ROCm precision");
      }
    }
    // GPU backends whose runner ships only in some packages, such as CUDA on Linux but not Windows.
    if (const auto limits = entry.find("backend_platforms"); limits != entry.end()) {
      if (!limits->is_object() || limits->empty())
        throw std::runtime_error(tag + " backend_platforms must map GPU backends to platforms");
      for (const auto& [backend, platforms] : limits->items()) {
        if (backend == "cpu" || !contains(precision.backends, backend) || !platforms.is_array() || platforms.empty())
          throw std::runtime_error(tag + " backend_platforms needs a listed GPU backend and its platforms");
        auto names = platforms.get<std::vector<std::string>>();
        if (!contains(names, cpu_platform())) {
          std::erase(precision.backends, backend);
          std::erase(precision.default_on, backend);
        }
        precision.backend_platforms.emplace(backend, std::move(names));
      }
    }
    if (const auto patch = entry.find("converted_config"); patch != entry.end()) {
      auto earlier = std::make_shared<Precision>(precision);
      earlier->source = "convert";
      earlier->files.clear();
      earlier->server_config.merge_patch(*patch);
      precision.earlier = std::move(earlier);
    }
    add_voice_packs(model, precision, entry);
    if (entry.contains("backend_file_sets") && !doc.value("text_encoders", json::object()).empty())
      throw std::runtime_error("backend_file_sets cannot combine with text encoders");
    add_backend_file_sets(precision, entry);
    model.precisions.emplace(tag, std::move(precision));
  }
  add_text_encoders(model, doc.value("text_encoders", json::object()));
  model.extras = extra_files_of(doc);
  model.manifest = std::move(doc);
  return model;
}

std::string target_cpu_platform;
unsigned target_cpus = 0;
unsigned target_quota = 0;
unsigned target_cores = 0;

unsigned available_cpus() {
  if (target_cpus) return target_cpus;
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return std::max(1, CPU_COUNT(&set));
#endif
  const auto logical = std::thread::hardware_concurrency();
  return logical ? logical : 4;
}

unsigned within_quota(unsigned cpus) {
  if (!target_cpus) return vc::platform::cpus_within_quota(cpus);
  return target_quota ? std::min(cpus, target_quota) : cpus;
}

// Physical cores among the CPUs this process may use. Dense matrix kernels gain nothing from the second hardware thread
// of a core, and AMX tiles lose time when both threads share the tile unit.
unsigned available_cores() {
  if (target_cpus && target_cores) return target_cores;
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (!target_cpus && sched_getaffinity(0, sizeof(set), &set) == 0) {
    std::set<std::string> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &set)) continue;
      std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
      std::string siblings;
      if (!std::getline(file, siblings)) return available_cpus();  // no topology: every CPU counts
      cores.insert(std::move(siblings));
    }
    if (!cores.empty()) return unsigned(cores.size());
  }
#endif
  return available_cpus();
}

#ifdef _WIN32
// Physical cores of the machine; 0 when Windows does not say. available_cores() counts logical CPUs there.
unsigned windows_cores() {
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
  std::vector<char> buffer(bytes);
  const auto at = [&](DWORD offset) {
    return reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
  };
  if (!bytes || !GetLogicalProcessorInformationEx(RelationProcessorCore, at(0), &bytes)) return 0;
  unsigned cores = 0;
  for (DWORD offset = 0; offset < bytes; offset += at(offset)->Size) ++cores;
  return cores;
}
#endif

unsigned cpu_limit(std::string_view limit) {
#if defined(__ANDROID__)
  // Phones have no SMT, so the desktop "half" limits (one thread per physical core) become the performance cores.
  const unsigned phone = android_performance_cores(available_cpus());
  if (limit == "quota" || limit == "half-quota" || limit == "cores") return std::min(phone, 128u);
  if (limit == "half-hardware-16") return std::min(phone, 16u);
#endif
  // "physical:N": "cores:N" that also counts physical cores on Windows, where "cores" counts logical CPUs. Only Drama
  // asks for it, so a model that asks for "cores:N" keeps its thread count.
  if (limit.starts_with("physical:")) {
    unsigned cores = cpu_limit("cores");
#ifdef _WIN32
    if (const auto physical = windows_cores(); physical && !target_cpus) cores = std::min(cores, physical);
#endif
    return std::min(cores, cpu_limit(limit.substr(9)));
  }
  if (limit == "half-hardware-16") {
    const auto logical = target_cpus ? target_cpus : std::thread::hardware_concurrency();
    return within_quota(std::clamp(logical / 2, 1u, 16u));
  }
  // "within:16": 16 threads, also on a smaller computer, unless a CPU set or quota allows fewer.
  if (limit.starts_with("within:")) {
    const int count = std::stoi(std::string(limit.substr(7)));
    if (!target_cpus) return unsigned(vc::platform::within_cpu_limit(count));
    return target_quota ? std::min(unsigned(count), target_quota) : unsigned(count);
  }
  // "cores:8": one thread for each physical core, at most 8.
  if (limit.starts_with("cores:")) return std::min(cpu_limit("cores"), cpu_limit(limit.substr(6)));
  // "quota:4": one thread for each physical core, within a container's CPU quota, at most 4. Keep the two threads these
  // runners start with when two CPUs can run them (a 2-core machine, or a quota of less than two CPUs).
  if (limit.starts_with("quota:"))  // the two and the N are not cut by the quota, which "cores" already is
    return std::min(std::max(cpu_limit("cores"), std::min(2u, available_cpus())),
                    unsigned(std::stoul(std::string(limit.substr(6)))));
  unsigned cpus = available_cpus();
  // Runners accept at most 128 threads (the sherpa plugin rejects more), and no model here scales past that.
  constexpr unsigned max_threads = 128;
  if (limit == "cores") return std::min(max_threads, within_quota(available_cores()));
  if (limit == "quota") return std::min(max_threads, within_quota(cpus));
  if (limit == "half-quota") return std::min(max_threads, within_quota(std::max(1u, cpus / 2)));
  // "burst:8": as "8", but a CPU quota does not cut it. For an engine whose threads finish within one time slice: the
  // quota does not hold them back, and fewer of them were slower (Kokoro, 1.32 s for 1.17 s under a quota of 4).
  const bool burst = limit.starts_with("burst:");
  const auto number = limit.substr(burst ? 6 : 0);
  unsigned maximum;
  const auto end = number.data() + number.size();
  const auto [tail, error] = std::from_chars(number.data(), end, maximum);
  if (error != std::errc{} || tail != end || maximum == 0)
    throw std::runtime_error("invalid CPU limit in catalog: " + std::string(limit));
#if defined(__ANDROID__)
  cpus = phone;
#endif
  return std::min(burst ? cpus : within_quota(cpus), maximum);
}

// The catalog names a Python environment's interpreter bin/python. uv and venv put it at Scripts/python.exe on
// Windows, so use that file when bin/python is not there and Scripts/python.exe is.
std::filesystem::path venv_python(const std::filesystem::path& path) {
  std::error_code error;
  if (path.filename() != "python" || path.parent_path().filename() != "bin" || std::filesystem::exists(path, error))
    return path;
  const auto windows = path.parent_path().parent_path() / "Scripts" / "python.exe";
  return std::filesystem::exists(windows, error) ? windows : path;
}

void resolve_config(json& value, const std::filesystem::path& files_dir) {
  if (value.is_object() || value.is_array()) {
    for (auto& item : value) resolve_config(item, files_dir);
  } else if (value.is_string()) {
    const auto& text = value.get_ref<const std::string&>();
    const std::string_view token = text;
    if (token.starts_with("$file:") || token.starts_with("$dir:")) {
      const bool parent = token.starts_with("$dir:");
      const auto path = files_dir / std::filesystem::path(token.substr(parent ? 5 : 6));
      value = parent ? path.parent_path().string() : venv_python(path.lexically_normal()).string();
    } else if (token.starts_with("$cpu_limit:")) {
      value = cpu_limit(token.substr(11));
    }
  }
}

void apply_patch(json& config, const json& patches, std::string_view key) {
  if (const auto patch = patches.find(std::string(key)); patch != patches.end())
    config.merge_patch(*patch);
}

// The "$backend" patch for the backend, or "<backend>-<platform>" in its place where the runner there takes other settings.
void apply_backend_patch(json& config, const json& patches, std::string_view backend) {
  const auto own = std::string(backend) + '-' + cpu_platform();
  apply_patch(config, patches, patches.contains(own) ? std::string_view(own) : backend);
}

std::string& cpu_platform_override() {
  static std::string platform;
  return platform;
}

bool& sme2_override() {
  static bool present = false;
  return present;
}

// Apple's matrix unit, in M4 and later chips.
bool has_sme2() {
  if (!cpu_platform_override().empty()) return sme2_override();
#if defined(__APPLE__)
  int value = 0;
  std::size_t size = sizeof value;
  return sysctlbyname("hw.optional.arm.FEAT_SME2", &value, &size, nullptr, 0) == 0 && value != 0;
#else
  return false;
#endif
}

// The platform of the package this CLI ships in. Phones get their own names, so a runner built for desktop Arm
// (linux-arm64, darwin-arm64) is not offered on Android or iOS. $cpu_platform patches fall back to "other".
const char* cpu_platform() {
  // --device iphone targets the phone (ios-arm64) from the computer; tests override the platform by name.
  if (!target_cpu_platform.empty()) return target_cpu_platform.c_str();
  if (!cpu_platform_override().empty()) return cpu_platform_override().c_str();
#if defined(__ANDROID__) && defined(__aarch64__)
  return "android-arm64";
#elif defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
  return "linux-x86_64";
#elif defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  return "linux-arm64";
#elif defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_IPHONE
  return "ios-arm64";
#elif defined(__APPLE__) && defined(__aarch64__)
  return "darwin-arm64";
#elif defined(_WIN32)
  return "windows";
#else
  return "other";
#endif
}

void patch_cpu_platform(json& config, const json& patches) {
#if defined(__linux__)
  if (target_cpu_platform.empty()) apply_patch(config, patches, "linux");
#endif
  const auto* platform = cpu_platform();
  apply_patch(config, patches, patches.contains(platform) ? platform : "other");
  // On top, for a Mac whose chip has SME2: what was measured there and does not hold without it.
  if (std::string_view(platform) == "darwin-arm64" && has_sme2()) apply_patch(config, patches, "darwin-arm64-sme2");
}

std::optional<int> dimension(std::string_view text) {
  if (text.empty()) return {};
  int value;
  const auto end = text.data() + text.size();
  const auto [tail, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || tail != end || value <= 0) return {};
  return value;
}

std::string numeric_error(const Param& param, double value) {
  if (!std::isfinite(value)) return "must be finite";
  if (param.above && value <= *param.above) return "must be above " + number(*param.above);
  if (param.min && param.max && *param.min == *param.max && value != *param.min) return "must be " + number(*param.min);
  if (param.min && param.max && (value < *param.min || value > *param.max))
    return "is out of range (" + number(*param.min) + "-" + number(*param.max) + ")";
  if (param.min && value < *param.min) return "must be at least " + number(*param.min);
  if (param.max && value > *param.max) return "must be at most " + number(*param.max);
  if (param.step && std::fmod(value - param.min.value_or(0), *param.step) != 0)
    return "must increase by " + number(*param.step) + " from " + number(param.min.value_or(0));
  return {};
}

// The three names nearest to a mistyped one: those that start with it, then the fewest edits, ignoring case.
std::string lower(std::string text) {
  for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

std::vector<std::string> closest_names(const std::vector<std::string>& names, const std::string& wanted) {
  const auto typed = lower(wanted);
  std::vector<std::pair<std::size_t, std::string>> scored;
  for (const auto& name : names) {
    const auto known = lower(name);
    std::vector<std::size_t> row(known.size() + 1);
    for (std::size_t j = 0; j < row.size(); ++j) row[j] = j;
    for (std::size_t i = 1; i <= typed.size(); ++i) {
      auto diagonal = row[0];
      row[0] = i;
      for (std::size_t j = 1; j < row.size(); ++j) {
        const auto above = row[j];
        row[j] = std::min({above + 1, row[j - 1] + 1, diagonal + (typed[i - 1] != known[j - 1])});
        diagonal = above;
      }
    }
    scored.emplace_back(typed.size() > 2 && known.starts_with(typed) ? 0 : row.back(), name);
  }
  std::ranges::stable_sort(scored, {}, [](const auto& entry) { return entry.first; });
  std::vector<std::string> best;
  for (std::size_t i = 0; i < scored.size() && i < 3; ++i) best.push_back(scored[i].second);
  return best;
}

std::string validate_param(const Model& model, const Param& param, const json& value, const Precision* precision) {
  if (param.status == "planned" || param.status == "future")
    return "--set " + param.name + " is " + param.status + " for " + model.id;
  if (param.status == "unsupported") return "--set " + param.name + " is unsupported for " + model.id;
  const auto used = "--set " + param.name + "=" +
      (value.is_string() ? value.get<std::string>() : value.dump());
  const auto model_name = " for " + model.id;
  const auto& type = param.type;
  const bool integer = type == "int" || type == "integer";
  if (integer || type == "float" || type == "number") {
    if (!(integer ? value.is_number_integer() : value.is_number()))
      return used + (integer ? " must be an integer" : " must be a number") + model_name;
    if (integer && value.is_number_unsigned() && value.get<std::uint64_t>() > INT64_MAX)
      return "--set " + param.name + " exceeds the supported integer range" + model_name;
    const auto error = numeric_error(param, value.get<double>());
    return error.empty() ? "" : used + " " + error + model_name;
  }
  if (type == "bool" || type == "boolean")
    return value.is_boolean() ? "" : used + " must be true or false" + model_name;
  if (type == "array") {
    if (!value.is_array()) return "--set " + param.name + " must be a JSON array" + model_name;
    if (!param.values.empty()) {
      for (const auto& item : value) {
        if (!item.is_string() || !contains(param.values, item.get_ref<const std::string&>()))
          return "--set " + param.name + " accepts only these values: " + join(param.values);
      }
    }
    return {};
  }
  if (!value.is_string()) return "--set " + param.name + " must be text" + model_name;
  const auto& text = value.get_ref<const std::string&>();
  if (type == "enum") {
    const auto& values = param.name == "voice" && precision && !precision->voices.empty() ? precision->voices : param.values;
    // A model is named as everywhere else, so its precision can follow. The model checks that when it runs.
    if (!contains(values, param.name == "diarizer" ? text.substr(0, text.find(':')) : text)) {
      const auto refused = (param.flag.empty() ? used : param.flag + " " + text) + " is unsupported" + model_name;
      if (param.name == "voice") {
        for (const auto& [tag, other] : model.precisions)
          if (contains(other.voices, text)) return refused + ". The " + tag + " precision has it";
        // A long list hides the one that was meant.
        if (values.size() > 12)
          return refused + ". Closest of " + std::to_string(values.size()) + " voices: " + join(closest_names(values, text));
      }
      return refused + ". Valid values: " + join(values);
    }
  }
  if (model.id == "kokoro" && param.name == "voice" && !param.values.empty()) {
    // Kokoro also accepts weighted blends such as af_heart(2)+af_bella.
    std::string_view voices = text;
    const bool blend = voices.find_first_of("+(") != voices.npos;
    for (;;) {
      const auto plus = voices.find('+');
      auto name = voices.substr(0, plus);
      if (blend) {
        name = name.substr(0, name.find('('));
        const auto first = name.find_first_not_of(' ');
        name = first == name.npos ? std::string_view{} : name.substr(first, name.find_last_not_of(' ') - first + 1);
      }
      if (!contains(param.values, name) && (blend || !vc::kokoro_openai_voice(name)))
        return "unknown voice '" + std::string(name) + "'" + model_name;
      if (plus == voices.npos) break;
      voices.remove_prefix(plus + 1);
    }
  }
  if (type == "size" && !contains(param.values, text)) {
    const auto separator = text.find('x');
    if (separator == std::string::npos) return used + " must be WIDTHxHEIGHT" + model_name;
    const auto width = dimension(std::string_view(text).substr(0, separator));
    const auto height = dimension(std::string_view(text).substr(separator + 1));
    if (!width || !height) return used + " must be WIDTHxHEIGHT" + model_name;
    if (const auto error = numeric_error(param, *width); !error.empty())
      return used + " width " + error + model_name;
    if (const auto error = numeric_error(param, *height); !error.empty())
      return used + " height " + error + model_name;
  }
  return {};
}

std::string validate_input_file(const json& value, const std::string& role,
                                const std::vector<std::string>& types) {
  std::string name;
  if (value.is_object()) {
    const auto filename = value.find("filename");
    if (filename == value.end() || !filename->is_string())
      return "input '" + role + "' needs a filename";
    name = filename->get<std::string>();
  } else if (value.is_string() && !value.get_ref<const std::string&>().empty()) {
    const auto& input = value.get_ref<const std::string&>();
    // API inputs can be inline text, URLs or base64. Only inspect explicit local paths.
    std::error_code error;
    if (input.size() < 4096 && std::filesystem::is_regular_file(std::filesystem::path(input), error))
      name = input;
  } else {
    return "input '" + role + "' must be nonempty text or a file";
  }
  if (name.empty() || types.empty()) return {};
  auto extension = std::filesystem::path(name).extension().string();
  if (!extension.empty()) extension.erase(0, 1);
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (!contains(types, extension))
    return "input '" + role + "' needs one of these file types: " + join(types);
  return {};
}

void table(std::ostringstream& out, const std::vector<std::vector<std::string>>& rows) {
  std::vector<std::size_t> widths(rows.front().size());
  for (const auto& row : rows)
    for (std::size_t i = 0; i < row.size(); ++i)
      widths[i] = std::max(widths[i], row[i].size());
  out << std::left;
  for (const auto& row : rows) {
    for (std::size_t i = 0; i + 1 < row.size(); ++i)
      out << std::setw(static_cast<int>(widths[i])) << row[i] << "  ";
    out << row.back() << '\n';
  }
}

} // namespace

Catalog Catalog::load(const std::filesystem::path& dir) {
  Catalog catalog;
  for (const auto& file : std::filesystem::directory_iterator(dir)) {
    if (file.path().extension() != ".json" || !file.is_regular_file()) continue;
    try {
      auto model = load_model(file.path());
      const auto id = model.id;
      if (!catalog.models_.emplace(id, std::move(model)).second)
        throw std::runtime_error("duplicate model ID '" + id + "'");
    } catch (const std::exception& error) {
      throw std::runtime_error(file.path().string() + ": " + error.what());
    }
  }
  for (const auto& [id, model] : catalog.models_) {
    const auto add = [&](const std::string& alias, const std::string& tag) {
      if (alias.empty() || catalog.models_.contains(alias) || !catalog.aliases_.emplace(alias, std::pair(id, tag)).second)
        throw std::runtime_error("duplicate or empty alias '" + alias + "' for " + id);
    };
    for (const auto& alias : model.aliases) add(alias, "");
    for (const auto& [tag, entry] : model.manifest.at("precisions").items())
      for (const auto& alias : entry.value("aliases", std::vector<std::string>{})) add(alias, tag);
  }
  return catalog;
}

const Model* Catalog::find(std::string_view id_or_alias) const {
  if (const auto alias = aliases_.find(id_or_alias); alias != aliases_.end())
    id_or_alias = alias->second.first;
  const auto model = models_.find(id_or_alias);
  return model == models_.end() ? nullptr : &model->second;
}

std::string_view Catalog::alias_precision(std::string_view alias) const {
  const auto found = aliases_.find(alias);
  return found == aliases_.end() ? std::string_view{} : std::string_view(found->second.second);
}

std::vector<const Model*> Catalog::all() const {
  std::vector<const Model*> result;
  result.reserve(models_.size());
  for (const auto& [id, model] : models_) result.push_back(&model);
  return result;
}

void set_target_platform(std::string_view cpu_platform, unsigned cpus, unsigned quota, unsigned cores) {
  target_cpu_platform = cpu_platform;
  target_cpus = cpus;
  target_quota = quota;
  target_cores = cores;
}

const Precision* with_text_encoder(const Precision& precision, std::string_view name) {
  if (name.empty() || name == precision.default_encoder) return &precision;
  const auto found = precision.other_encoders.find(name);
  return found == precision.other_encoders.end() ? nullptr : found->second.get();
}

const Precision* with_voice(const Precision& precision, std::string_view name) {
  const auto voice = lower(std::string(name));
  if (voice.empty() || voice == precision.voice) return &precision;
  if (precision.voice.empty() && (voice == "amy" || voice == "default")) return &precision;
  const auto found = precision.voice_packs.find(voice);
  return found == precision.voice_packs.end() ? nullptr : found->second.get();
}

const Precision* with_backend_files(const Precision& precision, std::string_view backend) {
  if (!precision.backend_file_set.empty())
    return contains(precision.backends, backend) ? &precision : nullptr;
  if (precision.backend_file_variants.empty()) return &precision;
  const auto found = precision.backend_file_variants.find(backend);
  return found == precision.backend_file_variants.end() || !contains(found->second->backends, backend)
      ? nullptr : found->second.get();
}

std::string Extra::setting() const {
  const auto& first = value.is_array() ? value.front() : value;
  return param + "=" + (first.is_string() ? first.get<std::string>() : first.dump());
}

std::vector<Extra> extra_files(const Model& model, const Precision& precision, const json& params) {
  std::vector<Extra> wanted;
  for (const auto* extras : {&model.extras, &precision.extras})
    for (const auto& extra : *extras) {
      if (!params.is_null()) {
        const auto given = params.find(extra.param);
        if (given == params.end()) continue;
        if (extra.value.is_array() ? std::ranges::find(extra.value, *given) == extra.value.end() : *given != extra.value)
          continue;
      }
      wanted.push_back(extra);
    }
  return wanted;
}

bool phone_precision_cached(const Precision& precision, const std::set<std::string>& files) {
  return phone_files_cached(precision, files) || std::ranges::any_of(precision.other_encoders, [&](const auto& other) {
    return phone_files_cached(*other.second, files);
  });
}

std::vector<std::string> unshared_phone_files(const Catalog& catalog, const Model& model, const Precision& precision,
                                             const std::set<std::string>& files) {
  std::set<std::string> removable;
  const auto collect = [&](const std::string& file) {
    if (files.contains(file)) removable.insert(file);
  };
  const auto collect_pack = [&](const Precision& pack) {
    for (const auto& file : pack.files) collect(file);
    for (const auto& extra : pack.extras) collect(extra.file);
  };
  collect_pack(precision);
  for (const auto& [name, other] : precision.other_encoders) collect_pack(*other);
  for (const auto& extra : model.extras) collect(extra.file);

  // One complete pack is enough to keep its files, even if that precision's default encoder is absent, and with it the
  // files that only some settings need.
  const auto protect = [&](const Model& owner, const Precision& pack) {
    if (!phone_files_cached(pack, files)) return;
    for (const auto& file : pack.files) removable.erase(file);
    for (const auto* extras : {&owner.extras, &pack.extras})
      for (const auto& extra : *extras) removable.erase(extra.file);
  };
  for (const auto* other : catalog.all()) {
    for (const auto& [tag, pack] : other->precisions) {
      if (other == &model && tag == precision.tag) continue;
      protect(*other, pack);
      for (const auto& [name, variant] : pack.other_encoders) protect(*other, *variant);
      for (const auto& [backend, variant] : pack.backend_file_variants) protect(*other, *variant);
    }
  }
  return {removable.begin(), removable.end()};
}

std::uint64_t cgroup_ram(std::uint64_t bytes, const std::filesystem::path& system_root) {
  const auto v2_root = system_root / "sys/fs/cgroup";
  const auto v1_root = v2_root / "memory";
  const auto read_limit = [&](const std::filesystem::path& file, bool v2) {
    std::ifstream input(file);
    std::string value, trailing;
    if (!(input >> value) || input >> trailing) return;
    std::uint64_t limit = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, limit);
    if (parsed.ec != std::errc{} || parsed.ptr != end || limit == 0) return;
    // v1 reports the unlimited value as LONG_MAX rounded down to a page on 64-bit kernels.
    constexpr auto unlimited = std::uint64_t{std::numeric_limits<std::int64_t>::max()} - 65535;
    if (!v2 && limit >= unlimited) return;
    bytes = bytes ? std::min(bytes, limit) : limit;
  };

  // In a container the visible mount root can itself be the constrained group.
  read_limit(v2_root / "memory.max", true);
  read_limit(v1_root / "memory.limit_in_bytes", false);
  std::ifstream groups(system_root / "proc/self/cgroup");
  std::string line;
  while (std::getline(groups, line)) {
    const auto controllers = line.find(':') + 1, group = line.find(':', controllers) + 1;
    if (!controllers || !group) continue;
    const bool v2 = group == controllers + 1;
    if (v2 ? line.substr(0, group) != "0::" :
             ("," + line.substr(controllers, group - controllers - 1) + ",").find(",memory,") == std::string::npos)
      continue;
    if (group >= line.size() || line[group] != '/') continue;
    const std::filesystem::path member(line.substr(group + 1));
    if (member.has_root_path() || std::find(member.begin(), member.end(), "..") != member.end()) continue;
    const auto& top = v2 ? v2_root : v1_root;
    const auto* file = v2 ? "memory.max" : "memory.limit_in_bytes";
    for (auto path = member; !path.empty(); path = path.parent_path())
      read_limit(top / path / file, v2);
  }
  return bytes;
}

std::string unknown_tags(const Model& model, std::string_view text) {
  std::vector<std::string> unknown;
  if (model.text_tags.empty()) return {};
  const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
  const auto lower = [](std::string value) {
    for (auto& c : value) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return value;
  };
  for (std::size_t at = text.find_first_of("[<"); at != text.npos; at = text.find_first_of("[<", at + 1)) {
    const bool square = text[at] == '[';
    auto end = at + 1;
    // A tag starts with a letter: not "[3]", "[pause:2s]" or "a < b".
    while (end < text.size() && (letter(text[end]) || (square && end > at + 1 && (text[end] == ' ' || text[end] == '-')))) ++end;
    if (end == at + 1 || end == text.size() || text[end] != (square ? ']' : '>')) continue;
    const std::string tag(text.substr(at, end + 1 - at));
    if (!contains(model.text_tags, lower(tag)) && !contains(unknown, tag)) unknown.push_back(tag);
  }
  if (unknown.empty()) return {};
  return model.name + " has no tag " + join(unknown) + " and may read it aloud. Its tags: " + join(model.text_tags, " ");
}

std::string default_precision(const Model& model, std::string_view backend) {
  std::string general;
  for (const auto& [tag, precision] : model.precisions) {
    if (backend == "cpu" && precision.cpu_default) return tag;
    if (!contains(precision.backends, backend) || !contains(precision.default_on, backend)) continue;
    // A default limited to some platforms replaces the general default where it ships.
    if (precision.backend_platforms.contains(backend)) return tag;
    if (general.empty()) general = tag;
  }
  return general;
}

double memory_gb(const Precision& precision, std::string_view backend) {
  const auto peak = precision.memory_by_backend.find(backend);
  return peak == precision.memory_by_backend.end() ? precision.memory_gb : peak->second.gb;
}

double minimum_memory_gb(const Precision& precision, std::string_view backend) {
  const auto peak = precision.memory_by_backend.find(backend);
  if (peak == precision.memory_by_backend.end() || peak->second.minimum_gb <= 0 ||
      (peak->second.minimum_gb_linux_only && gpu_memory_pages()))
    return memory_gb(precision, backend);
  return peak->second.minimum_gb;
}

double default_max_memory_gib(std::uint64_t ram, double cards_gib) {
  const double most = 24 / gib_in_gb;
  const double have = std::max(static_cast<double>(ram) / (std::uint64_t{1} << 30), cards_gib);
  return ram > 0 ? std::min(most, have) : most;
}

std::uint64_t metal_memory(std::uint64_t ram, std::uint64_t limit_mb) {
  if (limit_mb > 0) return std::min(ram, limit_mb << 20);
  return ram > (std::uint64_t{32} << 30) ? ram / 4 * 3 : ram / 3 * 2;
}

std::string format_memory_gb(double gib) {
  const double gb = gib * gib_in_gb;
  std::ostringstream out;
  if (gb >= 0.001 && gb < 1e6) {
    const double step = std::pow(10.0, std::floor(std::log10(gb)) - 1);
    const double rounded = std::round(gb / step) * step;
    const int decimals = std::max(0, 1 - static_cast<int>(std::floor(std::log10(rounded))));
    out << std::fixed << std::setprecision(decimals) << rounded;
  } else {
    out << std::setprecision(2) << gb;
  }
  return out.str() + " GB";
}

bool needs_conversion(const Model& model, const Precision& precision) {
  return model.source == "convert" || precision.source == "convert";
}

std::filesystem::path converted_dir(const std::filesystem::path& home, const Model& model, const Precision& precision) {
  return std::filesystem::absolute(home / "converted" / model.id / precision.tag);
}

namespace {

// The "$file:" paths in the config a converted precision runs with on `backend`.
std::vector<std::string> config_paths(const Precision& precision, std::string_view backend) {
  auto entry = precision.server_config;
  const auto patches = entry.value("$backend", json::object());
  const auto cpu_patches = entry.value("$cpu_platform", json::object());
  entry.erase("$backend");
  entry.erase("$cpu_platform");
  apply_backend_patch(entry, patches, backend);
  if (backend == "cpu") patch_cpu_platform(entry, cpu_patches);
  std::vector<std::string> paths;
  const std::function<void(const json&)> walk = [&](const json& value) {
    if (value.is_object() || value.is_array()) {
      for (const auto& item : value) walk(item);
      return;
    }
    if (!value.is_string()) return;
    const std::string_view token = value.get_ref<const std::string&>();
    if (token.starts_with("$file:")) paths.emplace_back(token.substr(6));
  };
  walk(entry);
  return paths;
}

}  // namespace

std::vector<std::filesystem::path> conversion_extras(const Precision& precision, std::string_view backend) {
  std::vector<std::filesystem::path> extras;
  for (const auto& path : config_paths(precision, backend)) {
    if (!path.starts_with("../")) continue;
    // Keep the leading ".." and two names after them: "../../.setup/mithi-cpu-runtime/bin/python" is the
    // environment "../../.setup/mithi-cpu-runtime", which is what gets copied.
    std::filesystem::path extra;
    int names = 0;
    for (const auto& part : std::filesystem::path(path)) {
      extra /= part;
      if (part != ".." && ++names == 2) break;
    }
    if (std::find(extras.begin(), extras.end(), extra) == extras.end()) extras.push_back(extra);
  }
  return extras;
}

bool converted(const Precision& precision, std::string_view backend, const std::filesystem::path& dir) {
  std::error_code error;
  if (!std::filesystem::is_directory(dir, error) || std::filesystem::is_empty(dir, error) || error) return false;
  // What the config names inside the folder must be there: a pack of an earlier layout is not converted.
  for (const auto& path : config_paths(precision, backend))
    if (!path.starts_with("..") && !std::filesystem::exists(dir / path, error)) return false;
  for (const auto& extra : conversion_extras(precision, backend))
    if (!std::filesystem::exists(dir / extra, error)) return false;
  // Mithi shares the text front end across devices, but each engine reads different weights.
  if (precision.runner == "mithi") {
    const auto has = [&](const char* name) { return std::filesystem::is_regular_file(dir / name, error); };
    if (backend == "cuda") return has("mithi.vcmp");
    if (backend == "rocm") return has("mithi.json") && has("mithi.safetensors");
    if (backend == "cpu") {
      if (!has("manifest.json") || !has("mithi_decoder_fp32_arch.json")) return false;
      if (std::string_view(cpu_platform()) != "android-arm64" && has("mithi-v1-flash-cpu.gguf")) return true;
      return has("mithi_small.msw") && has("mithi_decoder_fp32.bin");
    }
  }
  return true;
}

const Precision& installed_form(const std::filesystem::path& home, const Model& model, const Precision& precision,
                                std::string_view backend) {
  return precision.earlier && converted(*precision.earlier, backend, converted_dir(home, model, precision)) ? *precision.earlier
                                                                                                           : precision;
}

bool converted_any(const Precision& precision, const std::filesystem::path& dir) {
  if (precision.backends.empty()) return converted(precision, "", dir);
  return std::any_of(precision.backends.begin(), precision.backends.end(),
                     [&](const std::string& backend) { return converted(precision, backend, dir); });
}

std::string conversion_hint(const Precision& precision, std::string_view backend, const std::filesystem::path& dir) {
  std::string hint = "on a computer with a Multimodal.cpp checkout, run: " + precision.convert_command +
                     "; then copy the contents of the folder it prints (FOLDER) to " + dir.string();
#if defined(__ANDROID__)
  hint += " (over adb: adb push FOLDER/. " + dir.string() + ")";
#endif
  for (const auto& extra : conversion_extras(precision, backend))
    hint += ", and FOLDER/" + extra.generic_string() + " to " + (dir / extra).lexically_normal().string();
  return hint;
}

json runner_config(const Model& model, const Precision& precision, std::string_view backend,
                   const std::filesystem::path& files_dir, std::string_view card) {
  auto entry = precision.server_config;
  const auto patches = entry.value("$backend", json::object());
  const auto cpu_patches = entry.value("$cpu_platform", json::object());
  const auto cards = entry.value("$card", json::object());
  entry.erase("$backend");
  entry.erase("$cpu_platform");
  entry.erase("$card");
  apply_backend_patch(entry, patches, backend);
  apply_patch(entry, cards, card);
  // A GPU can need other settings on Windows, where an engine can be less tested ("cuda-windows").
  if (std::string_view(cpu_platform()) == "windows") apply_patch(entry, patches, std::string(backend) + "-windows");
  if (backend == "cpu") patch_cpu_platform(entry, cpu_patches);
  auto engine = entry.value("$engine", json::object());
  entry.erase("$engine");
  entry["name"] = model.server_model;
  if (!entry.contains("backend")) entry["backend"] = "multimodal";
  const auto root = std::filesystem::absolute(files_dir);
  resolve_config(entry, root);
  json config = {{"models", json::array({entry})}};
  if (entry.at("backend") == "multimodal" || !engine.empty()) {
    if (!engine.contains("device_kind")) engine["device_kind"] = backend == "rocm" ? "hip" : backend;
    resolve_config(engine, root);
    config["engines"] = {{"default", engine}};
  }
  return config;
}

void select_gpu(json& config, std::string_view backend, int index) {
  if (backend != "cuda" && backend != "rocm") return;
  if (config.contains("engines")) config["engines"]["default"]["device"] = index;
  const std::string prefix = backend == "cuda" ? "CUDA" : "ROCm";
  for (auto& model : config["models"]) {
    // Look the key up without operator[]: that would insert "device": null into every other runner's options, and
    // runners that reject unknown keys (Chatterbox Turbo CUDA, IndicConformer, Kyutai HIP) then fail to load.
    const auto options = model.find("options");
    if (options == model.end() || !options->is_object()) continue;
    const auto device = options->find("device");
    if (device != options->end() && device->is_string() && device->get<std::string>().starts_with(prefix))
      *device = prefix + std::to_string(index);
  }
}

Param param_on(const Param& param, std::string_view backend) {
  auto result = param;
  const auto narrow = [&](const json& own) {
    if (own.contains("min")) result.min = std::max(own.at("min").get<double>(), result.min.value_or(-INFINITY));
    if (own.contains("max")) result.max = std::min(own.at("max").get<double>(), result.max.value_or(INFINITY));
    if (own.contains("above")) result.above = own.at("above").get<double>();
    result.status = own.value("status", result.status);
    result.values = own.value("values", result.values);
  };
  narrow(param.engine_limits);
  if (const auto own = param.backend_limits.find(backend); own != param.backend_limits.end()) narrow(own->second);
  return result;
}

namespace {

std::string refused(const Model& model, const Param& param, const json& value, const Precision* precision,
                    std::string_view backend) {
  if (param.name == "language" && precision && !precision->voice.empty()) {
    const auto expected = param_default(param, backend, precision);
    if (expected.is_string()) {
      auto language = param_on(param, backend);
      const auto code = expected.get<std::string>();
      language.values = {code};
      if (const auto region = code.find('-'); region != code.npos) language.values.push_back(code.substr(0, region));
      return validate_param(model, language, value, precision);
    }
  }
  auto error = validate_param(model, param_on(param, backend), value, precision);
  // The engine for this hardware may be the only one that refuses it.
  if (!error.empty() && param.backend_limits.contains(backend) &&
      validate_param(model, param_on(param, {}), value, precision).empty())
    error += backend == "cuda" ? " on an NVIDIA GPU" : backend == "rocm" ? " on an AMD GPU" :
             backend == "cpu" ? " on a CPU" : " with " + std::string(backend);
  return error;
}

}  // namespace

std::string engine_error(const Model& model, const Param& param, const json& value, std::string_view backend) {
  if (param.engine_limits.empty() && !param.backend_limits.contains(backend)) return {};
  auto own = param;
  own.min.reset();
  own.max.reset();
  own.step.reset();
  own.status.clear();
  return refused(model, own, value, nullptr, backend);
}

json param_default(const Param& param, std::string_view backend, const Precision* precision) {
  if (param.name == "language" && precision && !precision->voice.empty()) {
    const auto options = precision->server_config.find("options");
    if (options != precision->server_config.end() && options->contains("language")) return options->at("language");
  }
  const auto own = param.backend_def.find(std::string(backend));
  return own == param.backend_def.end() ? param.def : own->second;
}

std::map<std::string, std::string> runner_environment(const Precision& precision, std::string_view backend,
                                                      const std::filesystem::path& files_dir) {
  if (precision.runner_env.is_null() || precision.runner_env.empty()) return {};
  auto env = precision.runner_env;
  const auto patches = env.value("$backend", json::object());
  env.erase("$backend");
  apply_patch(env, patches, backend);
  resolve_config(env, std::filesystem::absolute(files_dir));
  auto result = env.get<std::map<std::string, std::string>>();
  // These are defaults: a variable that the user has set wins.
  for (auto& [name, value] : result) {
    if (const char* own = std::getenv(name.c_str())) value = own;
  }
  return result;
}

std::string param_name(const Model& model, std::string_view name) {
  if (!model.params.contains(std::string(name)))
    for (const auto& [key, param] : model.params)
      if (param.server == name) return key;
  return std::string(name);
}

bool takes_threads(const json& model_config) {
  // Only Turbo's ggml plugin takes a thread count. The native CUDA runner rejects unknown options.
  return model_config.value("name", "") != "chatterbox-turbo" || model_config.contains("plugin");
}

void set_threads(json& model_config, int threads) {
  if (!takes_threads(model_config)) return;
  auto& options = model_config["options"];
  options["threads"] = threads;
  if (options.contains("text_threads")) options["text_threads"] = threads;
}

json load_options(const Model& model, const json& request) {
  auto options = json::object();
  for (const auto& [name, param] : model.params)
    if (const auto value = param.load ? request.find(param.server) : request.end(); value != request.end()) options[param.server] = *value;
  return options;
}

const json* catalog_voice(const Model& model, std::string_view name) {
  const auto entries = model.manifest.find("voice_catalog");
  if (entries == model.manifest.end()) return nullptr;
  const auto wanted = lower(std::string(name));
  const auto found = std::find_if(entries->begin(), entries->end(), [&](const json& entry) {
    return entry.at("id") == wanted;
  });
  return found == entries->end() ? nullptr : &*found;
}

const Precision* select_voice_pack(const Model& model, const Precision& precision, std::string_view name) {
  if (!model.manifest.contains("voice_catalog")) return &precision;
  if (const auto* entry = catalog_voice(model, name)) return with_voice(precision, entry->at("canonical_id").get<std::string>());
  return with_voice(precision, name);
}

std::string voice_blocker(const Model& model, std::string_view name) {
  if (const auto* voice = catalog_voice(model, name))
    return "voice '" + std::string(name) + "' is pending: " + voice->value("blocker", "no installed voice pack");
  return "unknown voice '" + std::string(name) + "'";
}

void use_listed_voice(const Model& model, json& params, const Precision* precision) {
  const auto voice = params.find("voice");
  const auto param = model.params.find("voice");
  if (voice == params.end() || !voice->is_string() || param == model.params.end()) return;
  const auto& voices = precision && !precision->voices.empty() ? precision->voices : param->second.values;
  auto wanted = voice->get<std::string>();
  if (const auto* entry = catalog_voice(model, wanted)) wanted = entry->value("canonical_id", wanted);
  if (contains(voices, wanted)) {
    *voice = wanted;
    return;
  }
  const auto typed = lower(wanted);
  const auto found = std::find_if(voices.begin(), voices.end(), [&](const auto& name) { return lower(name) == typed; });
  if (found != voices.end()) *voice = *found;
}

std::string video_size_error(const Model& model, const json& params, std::string_view backend) {
  if (model.kind != "video" || !model.params.contains("width") || !model.params.contains("height")) return {};
  const auto side = [&](const char* name) -> std::int64_t {
    const auto& param = model.params.at(name);
    const auto given = params.find(name);
    const auto value = given == params.end() || given->is_null() ? param_default(param, backend) : *given;
    return value.is_number_integer() ? value.get<std::int64_t>() : 0;
  };
  auto width = side("width"), height = side("height");
  if (const auto size = params.find("size"); size != params.end() && size->is_string()) {
    const auto& text = size->get_ref<const std::string&>();
    const auto separator = std::min(text.find('x'), text.size() - 1);
    width = dimension(std::string_view(text).substr(0, separator)).value_or(0);
    height = dimension(std::string_view(text).substr(separator + 1)).value_or(0);
  }
  const auto& [most_across, most_down] = std::pair(model.params.at("width").max, model.params.at("height").max);
  if (width > most_across.value_or(width) || height > most_down.value_or(height)) return {};  // refused for its range
  return vc::h264_size_error(width, height, static_cast<std::int64_t>(model.params.at("height").step.value_or(16)));
}

std::string validate_request(const Model& model, const json& params, const json& inputs,
                             std::string_view task, const Precision* precision, std::string_view backend,
                             std::string* field) {
  const auto about = [field](std::string name) {
    if (field) *field = std::move(name);
  };
  if (task.empty() && !model.tasks.empty()) task = model.tasks.front();
  about("task");
  if (!task.empty() && !contains(model.tasks, task))
    return "task '" + std::string(task) + "' is unsupported for " + model.id +
        ". Valid tasks: " + join(model.tasks);
  if (!params.is_object() && !params.is_null()) return "parameters must be an object";
  if (!inputs.is_object() && !inputs.is_null()) return "inputs must be an object";
  for (const auto& [key, value] : params.items()) {
    about(key);
    const auto found = model.params.find(key);
    if (found == model.params.end()) {
      std::vector<std::string> names;
      for (const auto& [name, param] : model.params) names.push_back(name);
      return "unknown --set key '" + key + "' for " + model.id +
          ". Valid keys: " + (names.empty() ? "none" : join(names));
    }
    if (auto error = refused(model, found->second, value, precision, backend); !error.empty()) return error;
  }
  if (auto error = params.is_object() ? video_size_error(model, params, backend) : std::string(); !error.empty()) return error;
  for (const auto& [role, value] : inputs.items()) {
    about(role);
    const auto accepted = model.inputs.find(role);
    if (accepted == model.inputs.end())
      return "input '" + role + "' is unsupported for " + model.id + ". Valid inputs: " + keys(model.inputs);
    const auto status = accepted->value("status", "");
    if (status == "planned" || status == "future")
      return "input '" + role + "' is " + status + " for " + model.id;
    const auto allowed = accepted->value("tasks", std::vector<std::string>{});
    if (!allowed.empty() && !contains(allowed, task))
      return "input '" + role + "' is unsupported for task '" + std::string(task) +
          "' on " + model.id + ". Valid tasks for this input: " + join(allowed);
    const auto types = accepted->value("types", std::vector<std::string>{});
    if (value.is_array()) {
      const auto max_items = accepted->value("max_items", std::size_t{0});
      if (value.empty() || (max_items && value.size() > max_items))
        return "invalid number of files for input '" + role + "'";
      if (!max_items && !accepted->value("multiple", false))
        return "input '" + role + "' accepts one file";
      for (const auto& item : value) {
        const auto error = validate_input_file(item, role, types);
        if (!error.empty()) return error;
      }
    } else {
      const auto error = validate_input_file(value, role, types);
      if (!error.empty()) return error;
    }
  }
  if (inputs.is_null()) return {};  // a microphone: no files to ask for
  for (const auto& [role, definition] : model.inputs.items()) {
    if (inputs.contains(role)) continue;
    about(role);
    const auto required_on = definition.value("required_on", std::vector<std::string>{});
    if (contains(required_on, task)) return "missing input '" + role + "' for " + model.id;
    if (definition.value("required", false)) {
      const auto allowed = definition.value("tasks", std::vector<std::string>{});
      if (allowed.empty() || contains(allowed, task)) return "missing input '" + role + "' for " + model.id;
    }
  }
  return {};
}

std::string render_list(const Catalog& catalog, const std::vector<std::string>& pulled, bool show_all,
                        const std::function<bool(const Model&, const Precision&)>& runnable) {
  std::map<std::string, std::vector<std::string>> installed;
  for (const auto& entry : pulled) {
    const auto colon = entry.find(':');
    if (const auto* model = catalog.find(entry.substr(0, colon))) {
      auto& tags = installed[model->id];
      if (colon != std::string::npos) tags.push_back(entry.substr(colon + 1));
    }
  }
  std::vector<std::vector<std::string>> rows{{"MODEL", "KIND", "PRECISIONS", "STATUS"}};
  for (const auto* model : catalog.all()) {
    const auto cached = installed.find(model->id);
    if (!show_all && cached == installed.end()) continue;
    std::vector<std::string> tags;
    for (const auto& [tag, precision] : model->precisions) {
      if (!show_all && !cached->second.empty() && !contains(cached->second, tag)) continue;
      tags.push_back(tag + (precision.source == "convert" && model->source != "convert" ? " (convert)" : ""));
    }
    const auto runs = [&](const auto& entry) {
      return !entry.second.backends.empty() && (!runnable || runnable(*model, entry.second));
    };
    const bool here = std::any_of(model->precisions.begin(), model->precisions.end(), runs);
    std::string status = !here ? "other platforms" : model->source == "convert" ? "convert"
                       : model->gated ? "gated" : "available";
    if (cached != installed.end()) {
      const bool usable = std::any_of(model->precisions.begin(), model->precisions.end(), [&](const auto& entry) {
        return (cached->second.empty() || contains(cached->second, entry.first)) && runs(entry);
      });
      status = usable ? "pulled" : "pulled, cannot run here";
    }
    rows.push_back({model->id, model->kind, join(tags), status});
  }
  if (rows.size() == 1 && !show_all) return "No models pulled. See: multimodal list --all\n";
  std::ostringstream out;
  table(out, rows);
  return out.str();
}

std::string render_loaded(const json& models) {
  if (models.empty()) return "No models loaded.\n";
  // Which device each row is on matters only when a model has a copy on two.
  std::set<std::string> ids;
  for (const auto& model : models) ids.insert(model.value("id", ""));
  const bool copies = ids.size() < models.size();
  const bool sizes = std::ranges::any_of(models, [](const auto& model) { return model.contains("offload"); });
  std::vector<std::vector<std::string>> rows{{"MODEL", "MEMORY", "RAM IN USE", "STATE", "UNLOADS IN"}};
  if (copies) rows.front().push_back("DEVICE");
  if (sizes) rows.front().push_back("OFFLOAD");
  for (const auto& model : models) {
    std::string left = "-";
    if (model.contains("expires_in")) {
      const auto seconds = model.value("expires_in", 0LL);
      left = (seconds >= 60 ? std::to_string(seconds / 60) + "m " : "") + std::to_string(seconds % 60) + "s";
    }
    rows.push_back({model.value("id", ""), format_memory_gb(model.value("memory_gb", 0.0) / gib_in_gb),
                    model.contains("ram_gb") ? format_memory_gb(model.value("ram_gb", 0.0) / gib_in_gb) : "-",
                    model.value("state", ""), std::move(left)});
    if (copies) rows.back().push_back(model.value("device", ""));
    if (sizes) rows.back().push_back(model.value("offload", "-"));
  }
  std::ostringstream out;
  table(out, rows);
  return out.str();
}

const LicenseUse* license_use(std::string_view license) {
  static constexpr std::string_view open = "Free to use, also for business.";
  static constexpr std::string_view credit = "Free to use, also for business, if you credit the publisher.";
  static constexpr LicenseUse licenses[] = {
      {"Apache-2.0", "open", open},
      {"MIT", "open", open},
      {"BSD-2-Clause", "open", open},
      {"BSD-3-Clause", "open", open},
      {"OpenMDW-1.1", "open", open},
      {"Apache-2.0 (voices CC0 or CC BY 4.0)", "conditions", "Free to use, also for business. Some voices need you to credit their author."},
      {"CC-BY-4.0", "conditions", credit},
      {"CC BY 4.0 (voice 0a67 CC0 1.0)", "conditions", credit},
      {"GPL-3.0", "conditions", "Free to use, also for business. If you pass the model on, it must stay under this license."},
      {"BigScience OpenRAIL-M", "conditions", "Personal and business use are allowed with restrictions."},
      {"FLUX Kommunity License", "conditions", "Free for personal use and research. Business use of what it makes is free below US$5 million in yearly revenue, with conditions."},
      {"Stellon Labs Community License", "conditions", "Free for personal use and research. Business use is free below US$1 million in yearly revenue and total funding, and you must register with the publisher."},
      {"LTX-2.x Community License", "conditions", "Free for personal use and research. Business use is free below US$10 million in yearly revenue, with conditions."},
      {"Fish Audio Community License", "conditions", "Free for personal use and research. Business use is free below US$500,000 in yearly revenue. Offering it to others as a speech service needs the publisher's permission."},
      {"MiniMax-H3-Image Community License", "conditions", "Not licensed in the US, EU, UK or South Korea. Elsewhere, business use is free below US$1 million in yearly revenue. Offering it to others as a service needs the publisher's permission."},
      {"Ideogram Non-Commercial Model Agreement", "conditions", "Free for personal use and research. Business use is free below US$1 million in yearly revenue, but not as a service to others."},
      {"No listed weight licence", "conditions", "The publisher names no license for this model. Ask them before you use it."},
      {"CC BY-NC", "noncommercial", "For non-commercial use only. Not for business."},
      {"BreezeBlue Research and Non-Commercial License", "noncommercial", "Free for personal use and research. Business use needs a separate license from the publisher."},
      {"Qwen Research License", "noncommercial", "For research and evaluation only. Business use needs a separate license from the publisher."},
  };
  const auto found = std::ranges::find(licenses, license, &LicenseUse::license);
  return found == std::end(licenses) ? nullptr : found;
}

std::string download_license_notice(const Model& model, const Precision& precision) {
  if (model.id == "sano" && !precision.voice.empty()) {
    const auto* voice = catalog_voice(model, precision.voice);
    if (!voice || !voice->contains("license") || !voice->at("license").is_string() ||
        voice->at("license").get<std::string>().empty()) return "voice license unverified";
    const auto license = voice->at("license").get<std::string>();
    if (const auto* use = license_use(license)) return license + ": " + std::string(use->use);
    return license;
  }
  if (const auto* use = license_use(model.license); use && use->terms != "open")
    return model.license + ": " + std::string(use->use);
  return {};
}

std::string render_show(const Model& model) {
  std::ostringstream out;
  out << model.name << " (" << model.id << ")\n\n";
  std::vector<std::vector<std::string>> details{
      {"Kind", model.kind}, {"License", model.license + (model.gated ? " (gated)" : "")},
      {"Runner", join(runners(model))}, {"Tasks", join(model.tasks)}};
  if (!model.aliases.empty()) details.push_back({"Aliases", join(model.aliases)});
  if (const auto* use = license_use(model.license)) details.push_back({"License use", std::string(use->use)});
  if (!model.license_url.empty()) details.push_back({"License URL", model.license_url});
  if (!model.text_encoders.empty()) details.push_back({"Text encoders", join(model.text_encoders) + " (--text-encoder)"});
  if (model.accepts_local_weights())
    details.push_back({"Local weights", model.id == "kokoro"
        ? "--set weights=FILE (run only, matching GGUF with FILE.sha256)"
        : "--set weights=FILE (run only, GGUF matching the selected precision)"});
  table(out, details);

  if (const auto voices = model.manifest.find("voice_catalog"); voices != model.manifest.end()) {
    out << "\nVOICES\n";
    std::vector<std::vector<std::string>> rows{{"ID", "LANGUAGE", "LICENSE", "DEVICES", "COVERAGE"}};
    for (const auto& entry : *voices) {
      const auto id = entry.at("id").get<std::string>();
      std::vector<std::string> devices, cpu_platforms;
      for (const auto& [tag, precision] : model.precisions) {
        if (const auto* voice = with_voice(precision, entry.at("canonical_id").get<std::string>())) {
          if (voice->cpu_elsewhere)
            for (const auto& platform : voice->cpu_platforms)
              if (!contains(cpu_platforms, platform)) cpu_platforms.push_back(platform);
          for (const auto& backend : voice->backends)
            if (!contains(devices, backend)) devices.push_back(backend);
        }
      }
      const auto& license = entry.at("license");
      auto terms = license.is_string() ? license.get<std::string>() : "unverified";
      const auto scope = entry.find("license_scope");
      if (license.is_string() && scope != entry.end() && scope->is_string() && !scope->get_ref<const std::string&>().empty())
        terms += " (" + scope->get_ref<const std::string&>() + ")";
      rows.push_back({id, entry.at("language").get<std::string>(), std::move(terms),
                      devices.empty() ? "-" : join(devices), !devices.empty() ? "available"
                        : !cpu_platforms.empty() ? "CPU: " + join(cpu_platforms) + " only"
                        : entry.value("blocker", "no installed voice pack")});
    }
    table(out, rows);
  }

  out << "\nPRECISIONS\n";
  std::vector<std::vector<std::string>> precisions{{"TAG", "BACKENDS", "DEFAULT ON", "SOURCE"}};
  std::vector<std::vector<std::string>> memory{{"TAG", "BACKEND", "PEAK", "SCOPE", "SOURCE"}};
  std::vector<std::vector<std::string>> architectures{{"TAG", "BACKEND", "REQUIREMENT"}};
  for (const auto& [tag, precision] : model.precisions) {
    std::vector<std::string> defaults;
    for (const auto& backend : precision.backends) {
      if (default_precision(model, backend) == tag) defaults.push_back(backend);
      const auto peak = precision.memory_by_backend.find(backend);
      if (peak != precision.memory_by_backend.end() && peak->second.gb > 0) {
        auto scope = peak->second.scope;
        if (scope.empty()) scope = backend == "cpu" ? "host RSS" : backend == "metal" ? "whole model" : "device";
        memory.push_back({tag, backend, format_memory_gb(peak->second.gb), scope, peak->second.source});
      }
    }
    if (precision.memory_gb > 0 && precision.memory_by_backend.size() < precision.backends.size())
      memory.push_back({tag, precision.memory_by_backend.empty() ? "all" : "other",
                        format_memory_gb(precision.memory_gb), "-", precision.memory_gb_source});
    precisions.push_back({tag, join(precision.backends), defaults.empty() ? "-" : join(defaults),
                          precision.source == "convert" ? "convert" : "Hugging Face"});
    if (!precision.cpu_platforms.empty())
      architectures.push_back({tag, "cpu", join(precision.cpu_platforms) + " only"});
    for (const auto& [backend, platforms] : precision.backend_platforms)
      architectures.push_back({tag, backend, join(platforms) + " only"});
    if (!precision.cuda_min_compute_capability_by_platform.empty()) {
      for (const auto& [platform, capability] : precision.cuda_min_compute_capability_by_platform) {
        const auto [major, minor] = capability;
        architectures.push_back({tag, "cuda", platform + " compute capability " +
                                 std::to_string(major) + "." + std::to_string(minor) + "+"});
      }
    } else if (precision.cuda_min_compute_capability) {
      const auto [major, minor] = *precision.cuda_min_compute_capability;
      architectures.push_back({tag, "cuda",
                               "compute capability " + std::to_string(major) + "." + std::to_string(minor) + "+"});
    }
    if (!precision.rocm_gfx.empty()) architectures.push_back({tag, "rocm", join(precision.rocm_gfx)});
  }
  table(out, precisions);
  if (architectures.size() > 1) {
    out << "\nREQUIREMENTS\n";
    table(out, architectures);
  }
  if (memory.size() > 1) {
    out << "\nMEMORY\n";
    table(out, memory);
  }
  if (!model.convert_command.empty())
    out << "Prepare with " << model.convert_command << '\n';
  for (const auto& [tag, precision] : model.precisions) {
    if (!precision.convert_command.empty() && precision.convert_command != model.convert_command) {
      out << "Prepare " << tag << " with " << precision.convert_command << '\n';
    }
  }

  if (!model.inputs.empty()) {
    out << "\nINPUTS\n";
    std::vector<std::vector<std::string>> inputs{{"ROLE", "FILE TYPES", "TASKS"}};
    for (const auto& [role, definition] : model.inputs.items()) {
      const auto status = definition.value("status", "");
      auto label = role;
      if (definition.value("main", false)) label += " (main)";
      if (!status.empty()) label += " (" + status + ")";
      auto types = join(definition.value("types", std::vector<std::string>{}));
      if (definition.contains("max_seconds"))
        types += ", " + definition.value("min_seconds", json(0)).dump() + " to " + definition.at("max_seconds").dump() + " s";
      if (definition.contains("precisions"))
        types += ", " + join(definition.at("precisions").get<std::vector<std::string>>()) + " only";
      inputs.push_back({std::move(label), std::move(types), join(definition.value("tasks", model.tasks))});
    }
    table(out, inputs);
  }
  out << "\nOutputs  " << join(model.outputs.value("formats", std::vector<std::string>{}))
      << " (default " << model.outputs.value("default", "") << ")\n"
      << "Stream   " << [&] {
           std::vector<std::string> streamed;
           for (const auto& [tag, precision] : model.precisions)
             if (precision.stream) streamed.push_back(tag);
           if (streamed.empty()) return std::string("no");
           return streamed.size() == model.precisions.size() ? std::string("yes") : join(streamed) + " only";
         }() << '\n';
  if (model.features.value("annotations", "") == "now")
    out << "Details  emotion, pauses, emphasis and accent: multimodal run " << model.id
        << " speech.wav -o speech.verbose_json\n";
  if (!model.text_tags.empty()) out << "Tags     " << join(model.text_tags, " ") << '\n';
  const auto sample_rate = model.outputs.find("sample_rate");
  if (sample_rate != model.outputs.end() && sample_rate->is_number_integer() && *sample_rate > 0)
    out << "PCM      " << sample_rate->get<double>() / 1000 << " kHz, mono s16le\n";
  if (!model.params.empty()) {
    out << "\nPARAMETERS\n";
    std::vector<std::vector<std::string>> params{{"KEY", "TYPE", "DEFAULT", "VALUES", "FLAG"}};
    for (const auto& [key, param] : model.params) {
      auto values = join(param.values);
      const auto range = [](const Param& here) {
        if (here.status == "unsupported") return here.status;
        if (!here.min && !here.max && !here.above) return join(here.values);
        if (here.min && here.max && *here.min == *here.max) return number(*here.min);
        const bool above = here.above && *here.above >= here.min.value_or(*here.above);
        return (above ? "above " + number(*here.above) : here.min ? number(*here.min) : "-") + " to " +
               (here.max ? number(*here.max) : "-");
      };
      if (const auto any = param_on(param, {}); any.min || any.max || any.above)
        values = range(any) + (values.empty() ? "" : " or " + values);
      for (const auto& [backend, limits] : param.backend_limits)
        values += (values.empty() ? "" : ", ") + backend + ": " + range(param_on(param, backend));
      auto default_value = param.def.is_string() ? param.def.get<std::string>() : param.def.dump();
      if (param.def.is_number_integer() && (param.type == "float" || param.type == "number"))
        default_value += ".0";
      for (const auto& [backend, value] : param.backend_def) default_value += ", " + backend + " " + value.dump();
      params.push_back({param.status.empty() ? key : key + " (" + param.status + ")",
                       param.type, param.def.is_null() ? "-" : default_value,
                       values, param.flag});
    }
    table(out, params);
    std::map<std::vector<std::string>, std::string> voices;  // a list, and the precisions that have it
    for (const auto& [tag, precision] : model.precisions) {
      if (precision.voices.empty()) continue;
      auto& tags = voices[precision.voices];
      tags += (tags.empty() ? "" : ", ") + tag;
    }
    for (const auto& [names, tags] : voices)
      out << "\nVOICES (" << tags << "): " << names.size() << '\n' << join(names) << '\n';
  }
  std::vector<Extra> shown = model.extras;
  std::set<std::string> own;  // the precisions with files of their own
  for (const auto& [tag, precision] : model.precisions) {
    if (precision.extras.empty()) continue;
    if (own.empty()) shown.insert(shown.end(), precision.extras.begin(), precision.extras.end());
    own.insert(tag);
  }
  if (!shown.empty()) {
    out << "\nEXTRA FILES (run downloads one for the first request that needs it; ahead of time: multimodal pull "
        << model.id << " --set SETTING, or all with --extras)\n";
    std::vector<std::vector<std::string>> extras{{"SETTING", "FILE"}};
    for (const auto& extra : shown) {
      std::string values;
      for (const auto& value : extra.value.is_array() ? extra.value : json::array({extra.value}))
        values += (values.empty() ? "" : ", ") + (value.is_string() ? value.get<std::string>() : value.dump());
      extras.push_back({extra.param + "=" + values, extra.file});
    }
    table(out, extras);
    if (own.size() > 1) out << "Each precision has files of its own; these are those of " << *own.begin() << ".\n";
  }
  if (!model.features.empty()) {
    out << "\nFEATURES\n";
    std::vector<std::vector<std::string>> features{{"FEATURE", "STATUS"}};
    for (const auto& [name, status] : model.features.items()) features.push_back({name, status.get<std::string>()});
    table(out, features);
  }
  return out.str();
}

void override_cpu_platform(std::string platform, bool sme2) {
  cpu_platform_override() = std::move(platform);
  sme2_override() = sme2;
}

} // namespace mm
