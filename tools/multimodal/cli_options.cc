#include "cli_options.h"
#include "iphone.h"
#include "runner.h"

#if defined(__ANDROID__)
#include <sys/auxv.h>
#endif
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif

#ifdef __linux__
#include <dlfcn.h>
#if defined(MM_HAVE_HIP_HEADERS)
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#endif
#endif

#if defined(MM_REQUIRE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mm {

namespace fs = std::filesystem;

CliError::CliError(int code, std::string message, std::string hint)
    : std::runtime_error(std::move(message)), code(code), hint(std::move(hint)) {}

std::filesystem::path utf8_path(std::string_view value) {
  return fs::path(std::u8string(value.begin(), value.end()));
}

std::string utf8(const fs::path& path) {
  const auto text = path.u8string();
  return {text.begin(), text.end()};
}

void check_cpu() {
#ifdef MM_REQUIRE_AVX2
#ifdef _MSC_VER
  int registers[4] = {};
  __cpuid(registers, 0);
  bool supported = registers[0] >= 7;
  if (supported) {
    __cpuid(registers, 1);
    constexpr int avx_state = (1 << 27) | (1 << 28);
    supported = (registers[2] & avx_state) == avx_state && (_xgetbv(0) & 6) == 6;
    __cpuidex(registers, 7, 0);
    supported = supported && (registers[1] & (1 << 5));
  }
#else
  const bool supported = __builtin_cpu_supports("avx2");
#endif
  if (!supported) throw CliError(1, "this CPU has no AVX2", "use a machine with an AVX2-capable CPU");
#endif
#if defined(__ANDROID__) && defined(__aarch64__)
  // The Android runners' ggml libraries are built for armv8.2-a+dotprod+fp16 (packaging/runners.json), which the
  // arm64-v8a ABI does not guarantee: refuse up front rather than let a runner die with SIGILL.
  constexpr unsigned long fphp = 1UL << 9, asimdhp = 1UL << 10, asimddp = 1UL << 20;  // AT_HWCAP bits
  const auto hwcap = getauxval(AT_HWCAP);
  if ((hwcap & (fphp | asimdhp | asimddp)) != (fphp | asimdhp | asimddp)) {
    throw CliError(1, "this CPU lacks the ARMv8.2 dot-product and FP16 instructions the Android package needs",
                   "use a phone with an ARMv8.2-A or newer CPU (Cortex-A55, A75 or later)");
  }
#endif
}

namespace {

[[noreturn]] void usage(std::string message, std::string hint = "see: multimodal --help") {
  throw CliError(1, std::move(message), std::move(hint));
}

int number(std::string_view value, const std::string& flag, int low, int high) {
  int n = 0;
  auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
  if (error != std::errc{} || end != value.data() + value.size() || n < low || n > high) {
    usage(flag + " must be an integer from " + std::to_string(low) + " to " + std::to_string(high));
  }
  return n;
}

template <typename Range, typename Value>
bool contains(const Range& range, const Value& value) {
  return std::find(range.begin(), range.end(), value) != range.end();
}

// A pipe or a redirected file, not a terminal, /dev/null or a socket the parent process leaves open.
bool stdin_piped() {
#ifdef _WIN32
  struct _stat64 info;
  return _fstat64(0, &info) == 0 && (info.st_mode & (_S_IFIFO | _S_IFREG)) != 0;
#else
  struct stat info;
  return fstat(0, &info) == 0 && (S_ISFIFO(info.st_mode) || S_ISREG(info.st_mode));
#endif
}

std::string read_stdin() {
  // main.cc turns these signals into a flag that a blocked read never checks, so here they end the process.
  const auto on_int = std::signal(SIGINT, SIG_DFL), on_term = std::signal(SIGTERM, SIG_DFL);
#ifdef SIGBREAK
  const auto on_break = std::signal(SIGBREAK, SIG_DFL);
#endif
  std::string text;
  char buffer[4096];
  while (std::cin.read(buffer, sizeof buffer) || std::cin.gcount() > 0) {
    text.append(buffer, static_cast<std::size_t>(std::cin.gcount()));
    if (text.size() > 25 * 1024 * 1024) usage("standard input exceeds 25 MiB");
  }
  std::signal(SIGINT, on_int);
  std::signal(SIGTERM, on_term);
#ifdef SIGBREAK
  std::signal(SIGBREAK, on_break);
#endif
  return text;
}

// The code point at text[i] and its length. A byte that does not start a whole character counts as itself.
std::pair<char32_t, std::size_t> code_point(std::string_view text, std::size_t i) {
  const auto lead = static_cast<unsigned char>(text[i]);
  const std::size_t length = lead < 0xC0 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
  if (length == 1 || i + length > text.size()) return {lead, 1};
  char32_t value = lead & (0x7F >> length);
  for (std::size_t k = 1; k < length; ++k) value = (value << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
  return {value, length};
}

// Whether there is anything to say: a letter or a digit, not only punctuation, symbols or emoji.
bool speakable(std::string_view text) {
  for (std::size_t i = 0; i < text.size();) {
    const auto [c, length] = code_point(text, i);
    i += length;
    const bool sign = (c >= 0x2000 && c < 0x2C00) || (c >= 0x3000 && c < 0x3040) || (c >= 0xFE00 && c < 0xFF10) ||
                      (c >= 0x1F000 && c < 0x1FB00);
    if (c < 0x80 ? std::isalnum(static_cast<int>(c)) != 0 : c > 0xBF && !sign) return true;
  }
  return false;
}

// The word before a period: "Dr.", "J.", "e.g." and the number of a list item do not end a sentence.
bool abbreviation(std::string_view before) {
  const auto space = before.find_last_of(" \t\r\n(\"'");
  const auto start = space == std::string_view::npos ? 0 : space + 1;
  const auto word = before.substr(start);
  static const std::set<std::string_view> titles{"Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "Mt", "Gen",
                                                 "Col", "Lt", "Sgt", "Capt", "Rev", "Hon", "Gov", "Fig", "vs", "approx"};
  if (word.empty()) return false;
  if (titles.contains(word)) return true;
  if (word.size() == 1 && word[0] >= 'A' && word[0] <= 'Z') return word[0] != 'I';
  bool dotted = word.size() >= 3 && word.size() % 2 == 1;  // single letters between periods
  for (std::size_t i = 0; dotted && i < word.size(); ++i)
    dotted = i % 2 ? word[i] == '.' : std::isalpha(static_cast<unsigned char>(word[i])) != 0;
  if (dotted) return true;
  return word.find_first_not_of("0123456789") == std::string_view::npos && (start == 0 || before[start - 1] == '\n');
}

// One word ending in one of the role's file types, such as notes.txt: a file name, not text to speak.
bool names_file(const std::string& value, const json& role) {
  if (value.find_first_of(" \t\r\n") != std::string::npos) return false;
  auto extension = utf8_path(value).extension().string();
  if (extension.empty()) return false;
  extension.erase(0, 1);
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return contains(role.value("types", std::vector<std::string>{}), extension);
}

std::string joined(const std::vector<std::string>& values, std::string_view separator = ", ") {
  std::string result;
  for (const auto& value : values) {
    if (!result.empty()) result += separator;
    result += value;
  }
  return result;
}

Assignment assignment(std::string value, const std::string& flag) {
  const auto equals = value.find('=');
  if (equals == 0 || equals == std::string::npos || (flag == "--in" && equals + 1 == value.size())) {
    usage(flag + " expects " + (flag == "--in" ? "role=file" : "key=value"));
  }
  return {value.substr(0, equals), value.substr(equals + 1), flag};
}

std::string device_name(std::string_view backend) {
  if (backend == "cuda") return "CUDA";
  if (backend == "rocm") return "ROCm";
  if (backend == "metal") return "Metal";
  return "CPU";
}

std::string build_backend() {
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: stands in for a GPU package
  if (const char* value = std::getenv("MULTIMODAL_TEST_BACKEND")) return value;
#endif
  return MM_BUILD_BACKEND;
}

std::string command_output(std::string command) {
#ifdef _WIN32
  command += " 2>NUL";
  auto* pipe = _popen(command.c_str(), "r");
#else
  command += " 2>/dev/null";
  auto* pipe = popen(command.c_str(), "r");
#endif
  if (!pipe) return {};
  std::string output;
  char line[512];
  while (std::fgets(line, sizeof(line), pipe)) output += line;
#ifdef _WIN32
  if (_pclose(pipe) != 0) return {};
#else
  if (pclose(pipe) != 0) return {};
#endif
  return output;
}

// The GPUs as nvidia-smi lists them: by slot.
const std::vector<std::string>& smi_uuids() {
  static const std::vector<std::string> uuids = [] {
    std::istringstream rows(command_output("nvidia-smi --query-gpu=uuid --format=csv,noheader"));
    std::vector<std::string> found;
    for (std::string row; std::getline(rows, row);) {
      if (row.starts_with("GPU-")) found.push_back(row);
    }
    return found;
  }();
  return uuids;
}

// The same GPUs as cuda:N counts them, which is how the CUDA driver, and so every runner, does: the fastest first,
// unless CUDA_DEVICE_ORDER says otherwise. Empty when the driver cannot be asked.
const std::vector<std::string>& cuda_uuids() {
  static const std::vector<std::string> uuids = [] {
    std::vector<std::string> found;
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: stands in for the driver
    if (const char* order = std::getenv("MULTIMODAL_TEST_CUDA_ORDER")) {
      std::istringstream ids(order);
      for (std::string id; std::getline(ids, id, ',');) found.push_back(id);
      return found;
    }
#endif
    if (smi_uuids().size() < 2) return smi_uuids();  // one GPU has no order, so the driver is left alone
#if defined(_WIN32)
    const auto driver = LoadLibraryA("nvcuda.dll");
    const auto symbol = [&](const char* name) {
      return driver ? reinterpret_cast<void*>(GetProcAddress(driver, name)) : nullptr;
    };
#elif defined(__linux__)
    void* const driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    const auto symbol = [&](const char* name) { return driver ? dlsym(driver, name) : nullptr; };
#else
    const auto symbol = [](const char*) -> void* { return nullptr; };
#endif
    const auto init = reinterpret_cast<int (*)(unsigned)>(symbol("cuInit"));
    const auto count = reinterpret_cast<int (*)(int*)>(symbol("cuDeviceGetCount"));
    const auto get = reinterpret_cast<int (*)(int*, int)>(symbol("cuDeviceGet"));
    const auto uuid = reinterpret_cast<int (*)(unsigned char*, int)>(symbol("cuDeviceGetUuid"));
    int total = 0;
    if (!init || !count || !get || !uuid || init(0) != 0 || count(&total) != 0) return found;
    for (int i = 0, device = 0; i < total; ++i) {
      unsigned char b[16] = {};
      if (get(&device, i) != 0 || uuid(b, device) != 0) return std::vector<std::string>{};
      char text[41];
      std::snprintf(text, sizeof(text), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
      found.emplace_back(text);
    }
    return found;
  }();
  return uuids;
}

std::string cuda_value(std::string_view field, int index) {
  // nvidia-smi's row for cuda:N.
  if (const auto& cards = cuda_uuids(); index >= 0 && index < static_cast<int>(cards.size())) {
    const auto& slots = smi_uuids();
    const auto row = std::find(slots.begin(), slots.end(), cards[index]);
    if (row != slots.end()) index = static_cast<int>(row - slots.begin());
  }
  std::istringstream rows(command_output("nvidia-smi --query-gpu=" + std::string(field) + " --format=csv,noheader,nounits"));
  std::string row;
  while (std::getline(rows, row)) {
    if (index-- == 0) return row;
  }
  return {};
}

struct GpuMemory {  // in GiB
  double free, total;
};

std::optional<GpuMemory> cuda_memory(int index) {
  double free = 0, total = 0;
  const auto value = cuda_value("memory.free,memory.total", index);
  if (std::sscanf(value.c_str(), "%lf, %lf", &free, &total) == 2 && std::isfinite(free) && free >= 0) {
    return GpuMemory{free / 1024, total / 1024};
  }
  return {};
}

std::optional<std::pair<int, int>> cuda_capability(int index) {
  int major = 0, minor = 0;
  const auto value = cuda_value("compute_cap", index);
  if (std::sscanf(value.c_str(), "%d.%d", &major, &minor) == 2 && major > 0 && minor >= 0) {
    return std::pair{major, minor};
  }
  return {};
}

#ifdef __linux__
// The HIP runtime registers exit-time handlers and threads inside libamdhip64, so once a query has started it the
// library must stay loaded until the process exits; unloading it made every ROCm run crash at exit (SIGSEGV).
void* open_hip() {
  static void* const library = []() -> void* {
    const auto bundled = frontend_prefix() / MM_INSTALL_LIBEXEC_DIR / "multimodal" / "runtime";
    for (const fs::path& dir : {bundled, fs::path(), fs::path("/opt/rocm/lib"), fs::path("/opt/rocm/lib64")}) {
      for (const char* name : {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5"}) {
        if (auto* handle = dlopen((dir / name).c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE)) return handle;
      }
    }
    return nullptr;
  }();
  return library;
}
#endif

std::string rocm_gfx(int index) {
#ifdef __linux__
#if defined(MM_HAVE_HIP_HEADERS)
#define MM_SYMBOL_NAME_(symbol) #symbol
#define MM_SYMBOL_NAME(symbol) MM_SYMBOL_NAME_(symbol)
  if (const auto hip = open_hip()) {
    auto properties = reinterpret_cast<decltype(&hipGetDeviceProperties)>(
        dlsym(hip, MM_SYMBOL_NAME(hipGetDeviceProperties)));
    hipDeviceProp_t device{};
    if (properties && properties(&device, index) == hipSuccess) {
      const std::string_view name(device.gcnArchName);
      if (name.starts_with("gfx")) return std::string(name.substr(0, name.find(':')));
    }
  }
#undef MM_SYMBOL_NAME
#undef MM_SYMBOL_NAME_
#endif
  auto info = command_output("rocminfo");
  if (info.empty()) info = command_output("/opt/rocm/bin/rocminfo");
  std::istringstream rows(info);
  std::string row;
  while (std::getline(rows, row)) {
    std::istringstream fields(row);
    std::string label, value;
    if (fields >> label >> value && label == "Name:" && value.starts_with("gfx") && index-- == 0) {
      value.resize(std::min(value.size(), value.find(':')));
      return value;
    }
  }
#else
  (void)index;
#endif
  return {};
}

std::optional<GpuMemory> rocm_memory(int index) {
  const auto gib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / (uint64_t{1} << 30); };
#ifdef __linux__
  // WSL does not expose AMD VRAM via DRM sysfs. HIP uses the runner's device ordinals.
  if (const auto hip = open_hip()) {
    const auto set_device = reinterpret_cast<int (*)(int)>(dlsym(hip, "hipSetDevice"));
    const auto mem_info = reinterpret_cast<int (*)(size_t*, size_t*)>(dlsym(hip, "hipMemGetInfo"));
    size_t free = 0, total = 0;
    if (set_device && mem_info && set_device(index) == 0 && mem_info(&free, &total) == 0 && total && free <= total) {
      return GpuMemory{gib(free), gib(total)};
    }
  }
  std::error_code error;
  std::vector<fs::path> cards;
  for (const auto& entry : fs::directory_iterator("/sys/class/drm", error)) {
    const auto name = entry.path().filename().string();
    if (name.starts_with("card") && name.find('-', 4) == std::string::npos) cards.push_back(entry.path());
  }
  std::sort(cards.begin(), cards.end());
  for (const auto& card : cards) {
    const auto device = card / "device";
    std::string vendor;
    uint64_t total = 0, used = 0;
    if (std::ifstream(device / "vendor") >> vendor && vendor == "0x1002" &&
        std::ifstream(device / "mem_info_vram_total") >> total &&
        std::ifstream(device / "mem_info_vram_used") >> used && total >= used && index-- == 0) {
      return GpuMemory{gib(total - used), gib(total)};
    }
  }
#else
  (void)index;
#endif
  return {};
}

// The whole memory of a Radeon card, also while another program uses it.
std::optional<double> rocm_total_memory(int index) {
#ifdef __linux__
  if (const auto hip = open_hip()) {
    const auto get_device = reinterpret_cast<int (*)(int*, int)>(dlsym(hip, "hipDeviceGet"));
    const auto total_memory = reinterpret_cast<int (*)(size_t*, int)>(dlsym(hip, "hipDeviceTotalMem"));
    int device = 0;
    size_t total = 0;
    if (get_device && total_memory && get_device(&device, index) == 0 && total_memory(&total, device) == 0 && total) {
      return static_cast<double>(total) / (uint64_t{1} << 30);
    }
  }
#else
  (void)index;
#endif
  return {};
}

json param_value(const Param& param, const Assignment& option) {
  if (param.type == "str" || param.type == "string" || param.type == "enum") return option.value;
  if (param.type == "bool" || param.type == "boolean") {
    if (option.value == "true" || option.value == "1") return true;
    if (option.value == "false" || option.value == "0") return false;
  } else {
    auto value = json::parse(option.value, nullptr, false);
    if (!value.is_discarded()) return value;
  }
  return option.value;
}

std::string first_input_role(const Model& model) {
  for (const auto& [role, spec] : model.inputs.items()) {
    if (spec.is_object() && spec.value("main", false)) return role;
  }
  return {};
}

std::string input_roles_hint(const Model& model) {
  std::vector<std::string> roles;
  for (const auto& [role, spec] : model.inputs.items()) roles.push_back(role);
  if (roles.empty()) return "see: multimodal show " + model.id;
  return "valid input roles: " + joined(roles);
}

std::optional<GpuMemory> gpu_memory(const Device& device) {
  return device.backend == "cuda" ? cuda_memory(device.index)
         : device.backend == "rocm" ? rocm_memory(device.index) : std::nullopt;
}

// Main memory in bytes, or 0. On Apple Silicon the GPU shares it.
std::uint64_t total_ram() {
#if defined(_WIN32)
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof(memory);
  return GlobalMemoryStatusEx(&memory) ? memory.ullTotalPhys : 0;
#elif defined(__APPLE__)
  std::uint64_t bytes = 0;
  std::size_t size = sizeof(bytes);
  return sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 ? bytes : 0;
#else
  auto bytes = static_cast<std::uint64_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
  // The limit of a container, when it has one (cgroup v2, then v1).
  for (const auto* file : {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
    if (std::uint64_t limit = 0; std::ifstream(file) >> limit && limit) bytes = std::min(bytes, limit);
  }
  return bytes;
#endif
}

// What runs the models: the graphics card, or the processor. Falls back to the backend's name.
std::string hardware_name(const Device& device) {
  std::string name;
  if (device.backend == "cuda") {
    name = cuda_value("name", device.index);
#if defined(__APPLE__)
  } else {
    char brand[128] = {};
    std::size_t size = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0) name = brand;
#elif defined(__linux__)
  } else if (device.backend == "rocm") {
    char card[256] = {};
    const auto hip = open_hip();
    const auto card_name = hip ? reinterpret_cast<int (*)(char*, int, int)>(dlsym(hip, "hipDeviceGetName")) : nullptr;
    if (card_name && card_name(card, sizeof(card), device.index) == 0) name = card;
  } else {
    std::ifstream info("/proc/cpuinfo");
    for (std::string row; name.empty() && std::getline(info, row);) {
      if (row.starts_with("model name")) name = row.substr(std::min(row.size(), row.find(": ") + 2));
    }
#endif
  }
  return name.empty() ? device.label : name;
}

}  // namespace

CliOptions parse_cli(int argc, char** argv) {
  CliOptions options;
  if (argc < 2) usage("missing command");
  options.command = argv[1];
  if (options.command == "--help" || options.command == "-h") {
    options.help = true;
    return options;
  }
  if (options.command == "--version") {
    if (argc > 2) usage("--version takes no other arguments");
    return options;
  }
  const bool run = options.command == "run";
  const bool serve = options.command == "serve";
  const bool list = options.command == "list";
  const bool stop = options.command == "stop";
  const bool router = stop || options.command == "ps";  // talks to a running serve
  const bool model_command = run || options.command == "pull" || options.command == "rm" ||
                             options.command == "show";
  if (!model_command && !serve && !list && !router && options.command != "mcp") usage("unknown command '" + options.command + "'");
  bool literal = false;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    const auto next = [&] {
      if (i + 1 == argc || std::string_view(argv[i + 1]).starts_with("--")) usage("missing value for " + arg);
      return std::string(argv[++i]);
    };
    if (!literal && arg == "--") literal = true;
    else if (!literal && (arg == "--help" || arg == "-h")) options.help = true;
    else if (!literal && arg == "--json") options.json = true;
    else if (!literal && (arg == "-q" || arg == "--quiet")) options.quiet = true;
    else if (!literal && (arg == "-v" || arg == "--verbose")) options.verbose = true;
    else if (!literal && list && arg == "--all") options.all = true;
    else if (!literal && (serve || list || (model_command && options.command != "show")) && arg == "--device") {
      options.device = next();
      if (list && !iphone::requested(options.device)) usage("list accepts only --device iphone[:UDID]");
    }
    else if (!literal && (run || serve) && arg == "--offload") options.offload = next();
    else if (!literal && run && (arg == "-o" || arg == "--output")) options.output = next();
    else if (!literal && run && arg == "--task") options.task = next();
    else if (!literal && run && arg == "--stream") options.stream = true;
    else if (!literal && run && arg == "--play") options.play = true;
    else if (!literal && (run || serve) && arg == "--threads") {
      options.threads = number(next(), arg, 1, std::numeric_limits<int>::max());
    } else if (!literal && run && arg == "--in") options.inputs.push_back(assignment(next(), arg));
    else if (!literal && run && arg == "--set") options.params.push_back(assignment(next(), arg));
    else if (!literal && run && (arg == "--seed" || arg == "--steps" || arg == "--size" ||
                                 arg == "--voice" || arg == "--language" || arg == "--instructions" || arg == "--speed")) {
      options.params.push_back({arg.substr(2), next(), arg});
    } else if (!literal && (serve || router) && arg == "--host") options.host = next();
    else if (!literal && (serve || router) && arg == "--port") options.port = number(next(), arg, 1, 65535);
    else if (!literal && serve && arg == "--keep-alive") options.keep_alive = next();
    else if (!literal && serve && arg == "--max-memory") options.max_memory = next();
    else if (!literal && serve && arg == "--models") options.models = next();
    else if (!literal && serve && arg == "--no-ui") options.no_ui = true;
    else if (!literal && arg.starts_with('-') && !(run && arg == "-"))
      usage("unknown option '" + arg + "' for " + options.command);
    else if ((model_command || stop) && options.model.empty()) options.model = arg;
    else if (run && !options.has_positional) {
      options.positional = std::move(arg);
      options.has_positional = true;
    } else if (run) options.more.push_back(std::move(arg));
    else usage("unexpected argument '" + arg + "'");
  }
  if ((model_command || stop) && options.model.empty() && !options.help) usage("missing model for " + options.command);
  if (options.command == "show" && options.model.find(':') != std::string::npos) usage("show expects a model name");
  if (options.quiet) options.verbose = false;
  return options;
}

Device select_device(const std::string& requested, const Model* model, std::string_view tag) {
  const std::string build = build_backend();
  Device result;
  if (iphone::requested(requested)) {
    // The phone's GPU (Metal) when the model has a Metal precision, otherwise its CPU. Catalog CPU options resolve
    // for the phone (6 cores), not for this computer.
    result.phone = requested;
    result.backend = !model || !default_precision(*model, "metal").empty() ? "metal" : "cpu";
    if (model && !tag.empty()) {
      const auto found = model->precisions.find(std::string(tag));
      if (found != model->precisions.end() && !contains(found->second.backends, "metal") &&
          contains(found->second.backends, "cpu")) {
        result.backend = "cpu";
      }
    }
    result.label = std::string("iPhone ") + device_name(result.backend);
    result.name = "iphone";
    // Once per process: serve selects the device on every request thread, and the first call (at startup, before
    // any request thread) is the only write to the process-wide target.
    static std::once_flag phone_target;
    std::call_once(phone_target, [] { set_target_platform(iphone::cpu_platform, iphone::cpu_cores); });
    return result;
  }
  result.backend = requested;
  if (requested.empty()) {
    result.backend = !model || !default_precision(*model, build).empty() ? build : "cpu";
  } else if (const auto colon = requested.find(':'); colon != std::string::npos) {
    result.backend = requested.substr(0, colon);
    if (result.backend == "cuda" || result.backend == "rocm") {
      try {
        result.index = number(std::string_view(requested).substr(colon + 1), "--device index", 0,
                              std::numeric_limits<int>::max());
      } catch (const CliError& error) {
        throw CliError(2, error.what(), error.hint);
      }
    } else {
      result.backend = requested;
    }
  }
  if (result.backend != "cpu" && result.backend != "cuda" && result.backend != "rocm" && result.backend != "metal") {
    throw CliError(2, "invalid device '" + requested + "'", "use --device cpu, cuda:N, rocm:N, metal or iphone");
  }
  if (result.backend != "cpu" && result.backend != build) {
    throw CliError(2, device_name(result.backend) + " is not available in this package (" +
                       device_name(build) + " build)",
                   "install the " + result.backend + " package or use --device cpu");
  }
  result.label = device_name(result.backend);
  result.name = result.backend;
  if (result.backend == "cuda" || result.backend == "rocm") {
    result.name += ":" + std::to_string(result.index);
  }
  return result;
}

std::string inputs_hint(const Model& model) {
  return input_roles_hint(model) + ". See: multimodal show " + model.id + " for accepted file types";
}

json offload_value(const std::string& value) {
  if (value.empty()) return nullptr;
  if (value == "auto" || value == "none") return value;
  const auto units = value.find_first_not_of("0123456789.");
  if (units == std::string::npos) usage("invalid offload size '" + value + "'", "use --offload auto, none or a size such as 8GB");
  std::string unit = value.substr(units);
  for (auto& ch : unit) if (ch >= 'a' && ch <= 'z') ch += 'A' - 'a';
  std::istringstream amount(value.substr(0, units));
  amount.imbue(std::locale::classic());
  double quantity = 0;
  amount >> quantity;
  constexpr double bytes_per_mib = 1024 * 1024;
  const double multiplier = unit == "GB" ? 1e9 / bytes_per_mib
                          : unit == "MB" ? 1e6 / bytes_per_mib
                          : unit == "KB" ? 1e3 / bytes_per_mib
                          : unit == "G" || unit == "GIB" ? 1024
                          : unit == "M" || unit == "MIB" ? 1
                          : unit == "K" || unit == "KIB" ? 1.0 / 1024 : 0;
  const double mib = std::floor(quantity * multiplier);
  if (!amount || !amount.eof() || mib < 1 || mib >= static_cast<double>(INT64_MAX)) {
    usage("invalid offload size '" + value + "'", "use --offload auto, none or a size such as 8GB");
  }
  return {{"device_budget_mib", static_cast<int64_t>(mib)}};
}

namespace {

// The GPU behind a device index does not change while the process runs, so probe it once (serve asks per request).
struct Architecture {
  std::optional<std::pair<int, int>> capability;
  std::string gfx;
};

Architecture device_architecture(const Device& device) {
  static std::mutex mutex;
  static std::map<std::pair<std::string, int>, Architecture> seen;
  const std::lock_guard lock(mutex);
  const auto key = std::pair{device.backend, device.index};
  if (const auto it = seen.find(key); it != seen.end()) return it->second;
  Architecture found;
  if (device.backend == "cuda") found.capability = cuda_capability(device.index);
  if (device.backend == "rocm") found.gfx = rocm_gfx(device.index);
  return seen.emplace(key, std::move(found)).first->second;
}

// Whether a precision's GPU architecture requirement holds; unknown when the probe found nothing.
std::optional<bool> architecture_fits(const Precision& precision, const Device& device) {
  if (device.backend == "cuda" && precision.cuda_min_compute_capability) {
    const auto capability = device_architecture(device).capability;
    if (!capability) return {};
    return *capability >= *precision.cuda_min_compute_capability;
  }
  if (device.backend == "rocm" && !precision.rocm_gfx.empty()) {
    const auto gfx = device_architecture(device).gfx;
    if (gfx.empty()) return {};
    return contains(precision.rocm_gfx, gfx);
  }
  return true;
}

}  // namespace

const std::vector<Choice>& device_choices() {
  static const std::vector<Choice> choices = [] {
    const auto build = build_backend();
    const auto set = [](const char* name) { return std::getenv(name) != nullptr; };
    std::vector<Choice> found;
    // With a list of visible GPUs set, a chosen GPU's runner would get a list that replaces it, so no GPU is offered.
    if (build == "cuda" && !set("CUDA_VISIBLE_DEVICES")) {
      const auto& cards = cuda_uuids();
      for (int i = 0; i < static_cast<int>(cards.size()); ++i) {
        const Device device{"cuda", "CUDA", "cuda:" + std::to_string(i), i};
        const auto memory = cuda_memory(i);
        found.push_back({device.name, hardware_name(device), cards[i], memory ? memory->total : 0});
      }
    }
#ifdef __linux__
    const bool rocm = build == "rocm" && !set("HIP_VISIBLE_DEVICES") && !set("ROCR_VISIBLE_DEVICES") &&
                      !set("CUDA_VISIBLE_DEVICES") && !set("GPU_DEVICE_ORDINAL");
    if (const auto hip = rocm ? open_hip() : nullptr) {
      const auto count = reinterpret_cast<int (*)(int*)>(dlsym(hip, "hipGetDeviceCount"));
      for (int i = 0, total = 0; count && count(&total) == 0 && i < total; ++i) {
        const Device device{"rocm", "ROCm", "rocm:" + std::to_string(i), i};
        found.push_back({device.name, hardware_name(device), std::to_string(i), rocm_total_memory(i).value_or(0)});
      }
    }
#endif
    if (build == "metal") found.push_back({"metal", hardware_name({"metal", "Metal", "metal"}), ""});
    found.push_back({"cpu", hardware_name({"cpu", "CPU", "cpu"}), ""});
    return found;
  }();
  return choices;
}

Device chosen_device(const std::string& requested) {
  if (iphone::requested(requested)) throw CliError(2, "a request cannot choose an iPhone", "leave out device");
  auto device = select_device(requested);
  const auto& choices = device_choices();
  const auto found = std::find_if(choices.begin(), choices.end(),
                                  [&](const Choice& choice) { return choice.id == device.name; });
  if (found == choices.end()) {
    std::vector<std::string> ids;
    for (const auto& choice : choices) ids.push_back(choice.id);
    throw CliError(2, "this computer has no device '" + requested + "'", "use " + joined(ids, " or "));
  }
  // A runner goes to the first GPU by itself. Another GPU is the only one its runner sees, because the video runners
  // take no GPU number.
  if (device.backend != "cpu" && device.index > 0) device.visible = found->uuid;
  return device;
}

bool runs_on(const Precision& precision, const Device& device) {
  std::error_code error;
  return contains(precision.backends, device.backend) && architecture_fits(precision, device) != false &&
         fs::is_regular_file(runner_binary(precision.runner, device.backend), error);
}

const Precision& select_precision(const Model& model, std::string_view tag, const Device& device,
                                  std::string_view display_id) {
  const auto preferred = default_precision(model, device.backend);
  const auto chosen = tag.empty() ? preferred : std::string(tag);
  const auto found = model.precisions.find(chosen);
  if (found != model.precisions.end() && contains(found->second.backends, device.backend)) {
    // A platform-limited default (such as kt2n for KittenTTS 2) gives way to the general default on a GPU that is
    // known not to meet its architecture requirement; an explicit precision is never replaced.
    if (tag.empty() && found->second.backend_platforms.contains(device.backend) &&
        architecture_fits(found->second, device) == false) {
      for (const auto& [name, precision] : model.precisions) {
        if (name != chosen && contains(precision.default_on, device.backend) &&
            architecture_fits(precision, device) != false)
          return precision;
      }
    }
    return found->second;
  }
  std::vector<std::string> available;
  if (!preferred.empty()) available.push_back(preferred + " (default)");
  for (const auto& [name, precision] : model.precisions) {
    if (name != preferred && contains(precision.backends, device.backend)) available.push_back(name);
  }
  auto label = std::string(display_id.empty() ? model.id : display_id);
  if (!tag.empty()) label += ":" + std::string(tag);
  const Precision* elsewhere = found != model.precisions.end() ? &found->second : nullptr;
  if (tag.empty() && !elsewhere) {
    for (const auto& [name, precision] : model.precisions)
      if (precision.cpu_elsewhere) elsewhere = &precision;
  }
  if (elsewhere && device.backend == "cpu" && elsewhere->cpu_elsewhere) {
    throw CliError(2, label + " runs on CPU only on " + joined(elsewhere->cpu_platforms),
                   available.empty() ? "see: multimodal show " + model.id : "available here: " + joined(available));
  }
  const Precision* gated = found != model.precisions.end() ? &found->second : nullptr;
  if (tag.empty() && !gated) {
    for (const auto& [name, precision] : model.precisions)
      if (precision.backend_platforms.contains(device.backend)) gated = &precision;
  }
  if (gated && !contains(gated->backends, device.backend)) {
    if (const auto limit = gated->backend_platforms.find(device.backend); limit != gated->backend_platforms.end()) {
      throw CliError(2, label + " runs on " + device.label + " only on " + joined(limit->second),
                     available.empty() ? "use --device cpu" : "available here: " + joined(available));
    }
  }
  // A Radeon PC falls back to the CPU for a model that has no version for Radeon: name the GPU the model needs instead.
  if (device.backend != "cuda" && std::all_of(model.precisions.begin(), model.precisions.end(), [](const auto& entry) {
        return entry.second.backends == std::vector<std::string>{"cuda"};
      })) {
    throw CliError(2, model.id + " needs an NVIDIA GPU", "see: multimodal show " + model.id);
  }
  throw CliError(2, label + " is not available on " + device.label,
                 available.empty() ? "see: multimodal show " + model.id : "available here: " + joined(available));
}

void check_phone_precision(const Model& model, const Precision& precision, const Device& device,
                           std::string_view display_id) {
  if (device.phone.empty()) return;
  // Converted models run from a folder this computer converted them into; the phone receives release files only.
  if (needs_conversion(model, precision)) {
    throw CliError(2, std::string(display_id) + ":" + precision.tag + " does not run on the iPhone",
                   "it is converted from its original weights on a computer and runs there: see multimodal show " +
                       model.id);
  }
  if (contains(precision.backends, "metal")) return;
  // The iPhone app embeds the runner that each model's Metal precisions use. A model's CPU-only precisions can need a
  // different plugin (Kokoro's bf16/f16/q4_k use the native kokoro plugin; the app has kokoro-ggml), so they are
  // refused before any weights move. Models without a Metal precision run on the phone's CPU.
  std::vector<std::string> metal;
  for (const auto& [tag, candidate] : model.precisions)
    if (contains(candidate.backends, "metal")) metal.push_back(std::string(display_id) + ":" + tag);
  if (metal.empty()) return;
  throw CliError(2, std::string(display_id) + ":" + precision.tag + " does not run on the iPhone",
                 "on the iPhone " + std::string(display_id) + " runs on the GPU: use " + joined(metal, " or "));
}

void check_architecture(const Model& model, const Precision& precision, const Device& device,
                        std::string_view display_id) {
  check_phone_precision(model, precision, device, display_id);
  if (!runner_installed(precision.runner, device.backend, device.phone)) {
    throw CliError(2, std::string(display_id) + ":" + precision.tag + " cannot run here: this installation has no " +
                          precision.runner + " runner",
                   "see what runs here with: multimodal list --all");
  }
  const bool cuda = device.backend == "cuda" && precision.cuda_min_compute_capability.has_value();
  const bool rocm = device.backend == "rocm" && !precision.rocm_gfx.empty();
  if (!cuda && !rocm) return;

  const auto architecture = device_architecture(device);
  const auto capability = architecture.capability;
  const auto gfx = architecture.gfx;
  const auto compatible = [&](const Precision& candidate) {
    return contains(candidate.backends, device.backend) && architecture_fits(candidate, device) == true;
  };
  if (compatible(precision)) return;

  const std::string id(display_id);
  std::vector<std::string> alternatives;
  for (const auto& [tag, candidate] : model.precisions) {
    if (compatible(candidate)) alternatives.push_back(id + ":" + tag + " --device " + device.name);
  }
  if (const auto cpu = default_precision(model, "cpu"); !cpu.empty()) {
    alternatives.push_back(id + ":" + cpu + " --device cpu");
  }
  const auto format_capability = [](const std::pair<int, int>& cc) {
    return std::to_string(cc.first) + "." + std::to_string(cc.second);
  };
  const auto required = cuda ? "CUDA compute capability " + format_capability(*precision.cuda_min_compute_capability) + "+"
                             : "ROCm GPU architecture " + joined(precision.rocm_gfx, " or ");
  const auto detected = capability ? format_capability(*capability) : gfx;
  const auto detail = detected.empty() ? "; could not determine the architecture of " + device.name
                                       : "; " + device.name + " has " + detected;
  const auto hint = alternatives.empty() ? "use a " + device.label + " device that meets this requirement"
                                         : "try " + joined(alternatives, " or ");
  throw CliError(2, id + ":" + precision.tag + " requires " + required + detail, hint);
}

std::optional<RunnerError> phone_memory_error(const RunnerError& error, const Model& model, const Precision& precision,
                                              const fs::path& files_dir, std::string_view display_id) {
  std::string text = error.what();
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (error.load_failure != RunnerError::LoadFailure::out_of_memory && text.find("out of memory") == std::string::npos &&
      text.find("bad_alloc") == std::string::npos && text.find("address space") == std::string::npos)
    return std::nullopt;
  // The app's limit, as the runner app reported it in its status (copied into the runner log).
  double limit_gib = 0;
  if (std::ifstream log(error.log_path); log) {
    std::string line;
    while (std::getline(log, line)) {
      const auto at = line.find("\"memory_limit_mib\":");
      if (at != std::string::npos) limit_gib = std::atof(line.c_str() + at + 19) / 1024.0;
    }
  }
  const auto weights_gib = [&](const Precision& candidate) {
    std::uintmax_t bytes = 0;
    for (const auto& file : candidate.files) {
      std::error_code ignored;
      const auto size = fs::file_size(files_dir / file, ignored);
      if (!ignored) bytes += size;
    }
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
  };
  const double weights = weights_gib(precision);
  const double need = std::max(weights, precision.memory_gb);
  const std::string id(display_id);
  const bool stopped_at_limit = text.find("stopped the runner app at its memory limit") != std::string::npos;
  std::string message = id + ":" + precision.tag;
  if (need > 0 && limit_gib > 0 && need > limit_gib) {
    message += " needs about " + format_memory_gb(need) + " but this iPhone allows the app " + format_memory_gb(limit_gib);
  } else if (stopped_at_limit) {
    message += " ran out of memory: iOS stopped the runner app at its " +
               (limit_gib > 0 ? format_memory_gb(limit_gib) + " " : std::string()) + "limit";
  } else {
    // The model fits the app's limit, so a failed allocation is not an ordinary out-of-memory: keep the runner's own
    // error so the cause stays visible.
    std::string detail = "unexpected allocation failure";
    if (weights > 0) detail += "; the weights are " + format_memory_gb(weights);
    if (limit_gib > 0) detail += (weights > 0 ? " and" : ";") + std::string(" this iPhone allows the app ") + format_memory_gb(limit_gib);
    return RunnerError(std::string(error.what()) + " (" + detail + ")", error.log_path,
                       "this is a bug in the model's iPhone runner, not a model too large for the phone; send the runner "
                       "log named below", RunnerError::LoadFailure::out_of_memory);
  }
  // Smaller precisions that run on the phone (Metal or CPU), smallest known footprint first.
  std::vector<std::pair<double, std::string>> smaller;
  for (const auto& [tag, candidate] : model.precisions) {
    if (tag == precision.tag || candidate.source == "convert") continue;
    if (!contains(candidate.backends, "metal") && !contains(candidate.backends, "cpu")) continue;
    const double size = std::max(weights_gib(candidate), candidate.memory_gb);
    if (size > 0 && size < need && (limit_gib <= 0 || size < limit_gib)) smaller.emplace_back(size, id + ":" + tag);
  }
  std::sort(smaller.begin(), smaller.end());
  std::vector<std::string> names;
  for (const auto& [size, name] : smaller) names.push_back(name);
  std::string hint = names.empty()
      ? "try a smaller precision if " + id + " has one (see: multimodal show " + id + "), or run it on a computer"
      : "try a smaller precision: " + joined(names, " or ");
  return RunnerError(message, error.log_path, std::move(hint), RunnerError::LoadFailure::out_of_memory);
}

void set_offload(json& entry, const json& offload, const Device& device) {
  if (!offload.is_null()) entry["options"]["offload"] = offload;
  if (entry.at("backend") != "edge-wan" || device.backend != "rocm" || (!offload.is_null() && offload != "auto")) return;
  const auto card = rocm_total_memory(device.index);
  std::error_code error;
  const auto gib = [&](const char* asset) {
    const auto bytes = fs::file_size(utf8_path(entry.at("assets").at(asset).get_ref<const std::string&>()), error);
    return error ? 0.0 : static_cast<double>(bytes) / (uint64_t{1} << 30);
  };
  const double transformer = gib("diffusion"), decoder = gib("vae");
  const double budget = entry.value("options", json::object()).value("max_vram_gb", 21.0);
  if (!card || !transformer || !decoder || !wan_loads_by_phase(transformer, decoder, *card, budget)) return;
  entry["options"]["stage_weights"] = true;
  entry["options"].erase("offload");
}

json system_info(const Device& device, const fs::path& home) {
  const auto gb = [](double bytes) { return std::round(bytes / 1e7) / 100; };
  // The hardware does not change while the server runs, and asking the driver takes a moment.
  static const json hardware = [&] {
    json result = {{"device", {{"id", device.name}, {"name", device.label}}}};
    if (!device.phone.empty()) return result;
    result["device"]["name"] = hardware_name(device);
    if (const auto memory = gpu_memory(device)) result["device"]["memory_gb"] = gb(memory->total * gib_in_gb * 1e9);
    if (const auto ram = total_ram()) result["ram_gb"] = gb(static_cast<double>(ram));
    for (const auto& choice : device_choices()) {
      json one = {{"id", choice.id}, {"name", choice.name}};
      if (choice.memory_gb > 0) one["memory_gb"] = gb(choice.memory_gb * gib_in_gb * 1e9);
      result["devices"].push_back(std::move(one));
    }
    return result;
  }();
  auto result = hardware;
  std::error_code error;
  auto existing = home / "models";  // may be a link to another disk
  while (!fs::exists(existing, error) && existing.has_relative_path()) existing = existing.parent_path();
  if (const auto disk = fs::space(existing, error); !error) result["disk_free_gb"] = gb(static_cast<double>(disk.available));
  std::uintmax_t used = 0;
  bool complete = true;
  for (const auto* folder : {"models", "converted"}) {
    fs::recursive_directory_iterator it(home / folder, error), end;
    for (; !error && it != end; it.increment(error)) {
      std::error_code gone;  // a download may rename a file meanwhile
      const auto bytes = it->is_regular_file(gone) ? it->file_size(gone) : 0;
      if (!gone) used += bytes;
    }
    complete &= !error || error == std::errc::no_such_file_or_directory;
  }
  if (complete) result["models_gb"] = gb(static_cast<double>(used));
  return result;
}

void warn_low_memory(const Model& model, const Precision& precision, const Device& device, const std::string& offload,
                     std::string_view display_id) {
  const auto required = minimum_memory_gb(precision, device.backend);
  if ((!offload.empty() && offload != "none") || required <= 0) return;
  const auto memory = gpu_memory(device);
  if (!memory || memory->free >= required) return;
  const std::string id(display_id);
  const auto preferred = default_precision(model, device.backend);
  std::vector<std::string> alternatives;
  for (const auto& [tag, candidate] : model.precisions) {
    const auto estimate = minimum_memory_gb(candidate, device.backend);
    if (estimate > 0 && estimate <= memory->free && contains(candidate.backends, device.backend)) {
      if (tag == preferred) alternatives.insert(alternatives.begin(), id + ":" + tag + " (default)");
      else alternatives.push_back(id + ":" + tag);
    }
  }
  if (model.kind == "video" || alternatives.empty()) alternatives.push_back("--offload auto");
  std::cerr << "warning: " << id << ':' << precision.tag << " needs about " << format_memory_gb(required)
            << " and this GPU has " << format_memory_gb(memory->free) << " free (try "
            << joined(alternatives, " or ") << ")\n";
}

std::string model_hint(const Catalog& catalog, std::string_view query) {
  std::vector<std::string> matches;
  if (query == "qwen3-tts" && catalog.find("qwen3-tts-custom")) {
    matches = {"qwen3-tts-custom", "qwen3-tts-base"};
  } else {
    for (const auto* model : catalog.all()) {
      if (model->id.starts_with(query)) matches.push_back(model->id);
      if (matches.size() == 2) break;
    }
  }
  return matches.empty() ? "see: multimodal list" : "did you mean " + joined(matches, " or ") + "? See: multimodal list";
}

std::string params_hint(const Model& model) {
  std::vector<std::string> keys;
  for (const auto& [name, param] : model.params) keys.push_back(name);
  return keys.empty() ? "see: multimodal show " + model.id : "valid --set keys: " + joined(keys);
}

json parse_params(const Model& model, const std::vector<Assignment>& options) {
  json result = json::object();
  auto assign = [&](const std::string& key, const Assignment& option) {
    const auto param = model.params.find(key);
    if (param == model.params.end()) {
      const auto label = option.flag == "--set" ? "--set key '" + key + "'" : option.flag;
      usage(label + " is not supported by " + model.id, params_hint(model));
    }
    if (result.contains(key)) usage("option '" + key + "' was specified more than once", params_hint(model));
    result[key] = param_value(param->second, option);
  };
  for (const auto& option : options) {
    if (option.flag == "--set") {
      std::string key = option.name;
      if (!model.params.contains(key)) {
        if (key == "ref_text" && model.params.contains("reference_text")) key = "reference_text";
        else if (key == "x_vector_only" && model.params.contains("x_vector_only_mode")) key = "x_vector_only_mode";
        else if (key == "guidance" && model.params.contains("guidance_scale")) key = "guidance_scale";
        else if (key == "negative" && model.params.contains("negative_prompt")) key = "negative_prompt";
        else key = param_name(model, key);
      }
      assign(key, option);
      continue;
    }
    const auto direct = std::find_if(model.params.begin(), model.params.end(), [&](const auto& key_param) {
      return key_param.second.flag == option.flag;
    });
    if (direct != model.params.end()) assign(direct->first, option);
    else if (option.flag == "--size" && !model.params.contains("size") &&
             model.params.contains("width") && model.params.contains("height")) {
      const auto separator = option.value.find('x');
      if (separator == std::string::npos) usage("--size expects WxH");
      assign("width", {"width", option.value.substr(0, separator), option.flag});
      assign("height", {"height", option.value.substr(separator + 1), option.flag});
    } else assign(option.name, option);
  }
  if (result.contains("size") && (result.contains("width") || result.contains("height"))) {
    usage("--size cannot be combined with width or height", params_hint(model));
  }
  return result;
}

std::size_t sentence_end(std::string_view text) {
  const auto space = [&](std::size_t i) {
    return i < text.size() && std::string_view(" \t\r\n\f\v").find(text[i]) != std::string_view::npos;
  };
  for (std::size_t i = 0; i < text.size();) {
    const auto [c, length] = code_point(text, i);
    std::size_t end = i + length;
    bool ends = false;
    if (c == '\n') {  // an empty line ends a paragraph
      auto next = end;
      while (next < text.size() && (text[next] == ' ' || text[next] == '\t' || text[next] == '\r')) ++next;
      ends = next < text.size() && text[next] == '\n';
    } else {
      // Full stops of Chinese and Japanese (which put no space after them), Arabic, Urdu, Hindi, Armenian, Amharic,
      // Burmese and Khmer have no other use. ".", "!", "?" and "..." also sit inside numbers and names.
      const bool stop = c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == 0xFF0E || c == 0xFF61 || c == 0x061F ||
                        c == 0x06D4 || c == 0x0964 || c == 0x0965 || c == 0x0589 || c == 0x1362 || c == 0x104B || c == 0x17D4;
      const bool mark = c == '.' || c == '!' || c == '?' || c == 0x2026;
      if (stop || mark) {
        while (end < text.size()) {  // closing quotes and brackets belong to the sentence
          const auto [next, size] = code_point(text, end);
          if (next != '"' && next != '\'' && next != ')' && next != ']' && next != '*' && next != '_' && next != 0xBB &&
              next != 0x2019 && next != 0x201D && next != 0x300D && next != 0x300F && next != 0xFF09) break;
          end += size;
        }
        auto after = end;
        while (space(after)) ++after;
        const bool lowercase = after < text.size() && text[after] >= 'a' && text[after] <= 'z';
        ends = stop || (space(end) && !lowercase && !(c == '.' && abbreviation(text.substr(0, i))));
      }
    }
    if (ends) {
      while (space(end)) ++end;
      // "..." or "* * *" alone has nothing to say: it goes with what follows.
      if (speakable(text.substr(0, end))) return end;
    }
    i += length;
  }
  return 0;
}

struct SentenceInput::Shared {
  std::mutex mutex;
  std::condition_variable changed;
  std::string text;
  bool ended = false, too_long = false;
};

std::string SentenceInput::next() {
  if (!shared_) {
    shared_ = std::make_shared<Shared>();
    // Detached: a read that waits cannot be cancelled, and it ends with the process.
    std::thread([shared = shared_] {
      char buffer[4096];
      std::size_t total = 0;
      for (bool ended = false; !ended;) {
        // Not std::cin, which waits until the whole buffer is full.
#ifdef _WIN32
        const auto got = _read(0, buffer, static_cast<unsigned>(sizeof buffer));
#else
        const auto got = ::read(0, buffer, sizeof buffer);
        if (got < 0 && errno == EINTR) continue;
#endif
        const std::lock_guard lock(shared->mutex);
        if (got > 0) {
          shared->text.append(buffer, static_cast<std::size_t>(got));
          total += static_cast<std::size_t>(got);
        }
        shared->too_long = total > 25 * 1024 * 1024;
        ended = shared->ended = got <= 0 || shared->too_long;
        shared->changed.notify_all();
      }
    }).detach();
  }
  std::unique_lock lock(shared_->mutex);
  while (!stop_()) {
    if (shared_->too_long) usage("standard input exceeds 25 MiB");
    auto end = sentence_end(shared_->text);
    // What is left at the end is spoken too, unless it is only punctuation after earlier sentences.
    if (!end && shared_->ended && (!said_ || speakable(shared_->text))) end = shared_->text.size();
    if (end) {
      auto sentence = shared_->text.substr(0, end);
      shared_->text.erase(0, end);
      said_ = true;
      return sentence;
    }
    if (shared_->ended) break;
    shared_->changed.wait_for(lock, std::chrono::milliseconds(50));
  }
  return {};
}

std::string prepare_inputs(const Model& model, const CliOptions& options, json& inputs, SentenceInput* live) {
  auto add = [&](const std::string& role, const std::string& value) {
    if (!model.inputs.contains(role)) usage("input role '" + role + "' is not supported by " + model.id, input_roles_hint(model));
    std::error_code error;
    if (!fs::is_regular_file(utf8_path(value), error)) usage("cannot read input file '" + value + "'", "provide an existing file for " + role);
    if (!inputs.contains(role)) {
      inputs[role] = value;
      return;
    }
    const auto& definition = model.inputs.at(role);
    if (definition.value("max_items", 0) <= 1 && !definition.value("multiple", false)) {
      usage("input role '" + role + "' was specified more than once", input_roles_hint(model));
    }
    auto& files = inputs[role];
    if (!files.is_array()) files = json::array({files});
    files.push_back(value);
  };
  for (const auto& input : options.inputs) {
    const auto role = input.name == "audio" && !model.inputs.contains("audio") &&
                      model.inputs.contains("audio_reference") ? "audio_reference" : input.name;
    add(role, input.value);
  }
  const auto role = first_input_role(model);
  // "-" and /dev/stdin are the text itself, and so is piped input when a speech model gets no text.
  // Never in a run that `multimodal mcp` started: its standard input only says when to stop, and is read elsewhere.
  const bool from_stdin = model.kind != "transcription" && !std::getenv("MULTIMODAL_MCP_CALL") &&
      (options.positional == "-" || options.positional == "/dev/stdin" ||
       (!options.has_positional && model.kind == "speech" && !inputs.contains(role) && stdin_piped()));
  if (from_stdin) {
    if (inputs.contains(role)) usage("input role '" + role + "' already has a file", input_roles_hint(model));
    auto text = live ? live->next() : read_stdin();
    if (model.kind != "speech") {  // the caller checks speech text, which may also come from a file
      if (text.find_first_not_of(" \t\r\n\f\v") == std::string::npos)
        usage(model.id + " needs a prompt", "pipe nonblank text");
      try {
        static_cast<void>(json(text).dump());
      } catch (const json::exception&) {
        usage(model.id + " needs UTF-8 text", "save or convert the text as UTF-8");
      }
    }
    return text;
  }
  if (options.positional.empty()) return {};
  std::error_code error;
  if (fs::is_regular_file(utf8_path(options.positional), error)) {
    if (role.empty()) usage(model.id + " has no main input file role", input_roles_hint(model));
    add(role, options.positional);
    return {};
  }
  if (model.kind == "transcription") {
    usage("cannot read input file '" + options.positional + "'", "provide an existing audio file");
  }
  if (!role.empty() && names_file(options.positional, model.inputs.at(role))) {
    usage("cannot read input file '" + options.positional + "'", "provide an existing file for " + role);
  }
  if (!role.empty() && inputs.contains(role)) usage("input role '" + role + "' already has a file", input_roles_hint(model));
  return options.positional;
}

std::string resolve_task(const Model& model, const CliOptions& options, const json& inputs) {
  if (!options.task.empty()) return options.task;
  if (inputs.contains("ref_audio") && contains(model.tasks, "clone")) return "clone";
  if (model.tasks.empty()) return {};
  std::string preferred = model.kind == "speech" ? "tts" : "transcribe";
  if (model.kind == "image") preferred = inputs.contains("image") ? "i2i" : "t2i";
  if (model.kind == "video") {
    if (inputs.contains("audio_reference") || inputs.contains("audio")) preferred = "a2v";
    else if (inputs.contains("end_image")) preferred = inputs.contains("image") ? "flf2v" : "e2v";
    else preferred = inputs.contains("image") ? "i2v" : "t2v";
  }
  return contains(model.tasks, preferred) ? preferred : model.tasks.front();
}

}  // namespace mm
