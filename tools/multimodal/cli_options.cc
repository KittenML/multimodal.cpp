#include "cli_options.h"
#include "download.h"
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
#include <utility>

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include "vc/posix_process.h"
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

#ifdef __linux__
#include <dlfcn.h>
#if defined(__GLIBC__)
#include <gnu/libc-version.h>
#endif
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

// How many letters to add, remove or change to turn one name into the other.
std::size_t edits(std::string_view a, std::string_view b) {
  std::vector<std::size_t> row(b.size() + 1);
  for (std::size_t j = 0; j <= b.size(); ++j) row[j] = j;
  for (std::size_t i = 1; i <= a.size(); ++i) {
    std::size_t diagonal = row[0];
    row[0] = i;
    for (std::size_t j = 1; j <= b.size(); ++j) {
      const auto above = row[j];
      row[j] = std::min({above + 1, row[j - 1] + 1, diagonal + (a[i - 1] != b[j - 1])});
      diagonal = above;
    }
  }
  return row.back();
}

// The commands one slip away from what was typed: a letter more, less or other, or two letters swapped.
std::string command_hint(std::string typed) {
  std::string found;
  if (typed.size() >= 3 && typed.size() <= 8) {
    for (const std::string_view name : {"run", "listen", "pull", "list", "show", "rm", "serve", "ps", "stop", "mcp", "ui"}) {
      bool close = edits(typed, name) == 1;
      for (std::size_t i = 1; !close && i < typed.size(); ++i) {
        auto swapped = typed;
        std::swap(swapped[i - 1], swapped[i]);
        close = swapped == name;
      }
      if (close) found += (found.empty() ? "did you mean multimodal " : " or multimodal ") + std::string(name);
    }
  }
  return found.empty() ? "see: multimodal --help" : found + "? See: multimodal --help";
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

// An origin as a browser sends it: scheme://host[:port] with no path. "*" and "null" would let any page in.
std::string exact_origin(std::string origin) {
  const auto scheme = origin.find("://");
  if (scheme == 0 || scheme == std::string::npos || scheme + 3 == origin.size() ||
      origin.find_first_of("/?#* ", scheme + 3) != std::string::npos)
    usage("--allow-origin takes one origin, not '" + origin + "'",
          "give it as the browser sends it, such as chrome-extension://ID or https://app.example.com");
  // A browser writes a web address in lower case and leaves out its usual port.
  if (origin.starts_with("http://") || origin.starts_with("https://") || origin.starts_with("HTTP")) {
    std::transform(origin.begin(), origin.end(), origin.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const std::string_view usual = origin.starts_with("https://") ? ":443" : ":80";
    if (origin.ends_with(usual)) origin.resize(origin.size() - usual.size());
  }
  return origin;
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

#if defined(__APPLE__)
// Whether Metal's GPU has SIMD-group reduction, asked as ggml asks it (ggml-metal-device.m): Apple7 or Metal3. Its
// kernels need it. Metal is loaded here, so that the command does not link it. True when Metal cannot be loaded.
// CoreGraphics is loaded too, as the runners have it: without it Metal may give a command-line program no GPU.
bool metal_has_simd_reduction() {
  dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_LAZY);
  void* const metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
  void* const objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY);
  if (!metal || !objc) return true;
  const auto create = reinterpret_cast<void* (*)()>(dlsym(metal, "MTLCreateSystemDefaultDevice"));
  const auto selector = reinterpret_cast<void* (*)(const char*)>(dlsym(objc, "sel_registerName"));
  const auto send = reinterpret_cast<bool (*)(void*, void*, long)>(dlsym(objc, "objc_msgSend"));
  if (!create || !selector || !send) return true;
  void* const gpu = create();
  void* const supports = selector("supportsFamily:");
  constexpr long apple7 = 1007, metal3 = 5001;  // MTLGPUFamily
  return gpu && (send(gpu, supports, apple7) || send(gpu, supports, metal3));
}
#endif

// Driver tools that have not answered this thread in time. What was found out meanwhile is not kept.
thread_local unsigned unanswered = 0;

// An answer about the hardware, which does not change while the process runs. It is worked out once, unless a driver
// tool did not answer meanwhile: then the next call works it out again.
template <class T>
class Kept {
 public:
  template <class Ask>
  T operator()(const Ask& ask) {
    const std::lock_guard lock(mutex_);
    if (value_) return *value_;
    const auto before = unanswered;
    T found = ask();
    if (unanswered == before) value_ = found;
    return found;
  }

 private:
  std::mutex mutex_;
  std::optional<T> value_;
};

std::chrono::milliseconds driver_wait() {
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: a test does not wait ten seconds for a stand-in
  if (const char* value = std::getenv("MULTIMODAL_TEST_DRIVER_WAIT_MS")) return std::chrono::milliseconds(std::atoi(value));
#endif
  return std::chrono::seconds(10);
}

// One run of a driver tool: what it prints, "" when it fails, or nothing when it has not ended in `wait`, and then it is
// killed. `left` is then its process, which the driver may still hold. The tool gets no handle of this program but its
// own pipes, so what reads this program's output is not left waiting for it.
std::optional<std::string> run_query(const std::vector<std::string>& args, std::chrono::milliseconds wait,
                                     [[maybe_unused]] int& left) {
  const auto deadline = std::chrono::steady_clock::now() + wait;
  const auto remaining = [&] {
    const auto time = std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    return static_cast<int>(std::max<std::chrono::milliseconds::rep>(time.count(), 0));
  };
  std::string output;
  char block[512];
#ifdef _WIN32
  // Closing the job, as every return does, ends the tool and whatever it started.
  const vc::win::Handle job(CreateJobObjectW(nullptr, nullptr));
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  if (job) SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits));
  vc::win::Child child;
  std::string error;
  if (!vc::win::spawn(args, &child, &error, {}, {}, job.get())) return "";
  child.input.reset();
  for (DWORD size = 0;;) {
    const int time = remaining();
    const DWORD status =
        time ? vc::win::transfer(child.output.get(), block, sizeof(block), false, time, &size) : ERROR_TIMEOUT;
    if (status == ERROR_TIMEOUT) return std::nullopt;
    if (status != ERROR_SUCCESS) break;  // the tool closed its end
    output.append(block, size);
  }
  if (WaitForSingleObject(child.process.get(), remaining()) != WAIT_OBJECT_0) return std::nullopt;
  DWORD code = 1;
  if (!GetExitCodeProcess(child.process.get(), &code) || code != 0) return "";
  std::erase(output, '\r');
#else
  int out[2];
  if (vc::pipe_cloexec(out) != 0) return "";
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
  posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  std::vector<char*> argv;
  for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  const int failed = vc::spawn_with_pipes(&pid, argv[0], &actions, argv.data(), environ, true);
  posix_spawn_file_actions_destroy(&actions);
  close(out[1]);
  bool late = false;
  for (pollfd ready{out[0], POLLIN, 0}; !failed;) {
    const int time = remaining();
    const int found = time ? poll(&ready, 1, time) : 0;
    if (found < 0 && errno == EINTR) continue;
    if ((late = found <= 0)) break;
    const auto size = read(ready.fd, block, sizeof(block));
    if (size < 0 && errno == EINTR) continue;
    if (size <= 0) break;
    output.append(block, static_cast<std::size_t>(size));
  }
  close(out[0]);
  if (failed) return "";
  if (late) {
    kill(pid, SIGKILL);
    if (waitpid(pid, nullptr, WNOHANG) == 0) left = pid;  // reaped when the same question comes up again
    return std::nullopt;
  }
  int status = 0;
  pid_t ended = -1;
  do ended = waitpid(pid, &status, 0);
  while (ended < 0 && errno == EINTR);
  if (ended != pid || status != 0) return "";
#endif
  return output;
}

// What a driver tool prints, or "" when it fails or does not answer in 10 s, so that `list` and `serve` go on. The same
// question is then not put again for a minute, so that one `list` waits for it once.
std::string command_output(const std::vector<std::string>& args) {
  struct Silence {
    std::chrono::steady_clock::time_point since;
    int left = 0;  // a tool that was killed and has not ended
  };
  static std::mutex mutex;
  static std::map<std::vector<std::string>, Silence> silent;
  const auto wait = driver_wait();
  {
    const std::lock_guard lock(mutex);
    if (const auto it = silent.find(args); it != silent.end()) {
      auto& last = it->second;
#ifndef _WIN32
      if (last.left > 0 && waitpid(last.left, nullptr, WNOHANG) != 0) last.left = 0;
#endif
      // While the driver holds the last one, another would be held too.
      if (last.left > 0 || std::chrono::steady_clock::now() - last.since < 6 * wait) {
        ++unanswered;
        return {};
      }
      silent.erase(it);
    }
  }
  int left = 0;
  if (const auto output = run_query(args, wait, left)) return *output;
  const std::lock_guard lock(mutex);
  silent[args] = {std::chrono::steady_clock::now(), left};
  ++unanswered;
  return {};
}

struct GpuMemory {  // in GiB
  double free, total;
};

struct Card {
  std::string uuid, name;
  std::optional<GpuMemory> memory;
};

// The GPUs as nvidia-smi lists them now: by slot. Each start of nvidia-smi takes about 40 ms, so one question asks for
// all of this. compute_cap is not in it: an nvidia-smi that is too old to know that field answers nothing at all.
std::vector<Card> smi_cards() {
  std::istringstream rows(command_output(
      {"nvidia-smi", "--query-gpu=uuid,memory.free,memory.total,name", "--format=csv,noheader,nounits"}));
  std::vector<Card> found;
  for (std::string row; std::getline(rows, row);) {
    if (!row.starts_with("GPU-")) continue;
    const auto next = [&] {
      auto field = row.substr(0, row.find(", "));
      row.erase(0, field.size() + 2);
      return field;
    };
    Card card{next(), {}, {}};
    double free = 0, total = 0;
    if (std::sscanf(row.c_str(), "%lf, %lf", &free, &total) == 2 && std::isfinite(free) && free >= 0)
      card.memory = GpuMemory{free / 1024, total / 1024};
    next();
    next();
    card.name = row;  // the last field, as a name can hold a comma
    found.push_back(std::move(card));
  }
  return found;
}

// Its first answer. The cards, their names and their total memory do not change while the process runs. The free memory
// in it is that of the start: only first_memory() gives it out, and what a later decision needs comes from smi_cards().
std::vector<Card> first_cards() {
  static Kept<std::vector<Card>> cards;
  return cards([] { return smi_cards(); });
}

// The same GPUs as cuda:N counts them, which is how the CUDA driver, and so every runner, does: those that
// CUDA_VISIBLE_DEVICES shows, the fastest first unless CUDA_DEVICE_ORDER says otherwise. Nothing if the driver is not
// running or cannot be asked.
std::optional<std::vector<std::string>> cuda_uuids() {
  static Kept<std::optional<std::vector<std::string>>> uuids;
  return uuids([]() -> std::optional<std::vector<std::string>> {
    const auto slots = first_cards();
    if (slots.empty()) return {};  // CUDA counts no GPU, too, when its driver is not running
    // The driver takes longer to start than nvidia-smi, so it is asked only for the order of several GPUs and about a
    // list that is not one of these: it reads those by rules of its own.
    const char* const set = std::getenv("CUDA_VISIBLE_DEVICES");
    const std::string list = set ? set : slots.size() == 1 ? "0" : "all";
    if (list.empty() || list == "-1") return std::vector<std::string>{};
    for (const auto& card : slots)
      if (list == card.uuid || (list == "0" && slots.size() == 1)) return std::vector{card.uuid};
    std::vector<std::string> found;
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: stands in for the driver
    if (const char* order = std::getenv("MULTIMODAL_TEST_CUDA_ORDER")) {
      std::istringstream ids(order);
      for (std::string id; std::getline(ids, id, ',');) found.push_back(id);
      return found;
    }
#endif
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
    if (!init || !count || !get || !uuid) return {};
    const int started = init(0);
    if (started == 100 || started == 101) return found;  // no device, or a list that names one twice
    int total = 0;
    if (started != 0 || count(&total) != 0) return {};
    for (int i = 0, device = 0; i < total; ++i) {
      unsigned char b[16] = {};
      if (get(&device, i) != 0 || uuid(b, device) != 0) return {};
      char text[41];
      std::snprintf(text, sizeof(text), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
      found.emplace_back(text);
    }
    return found;
  });
}

// Which of nvidia-smi's rows is cuda:N. A single row has no order, so then nothing is asked to find out.
std::size_t cuda_slot(int index, std::size_t rows) {
  if (const auto cards = rows > 1 ? cuda_uuids() : std::nullopt; cards && index < static_cast<int>(cards->size())) {
    const auto slots = first_cards();
    const auto slot = std::find_if(slots.begin(), slots.end(),
                                   [&](const Card& card) { return card.uuid == cards->at(index); });
    if (slot != slots.end()) return static_cast<std::size_t>(slot - slots.begin());
  }
  return static_cast<std::size_t>(index);
}

std::optional<Card> cuda_card(const std::vector<Card>& cards, int index) {
  const auto slot = cuda_slot(index, cards.size());
  return slot < cards.size() ? std::optional(cards[slot]) : std::nullopt;
}

std::optional<GpuMemory> cuda_memory(int index) {
  const auto card = cuda_card(smi_cards(), index);
  return card ? card->memory : std::nullopt;
}

std::optional<std::pair<int, int>> cuda_capability(int index) {
  std::istringstream answer(command_output({"nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"}));
  std::vector<std::string> rows;
  for (std::string row; std::getline(answer, row);) rows.push_back(row);
  const auto slot = cuda_slot(index, rows.size());
  int major = 0, minor = 0;
  if (slot < rows.size() && std::sscanf(rows[slot].c_str(), "%d.%d", &major, &minor) == 2 && major > 0 && minor >= 0) {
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

// How many GPUs HIP shows this process, or -1 if it cannot be asked.
int rocm_count() {
#ifdef __linux__
  const auto hip = open_hip();
  const auto count = hip ? reinterpret_cast<int (*)(int*)>(dlsym(hip, "hipGetDeviceCount")) : nullptr;
  int total = 0;
  const int error = count ? count(&total) : -1;
  if (error == 0 || error == 100) return error ? 0 : total;  // 100: no device
#endif
  return -1;
}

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
  auto info = command_output({"rocminfo"});
  if (info.empty()) info = command_output({"/opt/rocm/bin/rocminfo"});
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

std::uint64_t total_ram();

// What a program on this Mac may use of its memory for the GPU, in bytes. Metal does not say what is free of it.
std::uint64_t mac_gpu_memory() {
  std::uint64_t limit_mb = 0;
#ifdef __APPLE__
  std::size_t size = sizeof(limit_mb);
  if (sysctlbyname("iogpu.wired_limit_mb", &limit_mb, &size, nullptr, 0) != 0) limit_mb = 0;
#endif
  return metal_memory(total_ram(), limit_mb);
}

std::optional<GpuMemory> gpu_memory(const Device& device) {
  if (device.backend == "metal" && device.phone.empty()) {
    const auto gib = static_cast<double>(mac_gpu_memory()) / (uint64_t{1} << 30);
    if (gib > 0) return GpuMemory{gib, gib};
  }
  return device.backend == "cuda" ? cuda_memory(device.index)
         : device.backend == "rocm" ? rocm_memory(device.index) : std::nullopt;
}

// The card's memory as this process first saw it: `serve` asks at startup, before its own models take some.
std::optional<GpuMemory> first_memory(const Device& device) {
  if (device.backend == "cuda") {
    if (const auto card = cuda_card(first_cards(), device.index)) return card->memory;
  }
  static std::mutex mutex;
  static std::map<std::pair<std::string, int>, std::optional<GpuMemory>> seen;
  const std::lock_guard lock(mutex);
  auto& memory = seen[{device.backend, device.index}];
  if (!memory) memory = gpu_memory(device);  // a driver that did not answer is asked again
  return memory;
}

#ifdef __linux__
// The computer's /sys, /dev and /etc, as install.sh reads them: MULTIMODAL_SYSTEM_ROOT stands in for / in the tests.
fs::path system_path(const char* path) {
  const char* root = std::getenv("MULTIMODAL_SYSTEM_ROOT");
  return fs::path(std::string(root ? root : "") + path);
}
#endif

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
  const auto pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
  std::uint64_t bytes = 0;
  if (pages > 0 && page_size > 0 &&
      static_cast<std::uint64_t>(pages) <= std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(page_size))
    bytes = static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page_size);
#if defined(__linux__)
  return cgroup_ram(bytes, system_path("/"));
#else
  return bytes;
#endif
#endif
}

#ifdef __linux__
// Whether a GPU of this PCI vendor is in the computer, with or without a driver (AMD's Instinct cards are class 0x12).
bool pci_gpu(std::string_view vendor) {
  std::error_code error;
  for (const auto& device : fs::directory_iterator(system_path("/sys/bus/pci/devices"), error)) {
    std::string made_by, kind;
    std::ifstream(device.path() / "vendor") >> made_by;
    std::ifstream(device.path() / "class") >> kind;
    if (made_by == vendor && (kind.starts_with("0x03") || (vendor == "0x1002" && kind.starts_with("0x12")))) return true;
  }
  return false;
}

bool on_path(const char* program) {
  const char* path = std::getenv("PATH");
  std::istringstream folders(path ? path : "");
  std::error_code error;
  for (std::string folder; std::getline(folders, folder, ':');) {
    if (fs::exists(fs::path(folder) / program, error)) return true;
  }
  return false;
}
#endif

// The settings that choose which GPUs this package sees, as NAME="value".
std::vector<std::string> gpu_lists(const std::string& backend) {
  std::vector<std::string> names, lists;
  if (backend == "cuda") names = {"CUDA_VISIBLE_DEVICES"};
  if (backend == "rocm") names = {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"};
  for (const auto& name : names) {
    if (const char* value = std::getenv(name.c_str())) lists.push_back(name + "=\"" + value + '"');
  }
  return lists;
}

// Says that those settings hide every GPU, or "". Without a running driver nothing is said: a Docker build has none, and
// downloads for the GPU that its image will run on. The first answer stays: HIP looks for the driver once, so in a server
// that was started before the driver it goes on counting no GPU.
std::string hidden_gpus() {
  static Kept<std::string> hidden;
  return hidden([]() -> std::string {
    const auto build = build_backend();
    const auto lists = gpu_lists(build);
    if (lists.empty()) return {};
    bool none = build == "cuda" && cuda_uuids() == std::vector<std::string>{};
#ifdef __linux__
    if (build == "rocm") none = ::access(system_path("/dev/kfd").c_str(), R_OK | W_OK) == 0 && rocm_count() == 0;
#endif
    return none ? "no graphics card is visible with " + joined(lists, " and ") : "";
  });
}

// What runs the models: the graphics card, or the processor. Falls back to the backend's name.
std::string hardware_name(const Device& device) {
  std::string name;
  if (device.backend == "cuda") {
    if (const auto card = cuda_card(first_cards(), device.index)) name = card->name;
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
  if (options.command == "ui") {  // the page alone: the same as bare `run`, which opens it without a model
    if (argc == 3 && (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) {
      options.help = true;
      return options;
    }
    if (argc > 2) usage("ui takes no other arguments", "open the page with: multimodal ui");
    options.command = "run";
    return options;
  }
  const bool run = options.command == "run";
  const bool listen = options.command == "listen";
  const bool serve = options.command == "serve";
  const bool list = options.command == "list";
  const bool stop = options.command == "stop";
  const bool router = stop || options.command == "ps";  // talks to a running serve
  const bool model_command = run || listen || options.command == "pull" || options.command == "rm" ||
                             options.command == "show";
  if (!model_command && !serve && !list && !router && options.command != "mcp")
    usage("unknown command '" + options.command + "'", command_hint(options.command));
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
    else if (!literal && (run || listen || serve) && arg == "--offload") options.offload = next();
    else if (!literal && (run || options.command == "pull") && (arg == "-y" || arg == "--yes")) options.yes = true;
    else if (!literal && options.command == "pull" && arg == "--extras") options.extras = true;
    else if (!literal && (run || serve || options.command == "pull") && arg == "--text-encoder") options.text_encoder = next();
    else if (!literal && run && (arg == "-o" || arg == "--output")) options.output = next();
    else if (!literal && run && arg == "--task") options.task = next();
    else if (!literal && run && arg == "--stream") options.stream = true;
    else if (!literal && run && arg == "--play") options.play = true;
    else if (!literal && run && arg == "-n") options.count = number(next(), arg, 1, 10);
    else if (!literal && (run || listen || serve) && arg == "--threads") {
      options.threads = number(next(), arg, 1, std::numeric_limits<int>::max());
    } else if (!literal && run && arg == "--in") options.inputs.push_back(assignment(next(), arg));
    else if (!literal && (run || listen || serve || options.command == "pull") && arg == "--set") options.params.push_back(assignment(next(), arg));
    else if (!literal && listen && arg == "--mic") options.mic = next();
    else if (!literal && listen && arg == "--list-mics") options.list_mics = true;
    else if (!literal && (run || listen || options.command == "pull") && (arg == "--seed" || arg == "--steps" || arg == "--size" ||
                                 arg == "--voice" || arg == "--language" || arg == "--instructions" || arg == "--speed" ||
                                 arg == "--lyrics" || arg == "--duration")) {
      options.params.push_back({arg.substr(2), next(), arg});
    } else if (!literal && (serve || router) && arg == "--host") options.host = next();
    else if (!literal && (serve || router) && arg == "--port") options.port = number(next(), arg, 1, 65535);
    else if (!literal && serve && arg == "--keep-alive") options.keep_alive = next();
    else if (!literal && serve && arg == "--max-memory") options.max_memory = next();
    else if (!literal && serve && arg == "--models") options.models = next();
    else if (!literal && (serve || run) && arg == "--no-ui") options.no_ui = true;
    else if (!literal && serve && arg == "--allow-origin") options.allow_origins.push_back(exact_origin(next()));
    else if (!literal && arg.starts_with('-') && !(run && arg == "-"))
      usage("unknown option '" + arg + "' for " + options.command);
    else if ((model_command || stop) && options.model.empty()) options.model = arg;
    else if (run && !options.has_positional) {
      options.positional = std::move(arg);
      options.has_positional = true;
    } else if (run) options.more.push_back(std::move(arg));
    else usage("unexpected argument '" + arg + "'");
  }
#if defined(__ANDROID__)
  if (listen && !options.help)
    throw CliError(1, "the microphone is not supported on Android yet", "transcribe a recording with: multimodal run <model> <file>");
#endif
  // Only bare `run`, with --no-ui or -v at most, starts a foreground server. Inference flags still need a model.
  const bool playground = run && argc == 2 + options.no_ui + options.verbose;
  if ((model_command || stop) && options.model.empty() && !playground && !options.help && !options.list_mics)
    usage("missing model for " + options.command);
  if (options.command == "show" && options.model.find(':') != std::string::npos) usage("show expects a model name");
  if (options.quiet) options.verbose = false;
  return options;
}

namespace {

std::optional<bool> architecture_fits(const Precision& precision, const Device& device);

// Whether the GPU is known to be too old for every version of the model that this package has for GPUs.
bool gpu_too_old(const Model& model, const std::string& backend) {
  const Device device{backend, device_name(backend), backend + ":0", 0};
  return std::none_of(model.precisions.begin(), model.precisions.end(), [&](const auto& entry) {
    return contains(entry.second.backends, backend) && architecture_fits(entry.second, device) != false;
  });
}

// Whether the catalog gives this precision to the CPU because the GPU has less memory free than it needs.
// shortcut: looks at the first GPU only; a roomier second card takes --device.
bool gpu_memory_short(const Model& model, std::string_view tag, const std::string& backend) {
  const auto found = model.precisions.find(std::string(tag));
  if (found == model.precisions.end() || !found->second.cpu_if_gpu_memory_short) return false;
  const auto memory = first_memory({backend, device_name(backend), backend + ":0", 0});
  return memory && memory->free < minimum_memory_gb(found->second, backend);
}

// Whether the model fits this computer's main memory on the CPU. Without an estimate, the size of its files counts.
bool fits_main_memory(const Precision& precision) {
  static const double ram = static_cast<double>(total_ram()) / (1 << 30);
  double need = memory_gb(precision, "cpu");
  if (need <= 0) need = static_cast<double>(download_size(precision.files)) / (1 << 30);
  return need > 0 && need <= ram;
}

}  // namespace

bool unusable_virtual_gpu() {
  if (build_backend() != "metal") return false;
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: stands in for the virtual GPU of a macOS virtual machine
  if (std::getenv("MULTIMODAL_TEST_VIRTUAL_GPU")) return true;
#endif
#if defined(__APPLE__)
  // Metal is asked only in a virtual machine: loading it takes some 30 ms, and a real Mac's GPU is left as it was.
  static const bool unusable = [] {
    int guest = 0;
    std::size_t size = sizeof(guest);
    return sysctlbyname("kern.hv_vmm_present", &guest, &size, nullptr, 0) == 0 && guest && !metal_has_simd_reduction();
  }();
  return unusable;
#else
  return false;
#endif
}

Device select_device(const std::string& requested, const Model* model, std::string_view tag,
                     std::string_view text_encoder, bool served, bool running) {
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
    if (result.backend != "cpu") result.cpu_reason = hidden_gpus();
    if (!result.cpu_reason.empty()) result.backend = "cpu";
    // The CPU takes what this GPU cannot run, a precision that has no version for it or a model that it is too old for, and
    // what the catalog keeps off a GPU that is short of memory, if main memory holds it. The download checks the disk space.
    if (model && result.backend != "cpu") {
      const auto asked = model->precisions.find(tag.empty() ? default_precision(*model, "cpu") : std::string(tag));
      if (asked != model->precisions.end() && contains(asked->second.backends, "cpu")) {
        const bool missing = !tag.empty() && !contains(asked->second.backends, build);
        const auto* selected = with_text_encoder(asked->second, text_encoder);
        const bool too_old = !missing && gpu_too_old(*model, build);
        const bool no_memory = !served && !missing && !too_old &&
                               gpu_memory_short(*model, tag.empty() ? default_precision(*model, build) : std::string(tag), build);
        if ((missing || too_old || no_memory) && fits_main_memory(selected ? *selected : asked->second)) {
          result.backend = "cpu";
          result.cpu_reason = missing   ? "it has no " + device_name(build) + " version"
                              : too_old ? "this GPU cannot run it"
                                        : "this GPU does not have enough free memory for it";
        }
      }
    }
    // Whatever the memory: nothing runs on that GPU.
    if (result.backend != "cpu" && unusable_virtual_gpu()) {
      result.backend = "cpu";
      result.cpu_reason = "this virtual machine's GPU cannot run it";
    }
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
    auto hint = "install the " + result.backend + " package or use --device cpu";
    if (const auto fix = driver_fix(result.backend); !fix.empty()) hint = fix + ", then " + hint;
    throw CliError(2, device_name(result.backend) + " is not available in this package (" +
                       device_name(build) + " build)", hint);
  }
  if (result.backend == "metal" && unusable_virtual_gpu()) {
    throw CliError(2, "the GPU of this virtual machine cannot run the models", "use --device cpu, or leave the device out");
  }
  if (const auto hidden = running && result.backend != "cpu" ? hidden_gpus() : ""; !hidden.empty())
    throw CliError(2, hidden, "change that setting or use --device cpu");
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
  if (units == std::string::npos) usage("invalid offload size '" + value + "'", "use auto, none or a size such as 8GB");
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
  if (!amount || !amount.eof() || mib < 1 || mib > 1 << 30) {  // 1 PiB
    usage("invalid offload size '" + value + "'", "use auto, none or a size such as 8GB");
  }
  return {{"device_budget_mib", static_cast<int64_t>(mib)}};
}

static bool has_wan_low_noise_transformer(const json& config) {
  const auto assets = config.find("assets");
  return assets != config.end() && assets->contains("diffusion_low_noise");
}

void check_offload(const Model& model, const Precision& precision, const Device& device, const json& offload) {
  if (!offload.is_object()) return;
  const auto config = runner_config(model, precision, device.backend, ".", gpu_kind(device));
  const auto& entry = config.at("models").at(0);
  if (entry.value("backend", "") == "wan" && !has_wan_low_noise_transformer(entry))
    throw CliError(1, "Wan2.1 numeric offload budgets are unavailable", "leave out offload, or use auto");
}

namespace {

// The GPU behind a device index does not change while the process runs, so probe it until it answers (serve asks per
// request).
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
  const auto before = unanswered;
  Architecture found;
  if (device.backend == "cuda") found.capability = cuda_capability(device.index);
  if (device.backend == "rocm") found.gfx = rocm_gfx(device.index);
  if (unanswered == before) seen.emplace(key, found);
  return found;
}

// The oldest compute capability this package has CUDA code for, from the architectures it was built for (75 is 7.5).
constexpr std::pair<int, int> package_floor{MM_CUDA_MIN_CAPABILITY / 10, MM_CUDA_MIN_CAPABILITY % 10};

// The compute capability that a precision needs on this GPU: its own floor, raised to the package's on a GPU that is
// known to be older than that. A GPU that does not answer is refused only by a precision's own floor.
std::optional<std::pair<int, int>> cuda_floor(const Precision& precision, const Device& device) {
  const auto capability = device_architecture(device).capability;
  if (capability && *capability < package_floor) {
    return std::max(precision.cuda_min_compute_capability, std::optional{package_floor});
  }
  return precision.cuda_min_compute_capability;
}

// Whether a precision's GPU architecture requirement holds; unknown when the probe found nothing.
std::optional<bool> architecture_fits(const Precision& precision, const Device& device) {
  if (device.backend == "cuda") {
    const auto needed = cuda_floor(precision, device);
    if (!needed) return true;
    const auto capability = device_architecture(device).capability;
    if (!capability) return {};
    return *capability >= *needed;
  }
  if (device.backend == "rocm" && !precision.rocm_gfx.empty()) {
    const auto gfx = device_architecture(device).gfx;
    if (gfx.empty()) return {};
    return contains(precision.rocm_gfx, gfx);
  }
  return true;
}

// A GPU of this package that meets a precision's architecture requirement. Only a CUDA precision, or a ROCm one with
// named targets, can run on one GPU and not on another, so for no other is one looked for.
std::optional<Device> fitting_gpu(const Precision& precision) {
  const auto build = build_backend();
  if (!hidden_gpus().empty()) return {};
  const bool cuda = build == "cuda" && contains(precision.backends, "cuda");
  const bool rocm = build == "rocm" && !precision.rocm_gfx.empty();
  const auto cards = cuda ? cuda_uuids() : std::nullopt;
  for (int index = 0; cuda || rocm; ++index) {
    const auto gpu = select_device(build + ":" + std::to_string(index));
    // One that cannot be asked ends the search.
    if (cuda ? !cards || index >= static_cast<int>(cards->size()) : device_architecture(gpu).gfx.empty()) break;
    if (runs_on(precision, gpu)) return gpu;
  }
  return {};
}

// Whether the GPU is newer than the newest one this platform default was tested on.
bool newer_than_tested(const Precision& precision, const Device& device) {
  if (device.backend != "cuda" || !precision.cuda_default_max_compute_capability) return false;
  const auto capability = device_architecture(device).capability;
  return capability && *capability > *precision.cuda_default_max_compute_capability;
}

// The runners that read "offload". The others are not given it: some model plugins refuse an option they do not know.
bool reads_offload(const std::string& runner) {
  return runner == "qwen-image-21" || runner == "flux2-klein" || runner == "flux-image-3" ||
         runner == "minimax-h3-image" || runner == "edge-wan" || runner == "edge-ltx" || runner == "z-image" ||
         runner == "ideogram4" || runner == "wan" || runner == "moss-image";
}

// Those that take much less with a size. On an NVIDIA GPU they also move by themselves what does not fit.
bool moves_parts(const std::string& runner) {
  return runner == "flux2-klein" || runner == "z-image" || runner == "edge-wan" || runner == "edge-ltx";
}

}  // namespace

// For a runner_config that is read only for its settings. An absolute folder needs no current directory, which a
// server can lose while it runs.
static const char* const no_files = "/";

std::string request_offload(const std::string& asked, const json& server, double limit_gib, bool limited, const Model& model,
                            const Precision& precision, const Device& device) {
  const auto value = offload_value(asked);
  if (value.is_null() || value == server) return "";
  if (value == "none")
    throw CliError(1, "a request can only lower the graphics memory", "leave out offload, or start the server with --offload none");
  // What the model takes without a request, in GiB: what it needs, the limit that the video engine keeps, the server's own.
  const auto config = runner_config(model, precision, device.backend, no_files).at("models").at(0);
  const auto runner = config.at("backend").get<std::string>();
  const auto options = config.value("options", json::object());
  const bool video = runner == "edge-wan" || runner == "edge-ltx";
  const bool fills = runner == "minimax-h3-image";  // all the free memory, or its budget
  // A14B's catalog estimate is for a streamed run. A budget above it can still change how much of a transformer stays on the card.
  const bool wan_a14b = runner == "wan" && has_wan_low_noise_transformer(config);
  double usual = std::numeric_limits<double>::infinity();
  if (!fills && !wan_a14b && !(video && server == "none")) {  // with "none" the video engine has no limit
    if (const double needs = memory_gb(precision, device.backend); needs > 0) usual = needs + runner_context_gib;
    if (const double own = video ? options.value("max_vram_gb", 21.0) : 0; own > 0) usual = std::min(usual, own);
  }
  if (limited && (server == "auto" || fills)) usual = std::min(usual, limit_gib);
  if (value == "auto") {
    const bool same = options.value("offload", json()) == "auto" || (moves_parts(runner) && (video || device.backend == "cuda"));
    return server.is_object() || (server.is_null() && same && (!limited || limit_gib >= usual)) ? "" : asked;
  }
  if (server.is_object()) usual = std::min(usual, server["device_budget_mib"].get<double>() / 1024);
  const double size = value["device_budget_mib"].get<double>() / 1024;
  // Whole GB, because each size is a copy of its own in the server.
  const int gb = std::max(1, static_cast<int>(std::min(size, limit_gib) * gib_in_gb + 0.01));
  return size >= usual || gb / gib_in_gb >= usual ? "" : std::to_string(gb) + "GB";
}

std::string saving_offload(const Model& model, const Precision& precision, const Device& device) {
  const double needs = memory_gb(precision, device.backend) * gib_in_gb;  // 0: nobody noted it
  if ((device.backend != "cuda" && device.backend != "rocm") || (needs > 0 && needs <= 8)) return "";
  return moves_parts(runner_config(model, precision, device.backend, no_files).at("models").at(0).at("backend")) ? "8GB" : "";
}

std::vector<Choice> device_choices() {
  static Kept<std::vector<Choice>> choices;
  return choices([] {
    const auto build = build_backend();
    std::vector<Choice> found;
    if (const auto cards = build == "cuda" ? cuda_uuids() : std::nullopt) {
      for (int i = 0; i < static_cast<int>(cards->size()); ++i) {
        const Device device{"cuda", "CUDA", "cuda:" + std::to_string(i), i};
        const auto memory = first_memory(device);
        found.push_back({device.name, hardware_name(device), cards->at(i), memory ? memory->total : 0});
      }
    }
    // A chosen Radeon GPU's runner gets its number in a list of its own, which would replace one that is set.
    for (int i = 0, total = build == "rocm" && gpu_lists(build).empty() ? rocm_count() : 0; i < total; ++i) {
      const Device device{"rocm", "ROCm", "rocm:" + std::to_string(i), i};
      found.push_back({device.name, hardware_name(device), std::to_string(i), rocm_total_memory(i).value_or(0)});
    }
    if (const Device metal{"metal", "Metal", "metal"}; build == "metal" && !unusable_virtual_gpu()) {
      const auto memory = gpu_memory(metal);
      found.push_back({"metal", hardware_name(metal), "", memory ? memory->total : 0});
    }
    found.push_back({"cpu", hardware_name({"cpu", "CPU", "cpu"}), ""});
    return found;
  });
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

std::string gpu_kind(const Device& device) {
  const auto [capability, gfx] = device_architecture(device);
  return capability ? std::to_string(capability->first) + "." + std::to_string(capability->second) : gfx;
}

bool runs_on(const Precision& precision, const Device& device, bool* missing_runner) {
  if (missing_runner) *missing_runner = false;
  if (!contains(precision.backends, device.backend)) return false;
  if (!runner_installed(precision.runner, device.backend, device.phone)) {
    // runner_installed also rejects a present runner that needs newer CPU instructions.
    if (missing_runner)
      *missing_runner = cpu_can_run(precision.runner, device.backend) && architecture_fits(precision, device) == true;
    return false;
  }
  // What check_architecture() accepts: a GPU that cannot be asked does not meet a requirement.
  return architecture_fits(precision, device) == true;
}

bool runs_here(const Model& model, const Precision& precision, const std::string& phone) {
  // Only the devices that pull and run take: this package's GPUs, and the processor. A runner is found by name, so
  // asked about another package's GPU, runner_installed() would answer for this package's runner.
  if (phone.empty()) {
    return runs_on(precision, select_device("")) || runs_on(precision, select_device("cpu")) ||
           fitting_gpu(precision).has_value();
  }
  const auto device = select_device(phone, &model, precision.tag);
  try {
    check_phone_precision(model, precision, device, model.id);
  } catch (const CliError&) {
    return false;
  }
  return runs_on(precision, device);
}

const Precision& select_text_encoder(const Model& model, const Precision& precision, const std::string& name) {
  if (const auto* found = with_text_encoder(precision, name)) return *found;
  usage(model.id + " has no text encoder '" + name + "'",
        model.text_encoders.empty() ? "leave out the text encoder" : "choose one of: " + joined(model.text_encoders));
}

void note_free_memory(const Device& device) { first_memory(device); }

bool in_a_container() {
#ifdef __linux__
  std::error_code error;
  return fs::exists(system_path("/.dockerenv"), error) || fs::exists(system_path("/run/.containerenv"), error);
#else
  return false;
#endif
}

std::string driver_fix(const std::string& backend) {
#ifdef __linux__
  std::error_code error;
  std::string in_container, command;
  if (backend == "cuda") {
    // A loaded driver may well work while nvidia-smi fails or is slow: gpu_note() says that, and nothing is refused.
    if (!pci_gpu("0x10de") || fs::exists(system_path("/proc/driver/nvidia/version"), error) || !first_cards().empty())
      return {};
    in_container = "install the NVIDIA driver on the host, then start the container with --gpus all";
    command = "sudo apt-get update && sudo ubuntu-drivers install && sudo reboot";
  } else if (backend == "rocm") {
    if (!pci_gpu("0x1002")) return {};
    if (const auto kfd = system_path("/dev/kfd"); fs::exists(kfd, error)) {
      return ::access(kfd.c_str(), R_OK | W_OK) == 0 ? "" : "run: sudo usermod -aG render,video $USER, then log in again";
    }
    in_container = "start the container with --device /dev/kfd --device /dev/dri";
    command = "sudo apt-get install -y linux-modules-extra-$(uname -r) && sudo modprobe amdgpu";
  } else {
    return {};
  }
  if (in_a_container()) return in_container;
  std::ifstream release(system_path("/etc/os-release"));
  for (std::string row; std::getline(release, row);) {
    if (row == "ID=ubuntu") return "run: " + command;
  }
  return backend == "cuda" ? "install the NVIDIA driver for your distribution"
                           : "install the AMD driver (https://rocm.docs.amd.com)";
#else
  (void)backend;
  return {};
#endif
}

#if defined(__linux__) && !defined(__ANDROID__) && defined(__x86_64__)
// The driver is loaded and nvidia-smi is there, but it fails or does not answer: the GPU may well work.
static bool smi_is_silent() {
  std::error_code error;
  return pci_gpu("0x10de") && fs::exists(system_path("/proc/driver/nvidia/version"), error) && on_path("nvidia-smi") &&
         first_cards().empty();
}
#endif

#ifdef _WIN32
// Whether an NVIDIA GPU drives a display here, with or without its driver.
static bool nvidia_adapter() {
  DISPLAY_DEVICEA adapter{};
  adapter.cb = sizeof(adapter);
  for (DWORD i = 0; EnumDisplayDevicesA(nullptr, i, &adapter, 0); ++i)
    if (std::string_view(adapter.DeviceID).find("VEN_10DE") != std::string_view::npos) return true;
  return false;
}
#endif

std::string gpu_note() {
#if defined(__linux__) && !defined(__ANDROID__) && defined(__x86_64__)  // where there are GPU downloads
  const auto build = build_backend();
  if (build == "cuda" && smi_is_silent())
    return "nvidia-smi fails or does not answer here; run it to see why. After a driver update, restart the computer";
  for (const std::string backend : {"cuda", "rocm"}) {
    if (build != "cpu" && build != backend) continue;
    const std::string vendor = backend == "cuda" ? "NVIDIA" : "AMD", package = backend == "cuda" ? "CUDA" : "ROCm";
    if (!pci_gpu(backend == "cuda" ? "0x10de" : "0x1002")) continue;
    // The installer gives a system too old for the GPU download the CPU one, whatever the driver does.
    if (build == "cpu") {
      int major = 2, minor = 38;
#if defined(__GLIBC__)
      std::sscanf(gnu_get_libc_version(), "%d.%d", &major, &minor);
#endif
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: stands in for an older system
      if (const char* old = std::getenv("MULTIMODAL_TEST_GLIBC")) std::sscanf(old, "%d.%d", &major, &minor);
#endif
      if (std::pair{major, minor} < std::pair{2, 38})
        return "the " + vendor + " GPU here is not used: the " + package +
               " package needs a newer Linux system (glibc 2.38 or newer)";
    }
    const std::string again = build == "cpu" ? ", then run the installer again" : "";
    if (const auto fix = driver_fix(backend); !fix.empty()) {
      if (fix.starts_with("run: sudo usermod"))  // the driver works
        return "the AMD GPU here is not used: this user has no access to it. To use it, " + fix + again;
      // A GPU package refuses to run a model here, so it does not say that the CPU is used.
      return "the " + vendor + " GPU here has no working driver" + (build == "cpu" ? ", so the CPU is used" : "") +
             ". To use it, " + fix + again;
    }
    if (build != "cpu") continue;
    if (backend == "cuda" && smi_is_silent())
      return "the NVIDIA GPU here is not used: nvidia-smi fails or does not answer, run it to see why. After a driver "
             "update, restart the computer. Then run the installer again for the CUDA package";
    // The CUDA download needs compute capability 7.5.
    if (backend == "cuda" && !(cuda_capability(0) >= std::optional(std::pair{7, 5}))) continue;
    return "the " + vendor + " GPU here is not used, as this is the CPU package. For the " + package +
           " package run the installer again";
  }
#elif defined(_WIN32)
  const auto build = build_backend();
  if ((build != "cpu" && build != "cuda") || !nvidia_adapter()) return {};
  if (!cuda_uuids())
    return std::string("the NVIDIA GPU here is not used: nvidia-smi lists no GPU. Install or update the NVIDIA driver "
                       "and restart the computer") + (build == "cpu" ? ", then run the installer again" : "");
  if (build != "cpu") return {};
  // The Windows CUDA download has GPU code for compute capability 8.9 and newer only (install.ps1).
  if (const auto capability = cuda_capability(0); capability && *capability < std::pair{8, 9})
    return "the NVIDIA GPU here is not used: the Windows CUDA package needs an RTX 40 series card or newer";
  return "the NVIDIA GPU here is not used, as this is the CPU package. For the CUDA package run the installer again";
#endif
  return {};
}

// Whether `a` keeps more of the original weights than `b`. Peak memory does not say so: some have no figure, and the
// smaller of two can peak higher.
static bool finer(const Precision& a, const Precision& b) { return download_size(a.files) > download_size(b.files); }

bool streams_by_default(const Precision& precision, const std::string& backend) {
  // Only the options, layered as runner_config layers them: the server asks this of every precision for each listing.
  // No "<backend>-<platform>" or "$cpu_platform" entry sets one of the four.
  const auto& config = precision.server_config;
  auto options = config.value("options", json::object());
  if (const auto patches = config.find("$backend"); patches != config.end())
    if (const auto patch = patches->find(backend); patch != patches->end() && patch->contains("options"))
      options.merge_patch(patch->at("options"));
  return options.value("offload", json("none")) != "none" || options.value("dit_offload", false) ||
         options.value("mapped_weights", false) || options.value("stream_denoise_blocks", false);
}

bool measured_on(const Precision& precision, std::string_view backend) {
  const auto peak = precision.memory_by_backend.find(backend);
  if (peak != precision.memory_by_backend.end()) return peak->second.source == "measured";
  return backend == "cuda" && precision.memory_gb_source == "measured";  // the figure without a backend is NVIDIA's
}

// Whether a message may name `other`, listed with less memory, where `precision` does not fit. More weights on disk
// speak against that figure, unless the runner streams them or both figures were measured.
static bool may_name(const Precision& precision, const Precision& other, const std::string& backend) {
  return !finer(other, precision) || (measured_on(precision, backend) && measured_on(other, backend)) ||
         streams_by_default(other, backend);
}

// The default precision is published for a larger card than some: the largest precision that the catalog allows in its
// place ("fallback_on": its quality is checked on that backend) and that fits, or nullptr to keep the default.
static const Precision* smaller_default(const Model& model, const Precision& usual, const Device& device,
                                        std::string_view display_id, std::string* why) {
  const auto& backend = device.backend;
  if (device.keep_default || backend == "cpu" || !device.phone.empty()) return nullptr;
  std::vector<const Precision*> others;
  for (const auto& [tag, precision] : model.precisions) {
    const auto allowed = model.manifest.at("precisions").at(tag).value("fallback_on", std::vector<std::string>{});
    if (tag != usual.tag && contains(allowed, backend) && runs_on(precision, device)) others.push_back(&precision);
  }
  if (others.empty()) return nullptr;
  const auto here = [&](const Precision& precision) {
    const auto home = multimodal_home();
    const auto* selected = with_backend_files(precision, backend);
    return selected && pulled(home, release_files_dir(home), model, *selected);
  };
  // A downloaded default stays: what ran before still runs, with the same model.
  if (here(usual)) return nullptr;
  const auto memory = first_memory(device);
  if (!memory) return nullptr;
  // Whole on the card, down to the published minimum, or streaming the rest by the model's own settings.
  const auto fits = [&](const Precision& precision, double gib) {
    if (minimum_memory_gb(precision, backend) <= gib) return true;
    if (minimum_memory_gb(precision, backend) < memory_gb(precision, backend)) return false;
    return streams_by_default(precision, backend);
  };
  // The measured peak is of the heaviest request (for Qwen Image an edit); "generation_gb" is what a new picture takes.
  const auto needs = model.manifest.at("precisions").at(usual.tag).value("memory_by_backend", json::object())
                         .value(backend, json::object()).value("generation_gb", minimum_memory_gb(usual, backend));
  if (needs <= memory->free || fits(usual, memory->free)) return nullptr;
  std::sort(others.begin(), others.end(), [](const Precision* a, const Precision* b) { return finer(*a, *b); });
  for (const auto* other : others) {
    if (!fits(*other, memory->free) && !(fits(*other, memory->total) && here(*other))) continue;
    if (why) {
      // On a card this small the default only runs with its weights streamed, where the runner can.
      const bool streamed = offload_size_helps(runner_config(model, usual, backend, no_files), device);
      *why = "picked " + model.id + ':' + other->tag + ": " + usual.tag + " needs about " + format_memory_gb(needs) +
             (backend == "metal" ? " and this Mac's GPU can use " + format_memory_gb(memory->free)
                                 : " and this GPU has " + format_memory_gb(memory->free) + " free") + " (to use it anyway: " +
             std::string(display_id.empty() ? model.id : display_id) + ':' + usual.tag +
             (streamed ? " --offload 8GB" : "") + ")";
    }
    return other;
  }
  return nullptr;
}

const Precision& select_precision(const Model& model, std::string_view tag, const Device& device,
                                  std::string_view display_id, std::string* why) {
  const auto preferred = default_precision(model, device.backend);
  const auto chosen = tag.empty() ? preferred : std::string(tag);
  const auto found = model.precisions.find(chosen);
  if (found != model.precisions.end() && contains(found->second.backends, device.backend)) {
    // A platform-limited default (such as kt2n for KittenTTS 2) gives way to the general default on a GPU that is
    // known not to meet its architecture requirement, or to be newer than it was tested on; an explicit precision is
    // never replaced.
    if (tag.empty() && found->second.backend_platforms.contains(device.backend) &&
        (architecture_fits(found->second, device) == false || newer_than_tested(found->second, device))) {
      for (const auto& [name, precision] : model.precisions) {
        if (name != chosen && contains(precision.default_on, device.backend) &&
            architecture_fits(precision, device) != false)
          return precision;
      }
    }
    if (tag.empty()) {
      if (const auto* other = smaller_default(model, found->second, device, display_id, why)) return *other;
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
  if (!device.cpu_reason.empty()) {  // the user hid the GPU that it needs
    throw CliError(2, label + " is not available on CPU, and " + device.cpu_reason,
                   available.empty() ? "change that setting to use the GPU" : "available here: " + joined(available));
  }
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
      auto platforms = limit->second;
      for (auto& platform : platforms) {
        if (platform == "darwin-arm64") platform = "macOS (Apple silicon)";
        if (platform == "ios-arm64") platform = "iPhone";
      }
      throw CliError(2, label + " requires " + device_name(device.backend) + " on " + joined(platforms) +
                           " (selected " + device.label + ")",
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

const Precision& precision_to_run(const Model& model, std::string_view tag, const Device& device,
                                  std::string_view text_encoder, std::string_view display_id, std::string* why) {
  const auto& usual = select_precision(model, tag, device, display_id, why);
  if (!tag.empty()) return usual;
  const auto home = multimodal_home();
  // With nothing left to fetch: a stopped download does not count, nor one with another text encoder.
  const auto downloaded = [&](const Precision& listed) {
    const auto* precision = model.text_encoders.empty() ? &listed : with_text_encoder(listed, text_encoder);
    if (!precision) return false;
    precision = with_backend_files(*precision, device.backend);
    if (!precision) return false;
    if (device.phone.empty()) precision = &installed_form(home, model, *precision, device.backend);
    if (needs_conversion(model, *precision))  // a phone takes release files only
      return device.phone.empty() && converted(*precision, device.backend, converted_dir(home, model, *precision));
    return cached(*precision, release_files_dir(home));
  };
  if (downloaded(usual)) return usual;
  const Precision* best = nullptr;
  for (const auto& [name, precision] : model.precisions) {
    // A larger one may not fit where the default does. Without a size (0) there is no telling.
    if (!finer(usual, precision) || download_size(precision.files) == 0) continue;
    if (!runs_on(precision, device) || newer_than_tested(precision, device) || !downloaded(precision)) continue;
    if (!best || finer(precision, *best)) best = &precision;
  }
  if (!best) return usual;
  if (why) {  // it says so already when `usual` stands in for a default that does not fit this GPU
    *why = "using " + best->tag + ", which is downloaded; the default is " +
           (why->empty() ? usual.tag : default_precision(model, device.backend));
  }
  return *best;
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
                        std::string_view display_id, bool running) {
  check_phone_precision(model, precision, device, display_id);
  // Before a load that would only fail. A download alone needs no driver.
  if (const auto fix = running && device.phone.empty() ? driver_fix(device.backend) : std::string(); !fix.empty()) {
    throw CliError(2, std::string("the ") + (device.backend == "cuda" ? "NVIDIA" : "AMD") + " GPU here has no working driver",
                   fix + ", or use --device cpu");
  }
  if (device.phone.empty() && !cpu_can_run(precision.runner, device.backend)) {
    throw CliError(2, std::string(display_id) + ":" + precision.tag + " needs an ARMv8.2 CPU with dot-product and FP16 "
                          "instructions, which this one lacks",
                   "use a Raspberry Pi 5 or newer, or see what runs here with: multimodal list --all");
  }
  if (!runner_installed(precision.runner, device.backend, device.phone)) {
    throw CliError(2, std::string(display_id) + ":" + precision.tag + " cannot run here: this installation has no " +
                          precision.runner + " runner",
                   "see what runs here with: multimodal list --all");
  }
  const auto needed = device.backend == "cuda" ? cuda_floor(precision, device) : std::nullopt;
  const bool rocm = device.backend == "rocm" && !precision.rocm_gfx.empty();
  if (!needed && !rocm) return;

  const auto architecture = device_architecture(device);
  const auto capability = architecture.capability;
  const auto gfx = architecture.gfx;
  const auto compatible = [&](const Precision& candidate) {
    return contains(candidate.backends, device.backend) && architecture_fits(candidate, device) == true;
  };
  if (compatible(precision)) return;

  const std::string id(display_id);
  std::vector<std::string> alternatives;
  if (const auto other = fitting_gpu(precision)) {  // another card of this computer runs what was asked for
    alternatives.push_back(id + ":" + precision.tag + " --device " + other->name);
  }
  for (const auto& [tag, candidate] : model.precisions) {
    if (compatible(candidate)) alternatives.push_back(id + ":" + tag + " --device " + device.name);
  }
  if (const auto cpu = default_precision(model, "cpu"); !cpu.empty()) {
    alternatives.push_back(id + ":" + cpu + " --device cpu");
  }
  const auto format_capability = [](const std::pair<int, int>& cc) {
    return std::to_string(cc.first) + "." + std::to_string(cc.second);
  };
  const auto required = needed ? "CUDA compute capability " + format_capability(*needed) + "+"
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

bool check_offload(const Model& model, const Precision& precision, const Device& device, const std::string& offload,
                   std::string_view display_id, const std::string& option) {
  const auto runner = runner_config(model, precision, device.backend, no_files).at("models").at(0).at("backend").get<std::string>();
  // On NVIDIA GPUs FLUX.3 keeps off the card what it can by itself, whatever the size.
  const bool fixed = runner == "flux-image-3" && device.backend == "cuda", reads = reads_offload(runner);
  if (offload.empty() || offload == "auto" || offload == "none" || (reads && !fixed)) return reads;
  throw CliError(1, std::string(display_id) + " does not support " + option + (fixed ? " " + offload + " on NVIDIA GPUs" : ""),
                 "leave out " + option + (fixed && option == "--offload" ? ", or use --offload none" : ""));
}

bool offload_size_helps(json config, const Device& device) {
  if (device.backend == "cpu" || device.backend == "metal") return false;  // no separate device memory to free
  auto& entry = config.at("models").at(0);
  set_offload(entry, nullptr, device);  // Wan on a small Radeon card loads by phase, with or without auto
  const auto options = entry.value("options", json::object());
  if (options.value("offload", json("none")) != "none") return false;  // it offloads already
  const auto runner = entry.value("backend", std::string());
  if (!reads_offload(runner) || runner == "wan") return false;
  // Each runner's other settings can already do what a size would.
  if (runner == "qwen-image-21")  // on NVIDIA it streams by itself when short (flash_attention: a part of the blocks)
    return !options.value("stream_denoise_blocks", false) && !(device.backend == "cuda" && options.value("flash_attention", false));
  if ((runner == "flux2-klein" || runner == "flux-image-3" || runner == "z-image" || runner == "moss-image") &&
      device.backend == "cuda")
    return false;  // they stream by themselves
  if (runner == "flux2-klein" || runner == "flux-image-3") return !options.value("stream_text", false);
  // No resident layers is its default: every denoising layer streams already.
  if (runner == "minimax-h3-image") return options.value("resident_denoising_layers", 0) > 0;
  // DiT segments and loading by phase stream.
  if (runner == "edge-wan" || runner == "edge-ltx")
    return options.value("max_vram_gb", 21.0) != 0 && options.value("dit_segment_mb", 0) == 0 &&
           !options.value("stage_weights", false);
  return true;  // z-image and ideogram4
}

bool streams_on_a_full_card(const Model& model, const Precision& precision, const Device& device) {
  if (device.backend != "cuda") return false;
  const auto config = runner_config(model, precision, device.backend, no_files);
  const auto& entry = config.at("models").at(0);
  const auto& runner = entry.at("backend");
  const auto options = entry.value("options", json::object());
  // FLUX.2, Z-Image, MOSS-Image and Qwen Image stream their weights when short of memory, and Drama puts experts on the CPU: they
  // start slower.
  if (runner != "flux2-klein" && runner != "z-image" && runner != "moss-image" &&
      entry.value("name", std::string()) != "drama" &&
      !(runner == "qwen-image-21" && !options.contains("offload") && options.value("flash_attention", false)))
    return false;
  const auto memory = gpu_memory(device);
  return memory && memory->free < memory_gb(precision, device.backend) + runner_context_gib;
}

void set_offload(json& entry, const json& offload, const Device& device) {
  if (!offload.is_null() && reads_offload(entry.at("backend").get_ref<const std::string&>()))
    entry["options"]["offload"] = offload;
  // Drama computes the experts of the first 4 of its 40 MoE layers on the CPU. On an NVIDIA GPU the free memory picks
  // the default; a user's cpu_expert_layers is written after this and wins. Peaks on an RTX 4090, text up to 3,900
  // characters / cloning 46-58 s of audio, and time per second of audio against the engine's 4 layers:
  //   40 layers 6.1 / 9.7 GiB (3.4x), 32 layers 8.1 / 10.9 GiB (2.8x), 4 layers 10.8 / 14.0 GiB, 0 11.5 / 14.0 (0.73x).
  // shortcut: one card measured; move the limits when others are.
  if (entry.value("name", std::string()) == "drama" && device.backend == "cuda") {
    if (const auto memory = gpu_memory(device)) {
      if (memory->free < 11) entry["options"]["cpu_expert_layers"] = memory->free < 9 ? 40 : 32;
      else if (memory->free >= 22) entry["options"]["cpu_expert_layers"] = 0;
    }
  }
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

double default_max_memory(const std::string& requested) {
  // The processor's models take the same memory on a Mac, and other programs need the rest.
  if (build_backend() == "metal" && device_choices().front().id == "metal") return default_max_memory_gib(mac_gpu_memory(), 0);
  // serve loads onto every card that it offers, or only onto the one of --device.
  double cards = 0;
  if (requested.empty()) {
    for (const auto& choice : device_choices()) cards += choice.memory_gb;
  }
  if (cards == 0) {  // with --device, or with a list of visible cards, when serve offers none to choose from
    if (const auto card = first_memory(select_device(requested))) cards = card->total;
  }
  return default_max_memory_gib(total_ram(), cards);
}

json system_info(const Device& device, const fs::path& home) {
  const auto gb = [](double bytes) { return std::round(bytes / 1e7) / 100; };
  // The hardware does not change while the server runs, and asking the driver takes a moment.
  static Kept<json> hardware;
  auto result = hardware([&] {
    json result = {{"device", {{"id", device.name}, {"name", device.label}}}};
    if (!device.phone.empty()) return result;
    if (unusable_virtual_gpu()) result["virtual_gpu"] = true;  // why the page lists no GPU
    if (const auto note = gpu_note(); !note.empty()) result["gpu_note"] = note;  // a card here that is not used
    result["device"]["name"] = hardware_name(device);
    if (const auto memory = first_memory(device)) result["device"]["memory_gb"] = gb(memory->total * gib_in_gb * 1e9);
    if (const auto ram = total_ram()) result["ram_gb"] = gb(static_cast<double>(ram));
    for (const auto& choice : device_choices()) {
      json one = {{"id", choice.id}, {"name", choice.name}};
      if (choice.memory_gb > 0) one["memory_gb"] = gb(choice.memory_gb * gib_in_gb * 1e9);
      result["devices"].push_back(std::move(one));
    }
    return result;
  });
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

std::string smaller_precision_hint(const Model& model, const Precision& precision, const Device& device, bool loaded) {
  const double current = memory_gb(precision, device.backend);
  const auto memory = gpu_memory(device);
  if (!memory || current <= 0) return {};
  // A new runner needs its GPU context beside the measured figure; a loaded one gives its own back and frees its weights.
  // shortcut: those are counted as the size of its files, though some runners keep part of them off the card (Breeze, or
  // with --offload), hence "may"; ask the driver what the process holds if that misleads.
  const double weights = download_size(precision.files) / (1024.0 * 1024.0 * 1024.0);
  const double room = memory->free + (loaded && device.backend != "metal" ? weights : -runner_context_gib);
  std::string_view named;
  double need = 0;
  for (const auto& [tag, candidate] : model.precisions) {
    const double size = memory_gb(candidate, device.backend);
    if (size <= need || size >= current || size > room || !runs_on(candidate, device) || needs_conversion(model, candidate))
      continue;
    if (!may_name(precision, candidate, device.backend)) continue;
    named = tag;
    need = size;
  }
  if (named.empty()) return {};
  return model.id + ":" + std::string(named) + " needs about " + format_memory_gb(need) +
         (loaded ? " and may fit in this one's place" : " and should fit");
}

void warn_low_memory(const Model& model, const Precision& precision, const Device& device, const std::string& offload,
                     std::string_view display_id, bool loading) {
  // Models on the CPU and on Metal take main memory. A phone has its own limit, and --offload moves what a graphics
  // card cannot hold into main memory, for the runners that read it. The video models do that by themselves, up to a point.
  const bool card = device.backend == "cuda" || device.backend == "rocm";
  if (!device.phone.empty() ||
      (card && !offload.empty() && offload != "none" && !(offload == "auto" && model.kind == "video") &&
       check_offload(model, precision, device, "", display_id)))
    return;
  const auto gib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / (uint64_t{1} << 30); };
  // A card that loads the model now counts what is free. Everything else follows the web page: the whole memory, a near
  // miss passes, and a precision without an estimate counts the size of its download.
  const bool free_memory = card && loading;
  // Nothing to judge when the model's own settings here keep weights out of memory until they are used. On a CPU a
  // measured figure still counts, unless it is a resident (RSS) peak without a minimum: that counts mapped file pages.
  // Such a figure says so in its scope.
  const auto peak = precision.memory_by_backend.find(device.backend);
  const bool measured = device.backend == "cpu" && peak != precision.memory_by_backend.end() &&
                        peak->second.source == "measured" &&
                        (peak->second.minimum_gb > 0 || (peak->second.scope.find("RSS") == std::string::npos &&
                                                         peak->second.scope.find("resident") == std::string::npos));
  if (!free_memory && !measured) {
    const auto options = runner_config(model, precision, device.backend, no_files).at("models").at(0).value("options", json::object());
    if (options.value("offload", json("none")) != "none" || options.value("dit_offload", false) ||
        options.value("mapped_weights", false))
      return;
  }
  const auto needs = [&](const Precision& candidate) {
    const auto estimate = minimum_memory_gb(candidate, device.backend);
    return estimate > 0 || free_memory ? estimate : gib(download_size(candidate.files));
  };
  const auto required = needs(precision);
  if (required <= 0) return;
  double have = 0;
  const bool metal = device.backend == "metal";
  if (!card && !metal) {
    have = gib(total_ram());
  } else if (const auto memory = gpu_memory(device)) {
    have = loading ? memory->free : memory->total;
  }
  const double limit = free_memory ? have : have * 1.05;
  if (have <= 0 || required <= limit) return;
  static std::set<std::string> said;  // several recordings come through here one after the other
  if (!said.insert(model.id + ':' + precision.tag).second) return;
  const std::string id(display_id);
  const auto preferred = default_precision(model, device.backend);
  std::vector<std::string> alternatives;
  for (const auto& [tag, candidate] : model.precisions) {
    const auto estimate = needs(candidate);
    if (estimate > 0 && estimate <= limit && contains(candidate.backends, device.backend) &&
        may_name(precision, candidate, device.backend)) {
      if (tag == preferred) alternatives.insert(alternatives.begin(), id + ":" + tag + " (default)");
      else alternatives.push_back(id + ":" + tag);
    }
  }
  if (card && (model.kind == "video" || alternatives.empty())) {
    const auto config = runner_config(model, precision, device.backend, no_files);
    const auto& runner = config.at("models").at(0).at("backend");
    if (runner != "wan" && (model.kind == "video" || offload_size_helps(config, device)))
      alternatives.push_back("--offload 8GB");
  }
  std::cerr << "warning: " << id << ':' << precision.tag << " needs about " << format_memory_gb(required)
            << (card ? " and this GPU has " : metal ? " of memory and this Mac's GPU can use "
                                                    : " of memory and this computer has ") << format_memory_gb(have)
            << (free_memory ? " free" : "");
  if (!alternatives.empty()) std::cerr << " (try " << joined(alternatives, " or ") << ")";
  std::cerr << '\n';
}

std::string first_model(const Catalog& catalog, std::string_view kind) {
  static constexpr std::pair<std::string_view, std::string_view> usual[] = {
      {"speech", "kokoro"}, {"speech", "kitten-tts"}, {"transcription", "whisper-turbo"},
      {"transcription", "kitten-asr-tiny"}, {"image", "flux"}};
  for (const auto& [does, name] : usual)
    if (does == kind && catalog.find(name)) return std::string(name);
  for (const auto* model : catalog.all())
    if (model->kind == kind) return model->id;
  return "";
}

std::string full_package_hint(const Catalog& catalog) {
  if (catalog.find("kokoro") && catalog.find("whisper-turbo") && catalog.find("flux")) return "";
  return "this package has only some of the models. For all of them: "
#ifdef _WIN32
         "irm https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.ps1 | iex";
#else
         "curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh";
#endif
}

std::string model_hint(const Catalog& catalog, std::string_view query) {
  std::string typed(query);
  std::transform(typed.begin(), typed.end(), typed.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  std::vector<std::string> matches;
  // A model fits when its name or one of its other names does.
  const auto add = [&](const auto& fits) {
    for (const auto* model : catalog.all()) {
      if (matches.size() == 2) return;
      if (fits(model->id) || std::any_of(model->aliases.begin(), model->aliases.end(), fits)) matches.push_back(model->id);
    }
  };
  if ((typed == "qwen3-tts" || typed == "qwen-tts") && catalog.find("qwen3-tts-custom")) {
    matches = {"qwen3-tts-custom", "qwen3-tts-base"};
  } else if (!typed.empty() && typed.size() <= 64) {
    // No model name is long, and a request to the server may send megabytes, so a long one is not compared.
    // The same name in other letters, then names that start with it.
    add([&](const std::string& name) { return name == typed; });
    if (matches.empty()) add([&](const std::string& name) { return name.starts_with(typed); });
    // A typing slip: the closest names, one letter away, or two in a longer name.
    const std::size_t slips = typed.size() < 4 ? 0 : typed.size() < 6 ? 1 : 2;
    for (std::size_t letters = 1; matches.empty() && letters <= slips; ++letters)
      add([&](const std::string& name) { return edits(typed, name) <= letters; });
    // Another name of the same family, such as kokoro-v1.0: the longest part before a dash that some model has.
    for (auto dash = typed.rfind('-'); matches.empty() && dash != std::string::npos && dash >= 4;
         dash = typed.rfind('-', dash - 1)) {
      const auto family = typed.substr(0, dash);
      add([&](const std::string& name) { return name == family; });
      if (matches.empty()) add([&](const std::string& name) { return name.starts_with(family + "-"); });
    }
  }
  if (!matches.empty()) return "did you mean " + joined(matches, " or ") + "? See: multimodal list --all";
  if (auto hint = full_package_hint(catalog); !hint.empty()) return hint;
  return "there are no chat models here; try kokoro (speech), whisper-turbo (transcripts) or flux (images). "
         "See: multimodal list --all";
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

std::string prepare_inputs(const Model& model, const CliOptions& options, json& inputs, bool* live) {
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
    if (live && model.kind == "speech" && options.play && !options.json) {
      *live = true;
      return {};
    }
    auto text = read_stdin();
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
    if (inputs.contains("video")) preferred = "retake";
    else if (inputs.contains("audio_reference") || inputs.contains("audio")) preferred = "a2v";
    else if (inputs.contains("end_image")) preferred = inputs.contains("image") ? "flf2v" : "e2v";
    else preferred = inputs.contains("image") ? "i2v" : "t2v";
  }
  return contains(model.tasks, preferred) ? preferred : model.tasks.front();
}

}  // namespace mm
