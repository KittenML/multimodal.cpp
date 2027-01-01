#include "vc/platform/usable_cpus.h"
#include "runner.h"

#include "bundled_dlls.h"
#include "iphone.h"
#include "log_lines.h"
#include "request.h"
#include "request_timeout.h"

#include "httplib.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string_view>
#include <system_error>
#include <thread>

#include "stop_thread.h"
#include <type_traits>
#include <utility>
#include <vector>

#include "vc/ready.h"
#if defined(_WIN32)
#include "vc/windows_process.h"
#include <psapi.h>
#else
#include "vc/posix_process.h"
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif
#include <unistd.h>
#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#if defined(__APPLE__)
#include <crt_externs.h>
#include <libproc.h>
#include <mach-o/dyld.h>
#else
extern char** environ;
#endif
#endif

#ifndef MM_INSTALL_PREFIX_RELATIVE_DIR
#define MM_INSTALL_PREFIX_RELATIVE_DIR ".."
#endif
#ifndef MM_INSTALL_LIBEXEC_DIR
#define MM_INSTALL_LIBEXEC_DIR "libexec"
#endif

namespace mm {
namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

fs::path env_path(const char* name) {
#if defined(_WIN32)
    const auto wide_name = fs::path(name).wstring();
    const auto size = GetEnvironmentVariableW(wide_name.c_str(), nullptr, 0);
    if (size == 0) return {};
    std::wstring value(size, L'\0');
    const auto length = GetEnvironmentVariableW(wide_name.c_str(), value.data(), size);
    if (length == 0 || length >= size) return {};
    value.resize(length);
    return value;
#else
    const char* value = std::getenv(name);
    return value ? fs::path(value) : fs::path{};
#endif
}

fs::path executable_path() {
#if defined(_WIN32)
    return vc::win::executable_path();
#elif defined(__APPLE__)
    std::vector<char> path(1024);
    auto size = static_cast<uint32_t>(path.size());
    if (_NSGetExecutablePath(path.data(), &size) != 0) path.resize(size);
    if (_NSGetExecutablePath(path.data(), &size) == 0) return fs::canonical(path.data());
    return {};
#else
    std::error_code error;
    auto exe = fs::read_symlink("/proc/self/exe", error);
#if defined(__ANDROID__)
    // Termux's termux-exec starts programs as `linker64 PROGRAM`, so /proc/self/exe names the system linker.
    // dladdr reports the absolute path the linker loaded this program from.
    if (const auto name = exe.filename(); name == "linker64" || name == "linker") {
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&executable_path), &info) && info.dli_fname) exe = info.dli_fname;
    }
#endif
    return exe;
#endif
}

std::string path_arg(const fs::path& path) {
    const auto bytes = path.u8string();
    return {bytes.begin(), bytes.end()};
}

#if defined(_WIN32)
void use_bundled_dlls(const fs::path& binary, RunOptions& options) {
    std::string bundled;
    for (const auto& folder : bundled_dll_folders(binary.parent_path())) bundled += path_arg(folder) + ";";
    if (bundled.empty()) return;
    const auto path = options.environment.find("PATH");
    const auto previous = path == options.environment.end() ? path_arg(env_path("PATH")) : path->second;
    options.environment["PATH"] = bundled + previous;
}
#endif

fs::path utf8_arg_path(const std::string& value) {
    return fs::path(std::u8string(value.begin(), value.end()));
}

void use_bundled_runtimes(RunOptions& options) {
    const auto runtime = frontend_prefix() / MM_INSTALL_LIBEXEC_DIR / "multimodal" / "runtime";
#if defined(_WIN32)
    const auto espeak = runtime / "libespeak-ng.dll";
#elif defined(__APPLE__)
    const auto espeak = runtime / "libespeak-ng.1.dylib";
#elif defined(__ANDROID__)
    const auto espeak = runtime / "libespeak-ng.so";
#else
    const auto espeak = runtime / "libespeak-ng.so.1";
#endif
    if (fs::is_regular_file(espeak)) options.environment.emplace("AUDIOCPP_ESPEAK_LIBRARY", path_arg(espeak));
    const auto data = runtime / "espeak-ng-data";
    if (fs::is_directory(data)) options.environment.emplace("AUDIOCPP_ESPEAK_DATA", path_arg(data));
    const auto rocblas = runtime / "rocblas" / "library";
    if (options.backend == "rocm" && fs::is_directory(rocblas)) {
        options.environment.emplace("ROCBLAS_TENSILE_LIBPATH", path_arg(rocblas));
    }
    const auto hipblaslt = runtime / "hipblaslt" / "library";
    if (options.backend == "rocm" && fs::is_directory(hipblaslt)) {
        options.environment.emplace("HIPBLASLT_TENSILE_LIBPATH", path_arg(hipblaslt));
    }
}

// Both the normal model runner and its no-model-load probes must see the same bundled libraries and defaults.
RunOptions runner_launch_options(const fs::path& binary, const std::string& runner, const RunOptions& options) {
    auto result = options;
    use_bundled_runtimes(result);
#if defined(_WIN32)
    use_bundled_dlls(binary, result);
#endif
    // CPU speech runners get a short OpenMP wait unless the user chose a wait setting. Image and video keep the
    // default: their threads meet at every step of a long graph, and sleeping there slows generation.
    [[maybe_unused]] const bool cpu_speech = options.backend == "cpu" && runner != "image" && runner != "video";
#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
    // Kitten ASR's GPU runner links the shared ggml, whose CPU backends use OpenMP. Decoding runs a small CPU graph per
    // token, and with the default wait the idle threads spin between them: a server on a 14-core Skylake answered 4 to
    // 10 % later, and CPU time rose by 60 % or more.
    const bool kitten_gpu = runner == "kitten-asr" && options.backend != "cpu";
    if ((cpu_speech || kitten_gpu) && !std::getenv("GOMP_SPINCOUNT") && !std::getenv("OMP_WAIT_POLICY")) {
        // Mithi's waiting teams used to count against the CPUs, so libgomp waited 100 iterations whatever it was told.
        // Now that they end (see openmp_team.h), 1000 made concurrent requests 5 to 12 % slower (8 cores, 16 threads).
        const char* speech_spin = runner == "mithi" ? "100" : "1000";
        result.environment.emplace("GOMP_SPINCOUNT", cpu_speech ? speech_spin : "30000");
    }
#elif defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    // Parakeet computes with one OpenMP team, as many threads as CPUs (see openmp_team.h), so libgomp spins its waiting
    // threads. With the default count a request beside one busy program took 1.6 to 2 times as long (16 Arm cores);
    // with 20000 it stays within a few percent of what it took while they slept, and still gains when idle.
    // Qwen3-ASR runs in the same runner but computes with half as many threads, so its two teams already fit the CPUs:
    // it keeps both teams and the default wait.
    if (cpu_speech && runner == "gguf-asr" && options.model == "parakeet" && !std::getenv("GOMP_SPINCOUNT") &&
        !std::getenv("OMP_WAIT_POLICY")) {
        result.environment.emplace("GOMP_SPINCOUNT", "20000");
    }
#elif defined(_WIN32)
    // Only where it was measured to end stalls on a busy CPU without slowing an idle request by much. Others, such
    // as cohere-asr, qwen-tts and kitten2 (KittenTTS 2 ternary), got slower when idle, so they keep the default.
    const bool short_wait = cpu_speech && (runner == "whisper" || runner == "kokoro" || runner == "kitten-tts" ||
                                           runner == "indic" || runner == "mithi");
    // The runners use LLVM's OpenMP, which reads KMP_BLOCKTIME, and Microsoft's, which reads OMP_WAIT_POLICY.
    if (short_wait && !std::getenv("KMP_BLOCKTIME") && !std::getenv("OMP_WAIT_POLICY")) {
        result.environment.emplace("KMP_BLOCKTIME", "0");
        result.environment.emplace("OMP_WAIT_POLICY", "PASSIVE");
    }
#elif defined(__ANDROID__)
    // LLVM OpenMP busy-waits 200 ms by default, and on a Galaxy S25 a one-shot request could take several times longer.
    // Inferred (traced only in a depth test program): waiting threads hold the cores that the threads they wait for
    // are queued on. Only runners timed on the phone are listed; cohere-asr got slower with 1 ms (Moonshine, 14%).
    const bool short_wait = cpu_speech && (runner == "gguf-asr" || runner == "whisper" || runner == "kitten-tts" ||
                                           runner == "kokoro");
    if (short_wait && !std::getenv("KMP_BLOCKTIME") && !std::getenv("OMP_WAIT_POLICY")) {
        result.environment.emplace("KMP_BLOCKTIME", "1");
    }
#endif
    // OpenMP starts a thread for every CPU it sees, and a CPU quota hides none.
    if (const unsigned usable = vc::platform::usable_cpus();
        usable < vc::platform::affinity_cpus() && !std::getenv("OMP_NUM_THREADS")) {
        result.environment.emplace("OMP_NUM_THREADS", std::to_string(usable));
    }
    result.environment["ED_LTX_STUCK_EXIT"] = std::to_string(runner_stuck_exit);
    if (runner == "gguf-asr" && options.backend == "cuda") {
        result.environment["GGML_CUDA_MMQ_PREC"] = "q8";
    }
    return result;
}

fs::path cache_home() {
    if (auto home = env_path("MULTIMODAL_HOME"); !home.empty()) return home;
#if defined(_WIN32)
    if (auto base = env_path("LOCALAPPDATA"); !base.empty()) return base / "multimodal";
#else
    if (auto base = env_path("HOME"); !base.empty()) return base / ".cache" / "multimodal";
#endif
    throw RunnerError("cannot locate the cache directory");
}

int unused_port() {
    const auto sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == INVALID_SOCKET) throw RunnerError("cannot open a loopback socket for the runner");
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
#if defined(_WIN32)
    int size = sizeof(address);
#else
    socklen_t size = sizeof(address);
#endif
    auto* endpoint = reinterpret_cast<sockaddr*>(&address);
    const bool bound = ::bind(sock, endpoint, size) == 0 && ::getsockname(sock, endpoint, &size) == 0;
    httplib::detail::close_socket(sock);
    if (!bound) throw RunnerError("cannot allocate a loopback port for the runner");
    return ntohs(address.sin_port);
}

void verbose_line(const std::string& message) {
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    std::cerr << message;
}

bool mentions(std::string_view text, std::string_view word) {
    return text.find(word) != std::string_view::npos;
}

bool stack_frame(std::string_view line) {
    const auto start = line.find_first_not_of(" \t");
    if (start == std::string_view::npos) return false;
    line.remove_prefix(start);
    return mentions(line, ") [0x") ||
           (line.size() > 1 && line[0] == '#' && std::isdigit(static_cast<unsigned char>(line[1]))) ||
           line.starts_with("frame #") || line.starts_with("Backtrace:");
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
    return value;
}

bool memory_failure(std::string_view text) {
    return mentions(text, "out of memory") || mentions(text, "out_of_memory") ||
           mentions(text, "failed to allocate") || mentions(text, "does not fit") || mentions(text, "bad_alloc") ||
           mentions(text, "cannot allocate memory") || mentions(text, "could not map") ||
           mentions(text, "insufficient memory") ||  // Metal
           mentions(text, "resource allocation failed") || mentions(text, "not enough memory or address space");
}

std::string missing_library(std::string_view line) {
    for (const std::string_view marker : {"error while loading shared libraries: ", "Library not loaded: "}) {
        if (const auto start = line.find(marker); start != std::string_view::npos) {
            const auto name = line.substr(start + marker.size());
            return std::string(name.substr(0, name.find_first_of(":\r\n")));
        }
    }
    return {};
}

constexpr std::string_view scratch_full = "not enough disk space for temporary model weights";

std::string runner_log_error(const fs::path& path) {
    std::ifstream log(path);
    std::string line, best;
    int priority = 0;
    while (std::getline(log, line)) {
        if (stack_frame(line) || line.empty()) continue;
        if (line.back() == '\r') line.pop_back();
        int candidate = 0;
        if (line.starts_with('{')) {
            const auto entry = nlohmann::json::parse(line, nullptr, false);
            if (!entry.is_object()) continue;
            const auto error = entry.find("error");
            const auto level = entry.find("level");
            const auto event = entry.find("event");
            const auto message = entry.find("message");
            if (error != entry.end() && error->is_string()) {
                line = error->get<std::string>();
                candidate = 3;
            } else if (level != entry.end() && *level == "error" && message != entry.end() && message->is_string()) {
                line = message->get<std::string>();
                candidate = 2;
            }
            if (candidate && event != entry.end() && *event == "start_failed") candidate = 4;
        } else {
            // The later start_failed event only says that the model could not load.
            if (mentions(line, "cannot write the converted weights to the temporary folder "
                               "(ED_MAPPED_SCRATCH_DIR, default /var/tmp): No space left on device"))
                return std::string(scratch_full);
            const auto text = lower(line);
            if (!missing_library(line).empty() || mentions(text, "unsupported type combination")) candidate = 4;
            else if (memory_failure(text)) candidate = 3;
            else if (text.starts_with("error:") || text.starts_with("fatal:") ||
                     mentions(text, "ggml_assert") || mentions(text, "assertion failed")) candidate = 2;
        }
        if (candidate && candidate >= priority && !line.empty()) {
            best = line;
            priority = candidate;
        }
    }
    if (const auto marker = best.find(": mm_model_load("); marker != std::string::npos) {
        if (const auto body = best.find("): ", marker); body != std::string::npos) best.erase(0, body + 3);
    }
    return best;
}

// What the log says of a port that could not be opened. Empty if it says nothing of that.
std::string listen_failure(const fs::path& path) {
    std::ifstream log(path);
    for (std::string line; std::getline(log, line);) {
        line.erase(0, line.find('{'));  // text without a line end can stand before it
        const auto entry = nlohmann::json::parse(line, nullptr, false);
        if (!entry.is_object() || !entry.contains("event") || entry["event"] != "listen_failed") continue;
        if (const auto error = entry.find("error"); error != entry.end() && error->is_string())
            return error->get<std::string>();
    }
    return {};
}

RunnerError describe_failure(const fs::path& log, std::string_view model, bool loading,
                             std::string_view exit_detail, std::string message, bool local_weights = false) {
    if (message.empty()) {
        message = loading ? "runner exited before it was healthy" : "runner exited before completing inference";
        message += exit_detail;
    }
    const auto text = lower(message);
    const bool port_taken = loading && text.starts_with("listen on ");
    // The error that names a failed load often leaves out why: only an earlier line of the log says that memory ran out.
    const bool oom = !port_taken && message != scratch_full &&
                     (memory_failure(text) || (loading && runner_out_of_memory(log)));
    if (oom && !mentions(text, "memory")) message += ": out of memory";
    std::string hint;
    if (message == scratch_full) {
        hint = "free disk space or set ED_MAPPED_SCRATCH_DIR to a folder on a drive with more room";
    } else if (const auto library = missing_library(message); !library.empty()) {
        hint = "restore the missing runtime library " + library + " beside the runner";
    } else if (exit_detail == " (exit 127)" || exit_detail == " (exit 3221225781)") {
        hint = "restore the runner's bundled runtime libraries or reinstall its archive";
    } else if (local_weights && !oom && mentions(text, "kokoro gguf") &&
               (mentions(text, "sha-256") || mentions(text, ".sha256"))) {
        hint = "keep the matching .gguf.sha256 file beside your local Kokoro GGUF";
    } else if (local_weights && !oom && mentions(text, "gguf lacks") && mentions(text, "whisper.")) {
        hint = "set weights to a compatible Whisper Turbo GGUF";
    } else if (local_weights && !oom && mentions(text, "not a kokoro gguf")) {
        hint = "set weights to a compatible Kokoro-82M GGUF";
    } else if (mentions(text, "pack revision") || mentions(text, "checksum") || mentions(text, "sha-256") ||
               (mentions(text, ".gguf") && (mentions(text, "invalid") || mentions(text, "could not open") ||
                                           mentions(text, "no such file")))) {
        hint = local_weights ? "check that the file given by --set weights matches this model and precision"
                             : "verify that the model files match this catalog revision with multimodal pull " + std::string(model);
    } else if (mentions(text, "nvidia driver r570 or newer")) {  // the KittenTTS GPU engine; its models all run on a CPU
        hint = "to run it on the processor, choose Run on: Processor in Settings, or add --device cpu in a terminal";
    } else if (mentions(text, "compute capability") || mentions(text, "requires gfx") ||
               mentions(text, "unsupported gpu") || mentions(text, "no kernel image") ||
               mentions(text, "invalid kernel file")) {
        hint = "use a GPU architecture supported by this model or try --device cpu";
    } else if (mentions(text, "unsupported type combination")) {
        hint = "the runner crashed while converting weight tensors; try the default precision or --device cpu";
    } else if (oom) {
        hint = device_memory_hint;
    } else if (exit_detail.starts_with(" (signal ") || exit_detail.starts_with(" (Windows exception ")) {
        hint = "the runner crashed" + std::string(exit_detail) + "; see the runner log for the failing backend operation";
    } else {
        hint = loading ? "see the runner log for the final startup error" : "see the runner log for why it stopped";
    }
    using LoadFailure = RunnerError::LoadFailure;
    const auto load_failure = !loading     ? LoadFailure::none
                              : port_taken ? LoadFailure::port_taken
                              : oom        ? LoadFailure::out_of_memory
                                           : LoadFailure::exited;
    return RunnerError(std::string(model) + (loading ? " could not load: " : " generation failed: ") + message,
                       log, std::move(hint), load_failure);
}

// Prints the runner's log as it grows: all of it with --verbose, else only its notes (a run that is slower than usual).
void follow_log(StopToken stop, const fs::path& path, bool all) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return;
    std::string line;
    const auto show = [&] {
        if (all ? !stack_frame(line) : line.starts_with("note: "))
            verbose_line((all ? "[runner] " : "") + line + "\n");
    };
    for (;;) {
        for (; next_line(input, line); line.clear()) show();
        if (stop.stop_requested()) {
            if (!line.empty()) show();
            return;
        }
        stop.sleep_for(50ms);  // until the runner has ended: then the command must not wait
    }
}

// Whether the runner has written to its log that it listens. `line` keeps the unfinished last line for the next call.
bool says_ready(std::istream& log, std::string& line) {
    for (; next_line(log, line); line.clear()) {
        line.erase(0, line.find('{'));  // text without a line end can stand before it
        const auto entry = nlohmann::json::parse(line, nullptr, false);
        if (entry.is_object() && entry.contains("event") && entry["event"] == "ready") return true;
    }
    return false;
}

#if defined(_WIN32)
unsigned long process_id() { return GetCurrentProcessId(); }
#else
pid_t process_id() { return getpid(); }
#endif

}  // namespace

struct RunnerHandle::Process {
    std::mutex mutex;
    StopThread log_follower;
    std::string exit_detail;
    int exit_code = -1;

#if defined(_WIN32)
    vc::win::Handle process;
    vc::win::Handle job;
    vc::win::Handle parent_pipe;
    vc::win::Handle ready;
    DWORD pid = 0;

    void launch(const std::vector<std::string>& args, const fs::path& binary, const fs::path& log,
                const RunOptions& options) {
        auto fail = [&](const std::string& operation) {
            throw RunnerError(operation + " (Windows error " + std::to_string(GetLastError()) + ")", log);
        };
        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        vc::win::Handle output(CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                           &inherit, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
        if (!output) fail("cannot create the runner log");
        HANDLE read_end = nullptr, write_end = nullptr;
        if (!CreatePipe(&read_end, &write_end, &inherit, 0)) fail("cannot create the runner stdin pipe");
        vc::win::Handle input(read_end);
        parent_pipe.reset(write_end);
        if (!SetHandleInformation(parent_pipe.get(), HANDLE_FLAG_INHERIT, 0))
            fail("cannot configure the runner stdin pipe");
        ready.reset(CreateEventW(&inherit, TRUE, FALSE, nullptr));
        if (!ready) fail("cannot create the runner event");
        std::wstring command;
        for (const auto& arg : args) {
            if (!command.empty()) command += L" ";
            command += vc::win::quote_argument(arg);
        }
        std::vector<std::string> overrides;
        for (const auto& [key, value] : options.environment) overrides.push_back(key + "=" + value);
        overrides.insert(overrides.end(), {"MM_API_KEYS=", "HF_TOKEN=",
            std::string(vc::ready_event) + "=" + std::to_string(reinterpret_cast<std::uintptr_t>(ready.get()))});
        auto environment = vc::win::environment(overrides);
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        std::vector<std::byte> buffer(size);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer.data());
        if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) fail("cannot prepare the runner");
        const std::unique_ptr<std::remove_pointer_t<LPPROC_THREAD_ATTRIBUTE_LIST>,
                              decltype(&DeleteProcThreadAttributeList)> attributes(
            list, DeleteProcThreadAttributeList);
        HANDLE handles[] = {input.get(), output.get(), ready.get()};
        if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof(handles),
                                       nullptr, nullptr)) {
            fail("cannot redirect the runner log");
        }
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = input.get();
        startup.StartupInfo.hStdOutput = output.get();
        startup.StartupInfo.hStdError = output.get();
        startup.lpAttributeList = list;
        PROCESS_INFORMATION child{};
        const DWORD flags = CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT |
                            EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED;
        if (!CreateProcessW(binary.c_str(), command.data(), nullptr, nullptr, TRUE, flags,
                            environment.data(), nullptr, &startup.StartupInfo, &child)) {
            fail("cannot start the runner");
        }
        vc::win::Handle thread(child.hThread);
        process.reset(child.hProcess);
        pid = child.dwProcessId;
        job.reset(CreateJobObjectW(nullptr, nullptr));
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (job && (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)) ||
                    !AssignProcessToJobObject(job.get(), process.get()))) {
            job.reset();
        }
        if (ResumeThread(thread.get()) == DWORD(-1)) fail("cannot resume the runner");
    }

    bool said_ready() const { return WaitForSingleObject(ready.get(), 0) == WAIT_OBJECT_0; }

    bool alive() {
        if (!process) return false;
        if (WaitForSingleObject(process.get(), 0) == WAIT_TIMEOUT) return true;
        DWORD code = 0;
        if (GetExitCodeProcess(process.get(), &code)) {
            exit_code = static_cast<int>(code);
            if (code >= 0xc0000000 && code != 0xc0000135) {
                std::ostringstream detail;
                detail << " (Windows exception 0x" << std::hex << code << ')';
                exit_detail = detail.str();
            } else exit_detail = " (exit " + std::to_string(code) + ")";
        }
        process.reset();
        job.reset();
        return false;
    }

    void stop() noexcept {
        if (!process) return;
        if (GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) &&
            WaitForSingleObject(process.get(), 3000) == WAIT_OBJECT_0) {
            process.reset();
            job.reset();
            return;
        }
        if (job) TerminateJobObject(job.get(), 1);
        else TerminateProcess(process.get(), 1);
        WaitForSingleObject(process.get(), INFINITE);
        process.reset();
        job.reset();
    }
#else
    pid_t pid = -1;
    int parent_end = -1;  // of the runner's standard input

    ~Process() {
        if (parent_end >= 0) ::close(parent_end);
    }

    void launch(std::vector<std::string>& args, const fs::path& binary, const fs::path& log,
                const RunOptions& options) {
        auto check = [&](int error) {
            if (error != 0) {
                throw RunnerError("cannot start the runner: " + std::generic_category().message(error), log);
            }
        };
        int ends[2];
        if (vc::socketpair_cloexec(ends) != 0) check(errno);
        parent_end = ends[1];
        const auto close_input = httplib::detail::scope_exit([&] { ::close(ends[0]); });
        posix_spawn_file_actions_t actions;
        check(posix_spawn_file_actions_init(&actions));
        const auto destroy_actions = [](auto* value) { posix_spawn_file_actions_destroy(value); };
        const std::unique_ptr<posix_spawn_file_actions_t, decltype(destroy_actions)> close_actions(&actions, destroy_actions);
        check(posix_spawn_file_actions_adddup2(&actions, ends[0], STDIN_FILENO));
        if (ends[0] != STDIN_FILENO) check(posix_spawn_file_actions_addclose(&actions, ends[0]));
        check(posix_spawn_file_actions_addclose(&actions, parent_end));
        check(posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600));
        check(posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO));

        posix_spawnattr_t attributes;
        check(posix_spawnattr_init(&attributes));
        const auto destroy_attributes = [](auto* value) { posix_spawnattr_destroy(value); };
        const std::unique_ptr<posix_spawnattr_t, decltype(destroy_attributes)> close_attributes(&attributes, destroy_attributes);
        sigset_t defaults, unblock;
        sigemptyset(&defaults);
        sigaddset(&defaults, SIGINT);
        sigaddset(&defaults, SIGTERM);
        sigaddset(&defaults, SIGHUP);
        sigaddset(&defaults, SIGPIPE);
        sigemptyset(&unblock);
        short flags = POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK;
#if defined(__APPLE__)
        flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
        check(posix_spawnattr_setflags(&attributes, flags));
        check(posix_spawnattr_setpgroup(&attributes, 0));
        check(posix_spawnattr_setsigdefault(&attributes, &defaults));
        check(posix_spawnattr_setsigmask(&attributes, &unblock));

        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
#if defined(__APPLE__)
        char** inherited = *_NSGetEnviron();
#else
        char** inherited = environ;
#endif
        std::vector<char*> environment;
        for (auto p = inherited; *p; ++p) {
            const std::string_view entry(*p);
            const std::string key(entry.substr(0, entry.find('=')));
            if (key != "MM_API_KEYS" && key != "HF_TOKEN" && !options.environment.contains(key)) environment.push_back(*p);
        }
        std::vector<std::string> overrides;
        for (const auto& [key, value] : options.environment) {
            if (key != "MM_API_KEYS" && key != "HF_TOKEN") overrides.push_back(key + "=" + value);
        }
        for (auto& override : overrides) environment.push_back(override.data());
        environment.push_back(nullptr);
        pid_t child = -1;
        check(posix_spawn(&child, binary.c_str(), &actions, &attributes, argv.data(), environment.data()));
        pid = child;
    }

    bool said_ready() const {
        char byte;
        return recv(parent_end, &byte, 1, MSG_DONTWAIT) == 1;
    }

    bool alive() {
        if (pid <= 0) return false;
        int status = 0;
        const auto result = waitpid(pid, &status, WNOHANG);
        if (result == 0 || (result < 0 && errno == EINTR)) return true;
        pid = -1;
        if (result > 0 && WIFEXITED(status)) {
            exit_code = WEXITSTATUS(status);
            exit_detail = " (exit " + std::to_string(exit_code) + ")";
        }
        if (result > 0 && WIFSIGNALED(status)) exit_detail = " (signal " + std::to_string(WTERMSIG(status)) + ")";
        return false;
    }

    void stop() noexcept {
        if (pid <= 0) return;
        ::kill(-pid, SIGTERM);
        const auto deadline = Clock::now() + 3s;
        int status;
        for (;;) {
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result > 0 || (result < 0 && errno != EINTR)) break;
            if (Clock::now() >= deadline) {
                ::kill(-pid, SIGKILL);
                while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
                break;
            }
            std::this_thread::sleep_for(1ms);  // macOS cannot wait for the end of a process with a time limit
        }
        pid = -1;
    }
#endif
};

RunnerError::RunnerError(const std::string& message, fs::path log, std::string hint, LoadFailure load_failure)
    : std::runtime_error(message), log_path(std::move(log)), hint(std::move(hint)), load_failure(load_failure) {}

RunnerHandle::RunnerHandle() = default;
RunnerHandle::~RunnerHandle() { stop_runner(*this); }

RunnerHandle::RunnerHandle(RunnerHandle&& other) noexcept
    : port(std::exchange(other.port, 0)), log_path(std::move(other.log_path)), config_lifetime(std::move(other.config_lifetime)), process_(std::move(other.process_)),
      remote_(std::move(other.remote_)) {}

RunnerHandle& RunnerHandle::operator=(RunnerHandle&& other) noexcept {
    if (this != &other) {
        stop_runner(*this);
        config_lifetime = std::move(other.config_lifetime);
        port = std::exchange(other.port, 0);
        log_path = std::move(other.log_path);
        process_ = std::move(other.process_);
        remote_ = std::move(other.remote_);
    }
    return *this;
}

RunnerHandle remote_runner(int port, fs::path log, std::unique_ptr<RemoteRunner> remote) {
    RunnerHandle handle;
    handle.port = port;
    handle.log_path = std::move(log);
    handle.remote_ = std::move(remote);
    return handle;
}

RunnerError runner_failure(const fs::path& log, std::string_view model, bool loading, const std::string& exit_detail) {
    return describe_failure(log, model, loading, exit_detail, runner_log_error(log));
}

ToolProcess::ToolProcess() = default;
ToolProcess::~ToolProcess() { stop(); }
ToolProcess::ToolProcess(ToolProcess&& other) noexcept
    : process_(std::move(other.process_)), exit_code_(other.exit_code_) {}
ToolProcess& ToolProcess::operator=(ToolProcess&& other) noexcept {
    if (this != &other) {
        stop();
        process_ = std::move(other.process_);
        exit_code_ = other.exit_code_;
    }
    return *this;
}

void ToolProcess::start(std::vector<std::string> args, const fs::path& log,
                        const std::map<std::string, std::string>& environment) {
    if (args.empty()) throw RunnerError("no helper program to start");
    RunOptions options;
    options.environment = environment;
    process_ = std::make_unique<RunnerHandle::Process>();
    const fs::path binary = utf8_arg_path(args.front());
    process_->launch(args, binary, log, options);
}

bool ToolProcess::alive() {
    if (!process_) return false;
    const std::lock_guard lock(process_->mutex);
    const bool running = process_->alive();
    if (!running) exit_code_ = process_->exit_code;
    return running;
}

int ToolProcess::wait() {
    while (alive()) std::this_thread::sleep_for(20ms);
    return exit_code_;
}

void ToolProcess::stop() noexcept {
    if (!process_) return;
    const std::lock_guard lock(process_->mutex);
    process_->stop();
}

ToolResult run_tool(const std::vector<std::string>& args, std::chrono::seconds timeout,
                    const std::map<std::string, std::string>& environment, const std::function<bool()>& wanted) {
    static std::atomic_uint64_t sequence{0};
    const auto log = fs::temp_directory_path() / ("multimodal-tool-" + std::to_string(process_id()) + "-" +
                                                  std::to_string(sequence.fetch_add(1)) + "-" +
                                                  std::to_string(Clock::now().time_since_epoch().count()) + ".log");
    ToolResult result;
    {
        ToolProcess tool;
        tool.start(args, log, environment);
        const auto deadline = Clock::now() + timeout;
        while (tool.alive() && Clock::now() < deadline && (!wanted || wanted())) std::this_thread::sleep_for(20ms);
        if (tool.alive()) {
            tool.stop();
            result.code = -2;
        } else {
            result.code = tool.wait();
        }
    }
    std::ifstream file(log, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    result.output = text.str();
    file.close();
    std::error_code ignored;
    fs::remove(log, ignored);
    if (result.code == -2) result.output += "\n(timed out after " + std::to_string(timeout.count()) + " s)";
    return result;
}

fs::path frontend_binary() { return executable_path(); }

fs::path frontend_prefix() {
    const auto exe = executable_path();
    if (exe.empty()) throw RunnerError("cannot locate the installation directory");
    return (exe.parent_path() / MM_INSTALL_PREFIX_RELATIVE_DIR).lexically_normal();
}

static fs::path runners_dir() {
    const auto dev = env_path("MULTIMODAL_RUNNER_DIR");
    return dev.empty() ? frontend_prefix() / MM_INSTALL_LIBEXEC_DIR / "multimodal" : fs::absolute(dev);
}

fs::path runner_binary(const std::string& runner, const std::string& backend) {
    if (runner.empty() || runner == "." || runner == ".." ||
        runner.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") != std::string::npos) {
        throw RunnerError("invalid runner name '" + runner + "'");
    }
    if (!backend.empty() && backend != "cpu" && backend != "cuda" && backend != "rocm" && backend != "metal") {
        throw RunnerError("invalid runner backend '" + backend + "'");
    }
#if defined(_WIN32)
    constexpr auto binary = "multimodal-server.exe";
#else
    constexpr auto binary = "multimodal-server";
#endif
    const auto dir = runners_dir();
    if (backend == "cpu") {
        const auto companion = dir / (runner + "-cpu") / binary;
        if (fs::is_regular_file(companion)) return companion;
    }
    if (!backend.empty()) {
        const auto specific = dir / backend / runner / binary;
        if (fs::is_regular_file(specific)) return specific;
    }
    const auto legacy = dir / runner / binary;
    return env_path("MULTIMODAL_RUNNER_DIR").empty() || fs::is_regular_file(legacy) ? legacy : dir / binary;
}

ToolResult probe_runner(const std::string& runner, const RunOptions& options, std::chrono::seconds timeout) {
    const auto binary = runner_binary(runner, options.backend);
    if (!fs::is_regular_file(binary)) return {};
    const auto launch = runner_launch_options(binary, runner, options);
    return run_tool({path_arg(binary), "--edge-ltx-retake-capability"}, timeout, launch.environment,
                    [&] { return !options.cancelled || !options.cancelled(); });
}

bool cpu_can_run(const std::string& runner, const std::string& backend) {
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    std::error_code error;
    if (!fs::exists(runner_binary(runner, backend).parent_path() / "needs-armv8.2", error)) return true;
    constexpr unsigned long needed = (1UL << 9) | (1UL << 10) | (1UL << 20);  // AT_HWCAP: fphp, asimdhp, asimddp
    return (getauxval(AT_HWCAP) & needed) == needed;
#else
    (void)runner, (void)backend;
    return true;
#endif
}

bool runner_installed(const std::string& runner, const std::string& backend, const std::string& phone) {
    std::error_code error;
    if (!phone.empty()) return true;
    if (!fs::is_regular_file(runner_binary(runner, backend), error)) return !fs::is_directory(runners_dir(), error);
    return cpu_can_run(runner, backend);
}

bool ffmpeg_available(const fs::path& path) {
    std::error_code error;
    if (!fs::is_regular_file(path, error)) return false;
#if defined(_WIN32)
    return true;
#else
    return ::access(path.c_str(), X_OK) == 0;
#endif
}

fs::path runner_ffmpeg_path() {
#if defined(_WIN32)
    constexpr auto binary = "ffmpeg.exe";
    constexpr fs::path::value_type separator = L';';
#else
    constexpr auto binary = "ffmpeg";
    constexpr fs::path::value_type separator = ':';
#endif
    if (const auto path = env_path("MULTIMODAL_FFMPEG"); !path.empty()) return fs::absolute(path);
    const auto bundled = executable_path().parent_path() / binary;
    if (ffmpeg_available(bundled)) return bundled;
    // A build from source has none beside it, so the installed one is used.
    std::basic_istringstream<fs::path::value_type> folders(env_path("PATH").native());
    for (fs::path::string_type folder; std::getline(folders, folder, separator);) {
        const auto installed = fs::path(folder) / binary;
        if (installed.is_absolute() && ffmpeg_available(installed)) return installed;
    }
    return bundled;
}

std::chrono::seconds request_timeout() {
    // main() has refused a value that does not parse.
    static const auto limit = [] {
        const char* text = std::getenv("MULTIMODAL_REQUEST_TIMEOUT");
        return (text ? parse_request_timeout(text) : std::nullopt).value_or(default_request_timeout);
    }();
    return limit;
}

RunnerHandle start_once(const std::string& runner, const fs::path& config, const RunOptions& options) {
    RunnerHandle handle;
    const auto binary = runner_binary(runner, options.backend);
    if (!fs::is_regular_file(binary)) {
        throw RunnerError("runner '" + runner + "' was not found at " + path_arg(binary), {},
                          "install the matching runner or set MULTIMODAL_RUNNER_DIR to its directory");
    }
    if (!cpu_can_run(runner, options.backend)) {
        throw RunnerError("runner '" + runner + "' needs an ARMv8.2 CPU with dot-product and FP16 instructions, which "
                          "this one lacks", {},
                          "use a Raspberry Pi 5 or another ARMv8.2-A computer with dot-product and FP16");
    }
    const auto cancelled = [&] { return options.cancelled && options.cancelled(); };
    if (cancelled()) throw RunnerError("interrupted");
    for (const auto& [key, value] : options.environment) {
        if (key.empty() || key.find('=') != std::string::npos || key.find('\0') != std::string::npos ||
            value.find('\0') != std::string::npos) {
            throw RunnerError("invalid runner environment entry");
        }
    }

    const auto home = options.home.empty() ? cache_home() : options.home;
    const auto logs = fs::absolute(home / "logs");
    std::error_code error;
    fs::create_directories(logs, error);
    if (error) throw RunnerError("cannot create the runner log directory: " + error.message());
    static std::atomic_uint64_t sequence{0};
    const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
    handle.log_path = logs / (runner + "-" + std::to_string(stamp) + "-" + std::to_string(process_id()) + "-" +
                              std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) + ".log");
    handle.port = unused_port();
    const auto config_arg = path_arg(fs::absolute(config));
    std::vector<std::string> args{path_arg(binary), "--config", config_arg, "--host", "127.0.0.1", "--port",
                                  std::to_string(handle.port), "--allow-no-auth", "--exit-on-stdin-eof",
                                  "--drain-timeout-s", "2",
                                  // The runner's own 600 s default cut long CPU jobs.
                                  "--request-timeout-s", std::to_string(request_timeout().count()),
                                  // The router and the CLI have checked the size of a request before it comes here.
                                  "--max-body-mb", std::to_string(max_recording_mb + 1),
                                  "--max-speech-body-mb", "9", "--ffmpeg", path_arg(runner_ffmpeg_path())};
    if (options.threads > 0) {
        args.emplace_back("--threads");
        args.emplace_back(std::to_string(options.threads));
    }
    if (options.verbose) {
        std::ostringstream out;
        out << "runner:";
        for (const auto& arg : args) out << ' ' << std::quoted(arg);
        out << "\nconfig: " << config_arg << "\nrunner log: " << path_arg(handle.log_path) << '\n';
        verbose_line(out.str());
    }
    handle.process_ = std::make_unique<RunnerHandle::Process>();
    auto launch_options = runner_launch_options(binary, runner, options);
    handle.process_->launch(args, binary, handle.log_path, launch_options);
    handle.process_->log_follower = StopThread(follow_log, handle.log_path, options.verbose);

    httplib::Client health("127.0.0.1", handle.port);
    health.set_connection_timeout(100ms);
    health.set_read_timeout(200ms);
    health.set_write_timeout(200ms);
    // An answer on the port does not say who gave it: while the runner loads its model, any program can take the port.
    // So the runner has to say first that it listens there. Runners up to 0.1.7 say it only in their log.
    std::ifstream log(handle.log_path, std::ios::binary);
    std::string line;
    bool listens = false;
    const auto started = Clock::now(), deadline = started + options.load_timeout;
    while (!cancelled() && Clock::now() < deadline) {
        if (!runner_alive(handle)) {
            // A port that could not be opened is why it ended, whatever else the log says.
            auto error = listens ? std::string() : listen_failure(handle.log_path);
            if (error.empty()) error = runner_log_error(handle.log_path);
            throw describe_failure(handle.log_path, options.model.empty() ? runner : options.model, true,
                                   handle.process_->exit_detail, std::move(error), options.local_weights);
        }
        listens = listens || handle.process_->said_ready() || says_ready(log, line);
        if (listens) {
            const auto result = health.Get("/health");
            if (result && result->status == 200 && runner_alive(handle)) return handle;
        }
        // A small model is ready in under 100 ms, where a wait of 5 ms shows.
        std::this_thread::sleep_for(Clock::now() - started < 500ms ? 1ms : 5ms);
    }
    if (cancelled()) throw RunnerError("interrupted", handle.log_path);
    auto message = runner_log_error(handle.log_path);
    if (!runner_alive(handle) || memory_failure(lower(message))) {
        throw describe_failure(handle.log_path, options.model.empty() ? runner : options.model, true,
                               handle.process_->exit_detail, std::move(message), options.local_weights);
    }
    throw RunnerError("runner '" + runner + "' did not become healthy within " +
                          std::to_string(options.load_timeout.count()) + " s", handle.log_path,
                      listens ? "" : "it did not write {\"event\":\"ready\"} to its log, which a runner does once it "
                                     "listens on its port; check that the disk is not full");
}

RunnerHandle start_runner(const std::string& runner, const fs::path& config, const RunOptions& options) {
    if (!options.phone.empty()) return iphone::start_runner(runner, config, options);
    // Another program can take the free port before the runner opens it. The next try has another port.
    for (int tries = 3;; --tries) {
        try {
            return start_once(runner, config, options);
        } catch (const RunnerError& error) {
            if (error.load_failure != RunnerError::LoadFailure::port_taken || tries == 1) throw;
        }
    }
}

bool runner_alive(const RunnerHandle& runner) {
    if (runner.remote_) return runner.remote_->alive();
    if (!runner.process_) return false;
    const std::lock_guard lock(runner.process_->mutex);
    return runner.process_->alive();
}

std::uint64_t runner_ram(const RunnerHandle& runner) {
    if (!runner.process_) return 0;
    const std::lock_guard lock(runner.process_->mutex);
    if (!runner.process_->alive()) return 0;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS memory{};
    return GetProcessMemoryInfo(runner.process_->process.get(), &memory, sizeof(memory)) ? memory.WorkingSetSize : 0;
#elif defined(__APPLE__)
    // What Activity Monitor shows. It includes memory the GPU shares.
    rusage_info_v0 usage{};
    return proc_pid_rusage(runner.process_->pid, RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t*>(&usage)) == 0
               ? usage.ri_phys_footprint : 0;
#else
    std::uint64_t size = 0, resident = 0;
    std::ifstream("/proc/" + std::to_string(runner.process_->pid) + "/statm") >> size >> resident;
    return resident * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
#endif
}

bool runner_stuck(const RunnerHandle& runner) {
    if (!runner.process_) return false;
    // Its sockets close first; giving 20 GB of GPU memory back takes the driver seconds.
    for (int attempt = 0; attempt < 500 && runner_alive(runner); ++attempt) std::this_thread::sleep_for(20ms);
    return !runner_alive(runner) && runner.process_->exit_code == runner_stuck_exit;
}

std::optional<RunnerError> runner_request_failure(const RunnerHandle& runner, std::string_view model,
                                                 bool connection_lost) {
    if (runner.remote_) {
        if (!connection_lost && runner.remote_->alive()) return {};
        const auto detail = runner.remote_->collect_log(runner.log_path);
        auto message = runner_log_error(runner.log_path);
        if (message.empty() && runner.remote_->alive()) return {};
        return describe_failure(runner.log_path, model, false, detail, std::move(message));
    }
    if (!runner.process_) return {};
    bool alive = runner_alive(runner);
    if (connection_lost) {
        // The socket may close before the process exit is observable.
        for (int attempt = 0; alive && attempt < 10; ++attempt) {
            std::this_thread::sleep_for(20ms);
            alive = runner_alive(runner);
        }
    }
    if (alive && !connection_lost) return {};
    auto message = runner_log_error(runner.log_path);
    if (alive && message.empty()) return {};
    return describe_failure(runner.log_path, model, false, runner.process_->exit_detail, std::move(message));
}

namespace {
bool log_mentions(const fs::path& path, std::uintmax_t from, std::initializer_list<std::string_view> signs) {
    std::ifstream log(path, std::ios::binary);
    log.seekg(static_cast<std::streamoff>(from));
    for (std::string line; std::getline(log, line);) {
        const auto text = lower(line);
        for (const auto sign : signs)
            if (mentions(text, sign)) return true;
    }
    return false;
}
}  // namespace

bool runner_out_of_memory(const fs::path& path, std::uintmax_t from) {
    return log_mentions(path, from, {"out of memory", "failed to allocate", "cannot allocate memory", "bad_alloc",
                                     "resource allocation failed", "insufficient memory"});
}

bool runner_metal_failed(const fs::path& path, std::uintmax_t from) {
    return log_mentions(path, from, {"kiogpucommandbuffer", "error state from a previous command buffer"});
}

void stop_runner(RunnerHandle& runner) noexcept {
    if (runner.remote_) {
        runner.remote_->stop();
        runner.remote_.reset();
        return;
    }
    if (!runner.process_) return;
    const std::lock_guard lock(runner.process_->mutex);
    runner.process_->stop();
    if (runner.process_->log_follower.joinable()) {
        runner.process_->log_follower.request_stop();
        runner.process_->log_follower.join();
    }
}

void print_runner_tail(const fs::path& log, std::ostream& out) {
    if (log.empty()) return;
    std::ifstream file(log);
    std::deque<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        // Debug and Metal shader-compile lines crowd out the cause; -v still streams the whole log.
        if (stack_frame(line) || mentions(line, "[debug]") || mentions(line, "compile_pipeline")) continue;
        if (lines.size() == 20) lines.pop_front();
        lines.push_back(std::move(line));
    }
    for (const auto& item : lines) out << "[runner] " << item << '\n';
    out << "runner log: " << path_arg(log) << '\n';
}

}  // namespace mm

namespace mm {

namespace {

// One reader for the whole process takes lines typed on this terminal. Each interactive helper forwards only the lines
// that arrive while it runs, so a line typed after one helper exits waits for the next helper instead of being
// swallowed by a reader still blocked on behalf of the finished one.
struct TerminalLines {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> lines;
    bool eof = false;
};

TerminalLines& terminal_lines() {
    // Never destroyed: the reader thread stays blocked on std::cin until the process exits.
    static TerminalLines* state = [] {
        auto* lines = new TerminalLines;
        std::thread([lines] {
            std::string line;
            while (std::getline(std::cin, line)) {
                std::lock_guard<std::mutex> lock(lines->mutex);
                lines->lines.push_back(line + "\n");
                lines->ready.notify_all();
            }
            std::lock_guard<std::mutex> lock(lines->mutex);
            lines->eof = true;
            lines->ready.notify_all();
        }).detach();
        return lines;
    }();
    return *state;
}

// Forwards terminal lines with `write` until `stop` is set; calls `close` at the end of terminal input.
class LineForwarder {
public:
    LineForwarder(std::function<bool(std::string_view)> write, std::function<void()> close)
        : thread_([this, write = std::move(write), close = std::move(close)] {
              auto& terminal = terminal_lines();
              std::unique_lock<std::mutex> lock(terminal.mutex);
              while (!stop_) {
                  terminal.ready.wait_for(lock, std::chrono::milliseconds(100),
                                          [&] { return stop_.load() || !terminal.lines.empty() || terminal.eof; });
                  if (stop_) break;
                  if (!terminal.lines.empty()) {
                      auto line = std::move(terminal.lines.front());
                      terminal.lines.pop_front();
                      lock.unlock();
                      const bool written = write(line);
                      lock.lock();
                      if (!written) break;
                  } else if (terminal.eof) {
                      close();
                      break;
                  }
              }
          }) {}
    ~LineForwarder() { stop(); }
    void stop() {
        if (!thread_.joinable()) return;
        stop_ = true;
        terminal_lines().ready.notify_all();
        thread_.join();
    }

private:
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace

int run_tool_interactive(const std::vector<std::string>& args, const std::string& input,
                         const std::map<std::string, std::string>& environment) {
    if (args.empty()) throw RunnerError("no helper program to start");
#if defined(_WIN32)
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    HANDLE read_end = nullptr, write_end = nullptr;
    if (!CreatePipe(&read_end, &write_end, &inherit, 0)) throw RunnerError("cannot create a pipe for " + args.front());
    vc::win::Handle child_input(read_end), parent_input(write_end);
    SetHandleInformation(parent_input.get(), HANDLE_FLAG_INHERIT, 0);
    std::wstring command;
    for (const auto& arg : args) {
        if (!command.empty()) command += L" ";
        command += vc::win::quote_argument(arg);
    }
    std::vector<std::string> overrides;
    for (const auto& [key, value] : environment) overrides.push_back(key + "=" + value);
    auto block = vc::win::environment(overrides);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = child_input.get();
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION child{};
    const auto binary = utf8_arg_path(args.front());
    if (!CreateProcessW(binary.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_UNICODE_ENVIRONMENT,
                        block.empty() ? nullptr : block.data(), nullptr, &startup, &child)) {
        throw RunnerError("cannot start " + args.front() + " (Windows error " + std::to_string(GetLastError()) + ")");
    }
    vc::win::Handle process(child.hProcess), thread(child.hThread);
    child_input.reset();
    DWORD written = 0;
    WriteFile(parent_input.get(), input.data(), static_cast<DWORD>(input.size()), &written, nullptr);
    // Later prompts (a two-factor code) are answered on this terminal and forwarded line by line while it runs.
    HANDLE pipe = parent_input.get();
    LineForwarder forward(
        [pipe](std::string_view line) {
            DWORD count = 0;
            return WriteFile(pipe, line.data(), static_cast<DWORD>(line.size()), &count, nullptr) != FALSE;
        },
        [&parent_input] { parent_input.reset(); });
    WaitForSingleObject(process.get(), INFINITE);
    forward.stop();
    DWORD code = 1;
    GetExitCodeProcess(process.get(), &code);
    return static_cast<int>(code);
#else
    int pipe[2];
    if (vc::pipe_cloexec(pipe) != 0) throw RunnerError("cannot create a pipe for " + args.front());
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, pipe[0], STDIN_FILENO);
    std::vector<std::string> storage = args;
    std::vector<char*> argv;
    for (auto& arg : storage) argv.push_back(arg.data());
    argv.push_back(nullptr);
#if defined(__APPLE__)
    char** inherited = *_NSGetEnviron();
#else
    char** inherited = environ;
#endif
    std::vector<std::string> overrides;
    for (const auto& [key, value] : environment) overrides.push_back(key + "=" + value);
    std::vector<char*> env;
    for (auto p = inherited; *p; ++p) {
        const std::string_view entry(*p);
        if (!environment.contains(std::string(entry.substr(0, entry.find('='))))) env.push_back(*p);
    }
    for (auto& item : overrides) env.push_back(item.data());
    env.push_back(nullptr);
    pid_t child = -1;
    const int error = posix_spawn(&child, storage.front().c_str(), &actions, nullptr, argv.data(), env.data());
    posix_spawn_file_actions_destroy(&actions);
    ::close(pipe[0]);
    if (error != 0) {
        ::close(pipe[1]);
        throw RunnerError("cannot start " + args.front() + ": " + std::generic_category().message(error));
    }
    const auto write_all = [fd = pipe[1]](std::string_view text) {
        while (!text.empty()) {
            const auto count = ::write(fd, text.data(), text.size());
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) return false;
            text.remove_prefix(static_cast<std::size_t>(count));
        }
        return true;
    };
    write_all(input);
    // Later prompts (a two-factor code) are answered on this terminal and forwarded line by line while it runs.
    int input_fd = pipe[1];
    {
        LineForwarder forward(write_all, [&input_fd] {
            ::close(input_fd);
            input_fd = -1;
        });
        int status = 0;
        while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
        forward.stop();
        if (input_fd >= 0) ::close(input_fd);
        return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    }
#endif
}

}  // namespace mm

namespace mm {

std::vector<std::string> pcm_encoder_args(const std::string& format, int rate, const std::string& output) {
    std::vector<std::string> args{runner_ffmpeg_path().string(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                                  "-f", "s16le", "-ar", std::to_string(rate > 0 ? rate : 24000), "-ac", "1", "-i", "pipe:0"};
    if (format == "mp3") {
        args.insert(args.end(), {"-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0", "-f", "mp3"});
    } else if (format == "opus") {
        args.insert(args.end(), {"-c:a", "libopus", "-b:a", "64k"});
        if (rate != 8000 && rate != 12000 && rate != 16000 && rate != 24000 && rate != 48000)
            args.insert(args.end(), {"-ar", "48000"});
        args.insert(args.end(), {"-f", "ogg"});
    } else if (format == "aac") {
        args.insert(args.end(), {"-c:a", "aac", "-b:a", "96k", "-f", "adts"});
    } else if (format == "flac") {
        args.insert(args.end(), {"-c:a", "flac", "-f", "flac"});
    } else {
        throw RunnerError("no audio encoder for " + format);
    }
    if (output == "pipe:1") args.insert(args.end(), {"-flush_packets", "1"});
    args.push_back(output);
    return args;
}

const char* audio_content_type(const std::string& format) {
    if (format == "mp3") return "audio/mpeg";
    if (format == "opus") return "audio/ogg";
    if (format == "aac") return "audio/aac";
    if (format == "flac") return "audio/flac";
    if (format == "wav") return "audio/wav";
    if (format == "pcm") return "audio/pcm";
    return "application/octet-stream";
}

#if defined(_WIN32)
struct ToolInput::State {
    vc::win::Handle process, input, output;
    int code = -1;
};

ToolInput::ToolInput(const std::vector<std::string>& args, const std::filesystem::path& log, bool capture_output)
    : state_(std::make_unique<State>()) {
    if (args.empty()) throw RunnerError("no helper program to start");
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    HANDLE read_end = nullptr, write_end = nullptr;
    if (!CreatePipe(&read_end, &write_end, &inherit, 1 << 16)) throw RunnerError("cannot create a pipe for " + args.front());
    vc::win::Handle child_input(read_end);
    state_->input = vc::win::Handle(write_end);
    SetHandleInformation(state_->input.get(), HANDLE_FLAG_INHERIT, 0);
    vc::win::Handle child_output;
    if (capture_output) {
        if (!CreatePipe(&read_end, &write_end, &inherit, 1 << 16)) throw RunnerError("cannot create a pipe for " + args.front());
        state_->output = vc::win::Handle(read_end);
        child_output = vc::win::Handle(write_end);
        SetHandleInformation(state_->output.get(), HANDLE_FLAG_INHERIT, 0);
    }
    vc::win::Handle log_file(CreateFileW(log.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                         CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!log_file) throw RunnerError("cannot open " + log.string());
    std::wstring command;
    for (const auto& arg : args) {
        if (!command.empty()) command += L" ";
        command += vc::win::quote_argument(arg);
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = child_input.get();
    startup.hStdOutput = capture_output ? child_output.get() : log_file.get();
    startup.hStdError = log_file.get();
    PROCESS_INFORMATION child{};
    const auto binary = utf8_arg_path(args.front());
    if (!CreateProcessW(binary.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr,
                        &startup, &child)) {
        throw RunnerError("cannot start " + args.front() + " (Windows error " + std::to_string(GetLastError()) + ")");
    }
    state_->process = vc::win::Handle(child.hProcess);
    CloseHandle(child.hThread);
}

bool ToolInput::write(std::string_view data) {
    while (!data.empty() && state_->input.get()) {
        DWORD count = 0;
        if (!WriteFile(state_->input.get(), data.data(), static_cast<DWORD>(std::min<std::size_t>(data.size(), 1 << 20)),
                       &count, nullptr) || count == 0)
            return false;
        data.remove_prefix(count);
    }
    return data.empty();
}

void ToolInput::close_input() { state_->input.reset(); }

std::size_t ToolInput::read(char* data, std::size_t size) {
    if (!state_->output.get()) return 0;
    DWORD count = 0;
    if (!ReadFile(state_->output.get(), data, static_cast<DWORD>(std::min<std::size_t>(size, 1 << 20)), &count, nullptr))
        return 0;
    return count;
}

int ToolInput::finish() {
    if (!state_->process.get()) return state_->code;
    state_->input.reset();
    WaitForSingleObject(state_->process.get(), INFINITE);
    DWORD code = 1;
    if (GetExitCodeProcess(state_->process.get(), &code)) state_->code = static_cast<int>(code);
    state_->process.reset();
    return state_->code;
}

ToolInput::~ToolInput() {
    if (!state_ || !state_->process.get()) return;
    state_->input.reset();
    state_->output.reset();
    if (WaitForSingleObject(state_->process.get(), 5000) != WAIT_OBJECT_0) TerminateProcess(state_->process.get(), 1);
}
#else
struct ToolInput::State {
    pid_t child = -1;
    int input = -1, output = -1;
    int code = -1;
};

ToolInput::ToolInput(const std::vector<std::string>& args, const std::filesystem::path& log, bool capture_output)
    : state_(std::make_unique<State>()) {
    if (args.empty()) throw RunnerError("no helper program to start");
    int in_pipe[2], out_pipe[2] = {-1, -1};
    if (vc::pipe_cloexec(in_pipe) != 0) throw RunnerError("cannot create a pipe for " + args.front());
    if (capture_output && vc::pipe_cloexec(out_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        throw RunnerError("cannot create a pipe for " + args.front());
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);
    const auto log_text = log.string();
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, log_text.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (capture_output) posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
    else posix_spawn_file_actions_adddup2(&actions, STDERR_FILENO, STDOUT_FILENO);
    std::vector<std::string> storage = args;
    std::vector<char*> argv;
    for (auto& arg : storage) argv.push_back(arg.data());
    argv.push_back(nullptr);
#if defined(__APPLE__)
    char** env = *_NSGetEnviron();
#else
    char** env = environ;
#endif
    const int error = posix_spawn(&state_->child, storage.front().c_str(), &actions, nullptr, argv.data(), env);
    posix_spawn_file_actions_destroy(&actions);
    ::close(in_pipe[0]);
    if (capture_output) ::close(out_pipe[1]);
    if (error != 0) {
        ::close(in_pipe[1]);
        if (capture_output) ::close(out_pipe[0]);
        state_->child = -1;
        throw RunnerError("cannot start " + args.front() + ": " + std::generic_category().message(error));
    }
    state_->input = in_pipe[1];
    state_->output = out_pipe[0];
}

bool ToolInput::write(std::string_view data) {
    if (state_->input < 0) return false;
    // A helper that exits early must not raise SIGPIPE in this process: block it on this thread for the write and
    // discard one that became pending.
    sigset_t pipe_signal, previous;
    sigemptyset(&pipe_signal);
    sigaddset(&pipe_signal, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &pipe_signal, &previous);
    bool ok = true;
    while (!data.empty()) {
        const auto count = ::write(state_->input, data.data(), data.size());
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            ok = false;
            break;
        }
        data.remove_prefix(static_cast<std::size_t>(count));
    }
    if (!ok && errno == EPIPE) {
        sigset_t pending;
        sigpending(&pending);
        if (sigismember(&pending, SIGPIPE)) {
            int signal = 0;
            sigwait(&pipe_signal, &signal);
        }
    }
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    return ok;
}

void ToolInput::close_input() {
    if (state_->input >= 0) ::close(state_->input);
    state_->input = -1;
}

std::size_t ToolInput::read(char* data, std::size_t size) {
    if (state_->output < 0) return 0;
    for (;;) {
        const auto count = ::read(state_->output, data, size);
        if (count < 0 && errno == EINTR) continue;
        return count > 0 ? static_cast<std::size_t>(count) : 0;
    }
}

int ToolInput::finish() {
    if (state_->child < 0) return state_->code;
    close_input();
    if (state_->output >= 0) ::close(state_->output);
    state_->output = -1;
    int status = 0;
    while (waitpid(state_->child, &status, 0) < 0 && errno == EINTR) {}
    state_->child = -1;
    state_->code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return state_->code;
}

ToolInput::~ToolInput() {
    if (!state_ || state_->child < 0) return;
    close_input();
    if (state_->output >= 0) ::close(state_->output);
    ::kill(state_->child, SIGTERM);
    int status = 0;
    while (waitpid(state_->child, &status, 0) < 0 && errno == EINTR) {}
}
#endif

}  // namespace mm
