#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mm {

struct RunOptions {
    std::filesystem::path home;
    int threads = 0;
    bool verbose = false;
    std::function<bool()> cancelled;
    std::chrono::seconds load_timeout{600};
    std::map<std::string, std::string> environment;
    std::string backend;
    std::string model;
    // Phone runs (--device iphone[:UDID]): the runner starts inside the runner app on that phone. files_dir and files
    // name the weights the config uses; they are copied to the phone once and reused.
    std::string phone;
    std::filesystem::path files_dir;
    std::vector<std::string> files;
    bool local_weights = false;  // pulling a catalog file cannot repair a file given by path
};

struct RunnerError : std::runtime_error {
    enum class LoadFailure { none, exited, out_of_memory, port_taken };

    explicit RunnerError(const std::string& message, std::filesystem::path log = {}, std::string hint = {},
                         LoadFailure load_failure = LoadFailure::none);
    std::filesystem::path log_path;
    std::string hint;
    LoadFailure load_failure;
};

// The hint for a runner that ran out of device memory. The CLI adds "--offload auto" when the model takes that option.
inline constexpr const char* device_memory_hint =
    "free device memory, for example by unloading idle models, or choose a smaller precision";
inline constexpr const char* device_memory_offload_hint =
    "free device memory, for example by unloading idle models, choose a smaller precision, or add --offload auto";

// A runner in another process space (the iPhone runner app), reached through a local port.
struct RemoteRunner {
    virtual ~RemoteRunner() = default;
    virtual bool alive() = 0;
    virtual void stop() noexcept = 0;
    // Copies the runner's log next to the local log path and returns the exit detail, e.g. " (exit 1)".
    virtual std::string collect_log(const std::filesystem::path& log) noexcept = 0;
};

struct RunnerHandle {
    RunnerHandle();
    ~RunnerHandle();
    RunnerHandle(RunnerHandle&& other) noexcept;
    RunnerHandle& operator=(RunnerHandle&& other) noexcept;

    int port = 0;
    std::filesystem::path log_path;
    std::shared_ptr<void> config_lifetime;  // released after the runner has stopped

private:
    struct Process;
    std::unique_ptr<Process> process_;
    std::unique_ptr<RemoteRunner> remote_;

    friend RunnerHandle start_once(const std::string&, const std::filesystem::path&, const RunOptions&);
    friend bool runner_alive(const RunnerHandle&);
    friend std::uint64_t runner_ram(const RunnerHandle&);
    friend bool runner_stuck(const RunnerHandle&);
    friend std::optional<RunnerError> runner_request_failure(const RunnerHandle&, std::string_view, bool);
    friend void stop_runner(RunnerHandle&) noexcept;
    friend RunnerHandle remote_runner(int, std::filesystem::path, std::unique_ptr<RemoteRunner>);
    friend class ToolProcess;
};

RunnerHandle remote_runner(int port, std::filesystem::path log, std::unique_ptr<RemoteRunner> remote);
// The desktop diagnosis of a failed runner log (out of memory, missing library, ...), for remote runners.
RunnerError runner_failure(const std::filesystem::path& log, std::string_view model, bool loading,
                           const std::string& exit_detail);

// A helper program (go-ios, plumesign) with stdout and stderr in a log file.
class ToolProcess {
public:
    ToolProcess();
    ~ToolProcess();
    ToolProcess(ToolProcess&&) noexcept;
    ToolProcess& operator=(ToolProcess&&) noexcept;
    void start(std::vector<std::string> args, const std::filesystem::path& log,
               const std::map<std::string, std::string>& environment = {});
    bool alive();
    int wait();  // exit code, or -1 when it did not exit normally
    void stop() noexcept;

private:
    std::unique_ptr<RunnerHandle::Process> process_;
    int exit_code_ = -1;
};

// A helper fed through its stdin while it runs (ffmpeg encoding speech as it streams). Its stderr goes to `log`; its
// stdout goes to `log` too, or to a pipe read with read() when `capture_output` is set.
class ToolInput {
public:
    ToolInput(const std::vector<std::string>& args, const std::filesystem::path& log, bool capture_output = false);
    ~ToolInput();
    ToolInput(const ToolInput&) = delete;
    ToolInput& operator=(const ToolInput&) = delete;
    bool write(std::string_view data);  // false once the helper stopped reading
    void close_input();                  // end of input: the helper flushes and exits
    std::size_t read(char* data, std::size_t size);  // captured stdout; blocks, 0 at end
    int finish();                        // closes stdin and waits: exit code, or -1 when it did not exit normally

private:
    struct State;
    std::unique_ptr<State> state_;
};

struct ToolResult {
    int code = -1;
    std::string output;  // stdout and stderr
};
// Runs a helper to completion (or kills it after `timeout`) and returns its exit code and output.
// `wanted` is asked meanwhile: once it says no, the helper is stopped.
ToolResult run_tool(const std::vector<std::string>& args, std::chrono::seconds timeout,
                    const std::map<std::string, std::string>& environment = {}, const std::function<bool()>& wanted = {});
// Uses the selected runner's normal bundled-runtime environment. A timeout can add up to the process stop grace
// (currently 3 seconds on Windows and POSIX). Forced process cleanup can wait indefinitely, so this is not a hard bound.
ToolResult probe_runner(const std::string& runner, const RunOptions& options, std::chrono::seconds timeout);
// Runs a helper on the user's terminal. `input` goes to its stdin first; later lines typed by the user follow.
int run_tool_interactive(const std::vector<std::string>& args, const std::string& input,
                         const std::map<std::string, std::string>& environment = {});

// How long a runner works on one request before it gives up (each image of several has its own), and so how long the
// commands wait for it. Four hours: one video on a CPU takes more than one. MULTIMODAL_REQUEST_TIMEOUT, in seconds,
// sets another limit.
std::chrono::seconds request_timeout();
RunnerHandle start_runner(const std::string& runner, const std::filesystem::path& config,
                          const RunOptions& options);
bool runner_alive(const RunnerHandle& runner);
// Bytes of main memory the runner's process holds now; 0 when unknown (it exited, or runs on a phone).
std::uint64_t runner_ram(const RunnerHandle& runner);

// Under WSL2 another program can keep the GPU so busy that a video step never finishes, and only the end of the runner's
// process ends it. start_runner asks for this exit code in that case (ED_LTX_STUCK_EXIT). The request can then be sent
// once more, to a runner that starts with ED_LTX_FUSED_DIT=next: it makes its first clip on the slower denoiser.
constexpr int runner_stuck_exit = 75;
constexpr const char* runner_stuck_warning =
    "warning: another program keeps the GPU busy, so the fast video denoiser got stuck; making the clip again on the slower "
    "one. For full speed close the other program. ED_LTX_FUSED_DIT=0 always uses the slower one.\n";
bool runner_stuck(const RunnerHandle& runner);  // after a lost connection
std::optional<RunnerError> runner_request_failure(const RunnerHandle& runner, std::string_view model,
                                                 bool connection_lost);
// Whether a runner that still runs wrote to its log, from byte `from` on, that it got no more memory.
bool runner_out_of_memory(const std::filesystem::path& log, std::uintmax_t from = 0);
// Whether a command failed on a Mac's GPU since then. The runner still answers, but ggml runs nothing more there.
bool runner_metal_failed(const std::filesystem::path& log, std::uintmax_t from);
// OmniVoice takes only set attributes as instructions, and its refusal does not say which. "" for other errors.
inline std::string instructions_hint(std::string_view message) {
    if (message.find("nsupported OmniVoice instruct items") == std::string_view::npos) return {};
    return "use comma-separated voice attributes such as female, young adult, moderate pitch, british accent";
}
void stop_runner(RunnerHandle& runner) noexcept;
std::filesystem::path frontend_binary();  // this program
std::filesystem::path frontend_prefix();
std::filesystem::path runner_binary(const std::string& runner, const std::string& backend = {});
// Whether that runner is here: some packages lack some (packaging/runners.json). True for a phone (the app on it has its
// own) and with no runners folder at all (a build of the CLI alone), where nothing is known.
bool runner_installed(const std::string& runner, const std::string& backend, const std::string& phone = {});
// Whether this CPU has the instructions that runner was built for. Packaging marks the Arm64 Linux runners built for
// Armv8.2; on a CPU without its dot-product and FP16 instructions, such as a Raspberry Pi 4, they stop with an illegal
// instruction. Always true for every other runner.
bool cpu_can_run(const std::string& runner, const std::string& backend);
std::filesystem::path runner_ffmpeg_path();
// ffmpeg arguments that encode s16le mono PCM at `rate` from stdin as `format` (mp3, opus, aac, flac) to `output`
// ("pipe:1" for stdout); the same codec settings as the runner's own encoder.
std::vector<std::string> pcm_encoder_args(const std::string& format, int rate, const std::string& output);
const char* audio_content_type(const std::string& format);
bool ffmpeg_available(const std::filesystem::path& path);
void print_runner_tail(const std::filesystem::path& log, std::ostream& out);

}  // namespace mm
