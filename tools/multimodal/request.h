#pragma once

#include "catalog.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <string>
#include <utility>

namespace mm {

struct RunnerConnectionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RunnerResponseError : std::runtime_error {
    RunnerResponseError(int status, const std::string& message, std::string hint)
        : std::runtime_error(message), status(status), hint(std::move(hint)) {}

    int status;
    std::string hint;
};

// A `multimodal serve` that takes a request in place of this command's own runner. It names the model as
// model:precision, and is told which device to run it on.
struct ServeTarget {
    std::string model, device;
};

// The server did not take the request: it is gone, or cannot run it. Nothing was written.
struct ServerRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GenerationResult {
    double first_output_s = 0;
    double load_s = 0;  // what a server took to load the model for this request; 0 when it held it
    double audio_s = 0;
    int sample_rate = 0;
    std::size_t input_chars = 0;
    std::string output_path, text, summary;
    std::optional<int64_t> random_seed;  // the seed drawn for --seed -1
};

std::string output_format(const Model& model, const Precision& precision, const std::string& output, bool stream);
void probe_output(const std::string& output);

// The most that one request may hold, and one with recordings to transcribe: an hour of 16 kHz WAV is 115 MB.
constexpr std::size_t max_request_mb = 25, max_recording_mb = 256;
std::string read_input_file(const std::string& path, std::size_t limit_mb = max_request_mb);

GenerationResult generate(const Model& model, const Precision& precision, int port, const json& params, const json& inputs,
                          const std::string& prompt, const std::string& task, std::string output,
                          bool stream, bool json_output, bool verbose, bool progress,
                          const std::function<bool()>& interrupted,
                          // Speech only: each audio chunk as it arrives, with the sample rate (for raw PCM output).
                          const std::function<bool(std::string_view, int)>& audio_tap = {},
                          // Set when `port` is a `multimodal serve` and not a runner.
                          const ServeTarget* server = nullptr);

}  // namespace mm
