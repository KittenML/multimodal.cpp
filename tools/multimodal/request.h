#pragma once

#include "catalog.h"

#include <cstdint>
#include <filesystem>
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

struct GenerationResult {
    double first_output_s = 0;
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
                          const std::function<bool(std::string_view, int)>& audio_tap = {});


// Speech for text that arrives in pieces: `first`, then what `next` returns until it is empty. `speak` writes one
// piece as raw PCM to the file it is given, `play` plays each piece while the next is made, and `output` becomes one
// WAV file of all of it. `scratch` holds the pieces for the time of the run.
GenerationResult speak_pieces(std::string first, const std::function<std::string()>& next,
                              const std::function<GenerationResult(const std::string& text, const std::string& pcm)>& speak,
                              const std::function<void(const std::filesystem::path&)>& play, const std::string& output,
                              const std::filesystem::path& scratch, const std::function<bool()>& interrupted);

}  // namespace mm
