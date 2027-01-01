#pragma once

#include "catalog.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string_view>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
// model:precision, the device to run it on, the text encoder and the --offload; "" leaves these three to the server.
struct ServeTarget {
    std::string model, device, text_encoder, offload;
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
    std::vector<std::pair<std::string, int64_t>> images;  // of several images: each file and its seed
};

// The session.config of live transcription: a recording's parameters, under the names that the WebSocket takes.
json live_session(const Model& model, const json& params);
// Why a live transcription with `model` on this kind of device has no speaker labels until its end, or "".
std::string no_live_speakers(const Model& model, const std::string& backend);
// Why this diarization model cannot name speakers while they talk, or "".
std::string no_live_turns(const Model& diarizer);
// The session.config of the diarization model that hears a live transcription beside the speech model.
json speakers_session(const std::string& server_model);
// Speaker turns, which `params` can ask for, are written as subtitles unless the output says otherwise.
std::string output_format(const Model& model, const Precision& precision, const std::string& output, bool stream,
                          const json& params = json::object());
void probe_output(const std::string& output);
// The file of image number `index`, from 0, of several: kite.png, then kite-2.png, kite-3.png.
std::string numbered_output(const std::string& output, int index);

// The most that one request may hold, and one with recordings to transcribe: an hour of 16 kHz WAV is 115 MB.
constexpr std::size_t max_request_mb = 25, max_recording_mb = 256;
// Whether the upscalers take this file as a video, by its name, and as a picture or video at all.
bool video_input(const std::string& path);
bool upscaler_input(const std::string& path);
// An upscaler's default output, in the current folder: <name>_out.<ending>, as the publisher's script writes it.
std::string upscaled_name(const std::string& input);
std::string read_input_file(const std::string& path, std::size_t limit_mb = max_request_mb);

GenerationResult generate(const Model& model, const Precision& precision, int port, const json& params, const json& inputs,
                          const std::string& prompt, const std::string& task, std::string output,
                          bool stream, bool json_output, bool verbose, bool progress,
                          const std::function<bool()>& interrupted,
                          // Speech only: each audio chunk as it arrives, with the sample rate (for raw PCM output).
                          const std::function<bool(std::string_view, int)>& audio_tap = {},
                          // Images only: how many to make. Each goes to its numbered_output().
                          int count = 1,
                          // Set when `port` is a `multimodal serve` and not a runner.
                          const ServeTarget* server = nullptr,
                          // Keep one truncation notice per input when the command retries.
                          std::set<std::string>* warned_wavs = nullptr);

}  // namespace mm
