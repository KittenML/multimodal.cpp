#include "request.h"

#include <httplib.h>

#include "../../server/src/util.h"
#include "vc/wav_scan.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "download.h"
#include "end_wait.h"
#include "request_timeout.h"
#include "runner.h"
#include "stop_thread.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace mm {
namespace {

// One write per progress line, so lines from the progress thread are never interleaved (std::osyncstream is
// unavailable in Apple libc++ without -fexperimental-library).
void write_stderr(const std::string& text) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  std::cerr.write(text.data(), static_cast<std::streamsize>(text.size()));
  std::cerr.flush();
}


namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

fs::path file_path(const std::string& path) {
    return fs::path(std::u8string(path.begin(), path.end()));
}

}  // namespace

std::string read_input_file(const std::string& path, std::size_t limit_mb) {
    std::ifstream file(file_path(path), std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 0) throw std::runtime_error("could not read input file '" + path + "'");
    if (static_cast<std::uintmax_t>(size) > limit_mb << 20)
        throw std::runtime_error("input file exceeds " + std::to_string(limit_mb) + " MiB: '" + path + "'");
    std::string data(static_cast<size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(data.data(), size)) throw std::runtime_error("could not read input file '" + path + "'");
    return data;
}

namespace {

// Publish only after the whole response succeeds, so a failed run preserves an existing output.
class Output {
public:
    explicit Output(const std::string& path) : path_(file_path(path)) {
        if (path.empty()) return;
        if (path == "-") {
#ifdef _WIN32
            if (_setmode(_fileno(stdout), _O_BINARY) == -1)
                throw std::runtime_error("could not set stdout to binary mode");
#endif
            sink_ = &std::cout;
            return;
        }
        temp_ = path_;
        temp_ += ".part-" + vc::new_request_id();
        file_.open(temp_, std::ios::binary | std::ios::trunc);
        if (!file_) throw std::runtime_error("could not open output '" + path + "'");
        sink_ = &file_;
    }

    ~Output() {
        if (temp_.empty()) return;
        file_.close();
        std::error_code error;
        fs::remove(temp_, error);
    }

    void write(std::string_view data, bool flush = false) {
        if (!sink_) return;
        sink_->write(data.data(), static_cast<std::streamsize>(data.size()));
        if (flush) sink_->flush();
        if (!*sink_) throw std::runtime_error("could not write output '" + path_.string() + "'");
    }

    void wav_header(int rate, uint32_t bytes) {
        file_.seekp(0);
        write(vc::wav_header(rate, bytes));
    }

    void replace_text(std::string_view text) {
        file_.close();
        file_.open(temp_, std::ios::binary | std::ios::trunc);
        write(text);
    }

    void finish() {
        if (!sink_) return;
        sink_->flush();
        if (!*sink_) throw std::runtime_error("could not flush output '" + path_.string() + "'");
        if (temp_.empty()) return;
        file_.close();
        if (!file_) throw std::runtime_error("could not close output '" + path_.string() + "'");
        std::error_code error;
        // A run for an assistant never replaces a file, also not one that appeared meanwhile: then this copy fails.
        const bool keep = std::getenv("MULTIMODAL_MCP_CALL");
        if (keep) fs::copy_file(temp_, path_, error);
        else fs::rename(temp_, path_, error);
        if (error) throw std::runtime_error("could not save output '" + path_.string() + "' (" + error.message() + ")");
        if (!keep) temp_.clear();
    }

private:
    fs::path path_, temp_;
    std::ofstream file_;
    std::ostream* sink_ = nullptr;
};

std::string lower_ending(const std::string& path) {
    auto ending = file_path(path).extension().string();
    if (!ending.empty()) ending.erase(0, 1);
    std::transform(ending.begin(), ending.end(), ending.begin(),
                   [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    return ending;
}

std::string media_bytes(const json& body, const char* key) {
    const auto it = body.find(key);
    if (it == body.end() || !it->is_string())
        throw std::runtime_error("runner response omitted " + std::string(key));
    const auto& encoded = it->get_ref<const std::string&>();
    if (encoded.empty() || encoded.size() % 4 != 0)
        throw std::runtime_error("runner returned invalid base64 media");

    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string bytes;
    bytes.reserve(encoded.size() / 4 * 3);
    for (size_t offset = 0; offset < encoded.size(); offset += 4) {
        const auto a = alphabet.find(encoded[offset]), b = alphabet.find(encoded[offset + 1]);
        const auto c = alphabet.find(encoded[offset + 2]), d = alphabet.find(encoded[offset + 3]);
        const bool last = offset + 4 == encoded.size();
        if (a == alphabet.npos || b == alphabet.npos) break;
        bytes.push_back(static_cast<char>((a << 2) | (b >> 4)));
        if (c == alphabet.npos) {
            if (last && encoded[offset + 2] == '=' && encoded[offset + 3] == '=' && !(b & 15)) return bytes;
            break;
        }
        bytes.push_back(static_cast<char>((b << 4) | (c >> 2)));
        if (d == alphabet.npos) {
            if (last && encoded[offset + 3] == '=' && !(c & 3)) return bytes;
            break;
        }
        bytes.push_back(static_cast<char>((c << 6) | d));
        if (last) return bytes;
    }
    throw std::runtime_error("runner returned invalid base64 media");
}

std::string main_input(const Model& model, const json& inputs) {
    for (const auto& [role, path] : inputs.items()) {
        const auto entry = model.inputs.find(role);
        if (entry != model.inputs.end() && entry->is_object() && entry->value("main", false)) return role;
    }
    return {};
}

std::string error_field(const json& body, const char* field, std::string fallback = {}) {
    const auto error = body.find("error");
    if (error != body.end() && error->is_object()) {
        const auto value = error->find(field);
        if (value != error->end() && value->is_string()) return value->get<std::string>();
    }
    return fallback;
}

json server_params(const Model& model, const json& params) {
    json result = json::object();
    for (const auto& [key, value] : params.items()) {
        const auto& param = model.params.at(key);
        const auto field = param.server.empty() ? key : param.server;
        if (field.starts_with("control.")) {
            result["control"][field.substr(8)] = value;
        } else {
            result[field] = value;
        }
    }
    return result;
}

std::string input_field(const Model& model, const std::string& role) {
    const auto& descriptor = model.inputs.at(role);
    if (descriptor.is_object() && descriptor.contains("server")) return descriptor.at("server").get<std::string>();
    if (role == "ref_audio" || role == "reference_audio" || role == "reference_audio_b64")
        return model.kind == "speech" ? "reference_audio_b64" : "audio_reference";
    if (role == "ref_text") return "reference_text";
    if (role == "first_frame" || role == "ref_image" || role == "reference_image") return "image";
    if (role == "last_frame") return "end_image";
    return role;
}

std::string transcript_field(const json& value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

// audio is one path, or an array of paths for a model that transcribes several files in one request.
void set_multipart(httplib::Request& request, const Model& model, const json& fields, const json& audio,
                   std::set<std::string>* warned_wavs) {
    httplib::MultipartFormDataItems form;
    for (const auto& path : audio.is_array() ? audio : json::array({audio})) {
        // The upload name labels each transcript of a several-file request; multipart headers cannot carry quotes,
        // backslashes or line breaks.
        const auto& full_path = path.get_ref<const std::string&>();
        auto name = full_path;
        name.erase(0, name.find_last_of("/\\") + 1);
        std::replace_if(name.begin(), name.end(), [](char c) { return c == '"' || c == '\r' || c == '\n'; }, '_');
        auto bytes = read_input_file(full_path, max_recording_mb);
        vc_wav wav;
        if (vc_wav_scan(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), &wav) == VC_WAV_OK &&
            wav.data_truncated && (!warned_wavs || warned_wavs->insert(full_path).second))
            write_stderr("warning: WAV file '" + name + "' is truncated. The transcript may be incomplete.\n");
        form.push_back({"file", std::move(bytes), name, "application/octet-stream"});
    }
    json control = fields.value("control", json::object());
    for (const auto& [key, value] : fields.items()) {
        if (key == "control") continue;
        if (key == "timestamp_granularities" || key == "timestamp_granularities[]") {
            if (value.is_array()) {
                for (const auto& item : value) form.push_back({"timestamp_granularities[]", transcript_field(item), {}, {}});
            } else {
                form.push_back({"timestamp_granularities[]", transcript_field(value), {}, {}});
            }
        } else if (key == "diarizer" && value.is_object()) {  // the turns that `run` already asked for
            form.push_back({"speaker_turns", value.dump(), {}, {}});
        } else if (key == "model" || key == "language" || key == "prompt" || key == "temperature" || key == "diarizer" ||
                   key == "response_format" || key == "stream" || key == "beam_size" || key == "vad" || key == "vad_threshold" || key == "device" ||
                   !load_options(model, {{key, value}}).empty()) {  // for the router, which loads the model
            form.push_back({key, transcript_field(value), {}, {}});
        } else {
            control[key] = value;
        }
    }
    if (!control.empty()) form.push_back({"control", control.dump(), {}, {}});
    const auto boundary = httplib::detail::make_multipart_data_boundary();
    request.set_header("Content-Type", httplib::detail::serialize_multipart_formdata_get_content_type(boundary));
    request.body = httplib::detail::serialize_multipart_formdata(form, boundary);
}

httplib::Request build_request(const Model& model, const json& params, const json& inputs,
                               const std::string& prompt, const std::string& task,
                               const std::string& format, bool stream, std::size_t& input_chars, int count,
                               const ServeTarget* server, std::set<std::string>* warned_wavs) {
    httplib::Request request;
    request.method = "POST";
    request.path = model.route;
    auto fields = server_params(model, params);
    fields["model"] = server ? server->model : model.server_model;
    if (server && !server->device.empty()) fields["device"] = server->device;
    if (server && !server->text_encoder.empty()) fields["text_encoder"] = server->text_encoder;
    if (server && !server->offload.empty()) fields["offload"] = server->offload;
    const auto main = main_input(model, inputs);
    if (model.kind == "transcription") {
        if (task == "translate" || task == "translation") request.path = "/v1/audio/translations";
        if (main.empty()) throw std::runtime_error("an audio input file is required");
        if (stream && inputs.at(main).is_array() && inputs.at(main).size() > 1)
            throw std::runtime_error("--stream takes one recording; drop --stream to transcribe several");
        fields["response_format"] = format;
        fields["stream"] = stream;
        if (!prompt.empty()) fields["prompt"] = prompt;
        set_multipart(request, model, fields, inputs.at(main), warned_wavs);
        return request;
    }

    const bool speech = model.kind == "speech";
    // An image model without a prompt input (background removal) has its picture as the main input, sent as a file.
    const bool wordless = model.kind == "image" && !model.inputs.contains("prompt");
    const bool upscale = model.route == "/v1/images/upscale";  // its main input is a picture or a video; no prompt
    if (upscale) {
        const auto path = inputs.at(main).get<std::string>();
        const bool video = video_input(path);
        if (video) request.path = "/v1/videos/upscale";
        fields[video ? "video" : "image"] = vc::base64(read_input_file(path, video ? max_recording_mb : max_request_mb));
        fields["output_format"] = format;
    }
    else if (!wordless)
        fields[speech ? "input" : "prompt"] = main.empty() ? prompt : read_input_file(inputs.at(main).get<std::string>());
    else if (!prompt.empty())
        fields["prompt"] = prompt;  // refused by the server, not dropped
    fields["response_format"] = speech ? format : "b64_json";
    if (speech) {
        const auto& input = fields["input"].get_ref<const std::string&>();
        input_chars = std::count_if(input.begin(), input.end(), [](unsigned char byte) {
            return (byte & 0xc0) != 0x80;
        });
        fields["stream"] = stream;
        fields["stream_format"] = "audio";
    } else {
        if (model.kind == "video" && !task.empty()) fields["task"] = task == "text-to-video" ? "t2v" : task;
        if (stream) fields["stream"] = true;
        if (count > 1) fields["n"] = count;
    }
    for (const auto& [role, path] : inputs.items()) {
        if (role == main && !wordless) continue;
        const auto field = input_field(model, role);
        if (path.is_array() && field == "image" && model.kind == "image") {
            fields[field] = json::array();
            for (const auto& item : path) fields[field].push_back(vc::base64(read_input_file(item.get<std::string>())));
            continue;
        }
        auto data = read_input_file(path.get<std::string>());
        fields[field] = field == "reference_text" ? std::move(data) : vc::base64(data);
    }
    if (model.kind == "image" && request.path == "/v1/images/generations" &&
        (fields.contains("image") || task == "i2i")) {
        request.path = "/v1/images/edits";
    }
    request.set_header("Content-Type", "application/json");
    request.body = fields.dump();
    return request;
}

int speech_rate(httplib::Client& client, const std::string& model, bool verbose) {
    const auto route = "/v1/models/" + model;
    if (verbose) std::cerr << "http     GET " << route << '\n';
    const auto response = client.Get(route);
    if (verbose && response) std::cerr << "http     " << response->status << ' ' << response->reason << '\n';
    if (!response) throw RunnerConnectionError("could not query the runner's speech sample rate");
    if (response->status != 200) throw std::runtime_error("runner rejected the speech sample rate query");
    const auto caps = json::parse(response->body, nullptr, false);
    const int rate = caps.is_object() ? caps.value("sample_rate", 0) : 0;
    if (rate < 8000 || rate > 192000) throw std::runtime_error("runner did not report a valid speech sample rate");
    return rate;
}

std::string audio_summary(double duration, int rate, int channels) {
    std::ostringstream summary;
    summary << std::fixed << std::setprecision(1) << duration << " s, "
            << std::defaultfloat << std::setprecision(5) << rate / 1000.0 << " kHz ";
    if (channels == 1) summary << "mono";
    else summary << channels << " channels";
    return summary.str();
}

void summarize_wav(std::string_view head, size_t bytes, GenerationResult& result) {
    if (head.size() < 44 || head.substr(0, 4) != "RIFF" || head.substr(8, 8) != "WAVEfmt " ||
        head.substr(36, 4) != "data" || bytes < 44) return;
    const auto channels = static_cast<unsigned char>(head[22]) | (static_cast<unsigned char>(head[23]) << 8);
    const auto field = [&](size_t offset) {
        uint32_t value = 0;
        for (size_t i = 0; i < 4; ++i) value |= uint32_t(static_cast<unsigned char>(head[offset + i])) << (i * 8);
        return value;
    };
    const auto rate = field(24);
    const auto bytes_per_second = field(28);
    if (rate < 8000 || rate > 192000 || bytes_per_second == 0) return;
    result.sample_rate = static_cast<int>(rate);
    result.audio_s = double(bytes - 44) / bytes_per_second;
    result.summary = audio_summary(result.audio_s, result.sample_rate, channels);
}

}  // namespace

std::string numbered_output(const std::string& output, int index) {
    if (index == 0) return output;
    const auto path = file_path(output);
    auto name = path.stem();
    name += "-" + std::to_string(index + 1);
    name += path.extension();
    const auto numbered = (path.parent_path() / name).u8string();
    return {numbered.begin(), numbered.end()};
}

json live_session(const Model& model, const json& params) {
    // Turn by turn: the text comes after each pause, and silence gets none. --set vad=false changes that.
    json session = {{"model", model.server_model}};
    if (model.params.contains("vad")) session["vad"] = true;  // a diarizer has none: it must hear every pause
    if (const auto language = model.params.find("language"); language != model.params.end() && !language->second.def.is_null())
        session["language"] = language->second.def;
    const auto fields = server_params(model, params);
    for (const auto& [key, value] : fields.items()) {
        if (!load_options(model, {{key, value}}).empty()) continue;  // a session cannot change how the model is loaded
        if (key == "control") session["control"].update(value);
        else if (key == "language" || key == "prompt" || key == "vad" || key == "vad_threshold") session[key] = value;
        else if (!key.starts_with("timestamp_granularities")) session["control"][key] = value;
        else if (value != "none") session["timestamp_granularities"] = json::array({value});
    }
    return session;
}

std::string no_live_speakers(const Model& model, const std::string& backend) {
    if (model.features.value("live_speakers", "") != "now")
        return model.id + " does not say who is speaking during a talk";
    // A graphics card runs both models faster than people talk. The processor alone does not; Metal is not measured.
    if (backend != "cuda" && backend != "rocm")
        return "speaker labels during a talk need an NVIDIA or AMD graphics card";
    return "";
}

std::string no_live_turns(const Model& diarizer) {
    if (diarizer.features.value("live_microphone", "") != "unsupported") return "";
    return diarizer.id + " says who spoke after the whole recording, not during a talk";
}

json speakers_session(const std::string& server_model) {
    // The step of 1.12 seconds that NVIDIA gives this model beside a live speech model.
    return {{"model", server_model}, {"timestamp_granularities", json::array({"segment"})},
            {"control", {{"latency", "asr_la13"}}}};
}

void probe_output(const std::string& output) {
    if (output.empty() || output == "-") return;
    const auto path = file_path(output);
    std::error_code error;
    const auto status = fs::status(path, error);
    if (error && error != std::errc::no_such_file_or_directory)
        throw std::runtime_error("could not write output '" + output + "' (" + error.message() + ")");
    if (fs::exists(status)) {
#ifdef _WIN32
        const bool writable = _waccess(path.c_str(), 2) == 0;
#else
        const bool writable = ::access(path.c_str(), W_OK) == 0;
#endif
        if (!fs::is_regular_file(status) || !writable)
            throw std::runtime_error("could not write output '" + output + "'");
    }
    const Output probe(output);
}

bool video_input(const std::string& path) {
    const auto ending = lower_ending(path);
    for (const char* video : {"mp4", "mov", "mkv", "webm", "avi", "flv", "gif", "ts", "m4v"})
        if (ending == video) return true;
    return false;
}

bool upscaler_input(const std::string& path) {
    const auto ending = lower_ending(path);
    for (const char* picture : {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"})
        if (ending == picture) return true;
    return video_input(path);
}

std::string upscaled_name(const std::string& input) {
    auto ending = lower_ending(input);
    if (video_input(input)) ending = "mp4";
    else if (!upscaler_input(input)) ending = "png";
    auto name = file_path(input).stem();
    name += "_out." + ending;
    const auto utf8 = name.u8string();
    return std::string(utf8.begin(), utf8.end());
}

std::string output_format(const Model& model, const Precision& precision, const std::string& output, bool stream,
                          const json& params) {
    if (stream && !precision.stream)
        throw std::runtime_error(model.id + ":" + precision.tag + " does not support streaming output");

    std::string format;
    if (output.empty() || output == "-") {
        if (stream && model.kind == "speech") format = "pcm";
        else if (stream && model.kind == "transcription") format = "text";
        else if (const auto turns = params.find("diarization"); turns != params.end() && *turns == true)
            format = "srt";  // who spoke when says little without the times
        else format = model.outputs.at("default").get<std::string>();
    } else {
        format = file_path(output).extension().string();
        if (!format.empty()) format.erase(0, 1);
        std::transform(format.begin(), format.end(), format.begin(),
                       [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    }
    if (format == "txt") format = "text";
    if (format == "raw" && model.kind == "speech") format = "pcm";
    // A transcript says who spoke when only with speaker labels.
    const auto labels = model.params.find("diarizer");
    if (format == "rttm" && labels != model.params.end()) {
        if (params.contains("diarizer")) return format;
        const auto& models = labels->second.values;
        throw std::runtime_error("rttm needs speaker labels; add --set diarizer=" + (models.empty() ? "MODEL" : models.front()));
    }
    const auto& supported = model.outputs.at("formats");
    if (std::find(supported.begin(), supported.end(), format) == supported.end() &&
        !(format == "text" && std::find(supported.begin(), supported.end(), "txt") != supported.end())) {
        std::string choices;
        for (const auto& choice : supported) {
            if (!choices.empty()) choices += ", ";
            choices += choice.get<std::string>();
        }
        if (format.empty()) throw std::runtime_error("output needs an extension; formats for " + model.id + ": " + choices);
        throw std::runtime_error("output format '" + format + "' is not supported by " + model.id + "; use " + choices);
    }
    if (stream && model.kind == "transcription" && format != "text")
        throw std::runtime_error("streaming transcription needs text output; use -o file.txt or -o -");
    return format;
}

GenerationResult generate(const Model& model, const Precision& precision, int port, const json& params, const json& inputs,
                          const std::string& prompt, const std::string& task, std::string output,
                          bool stream, bool json_output, bool verbose, bool progress,
                          const std::function<bool()>& interrupted,
                          const std::function<bool(std::string_view, int)>& audio_tap, int count,
                          const ServeTarget* server, std::set<std::string>* warned_wavs) {
    const auto format = output_format(model, precision, output, stream, params);
    const bool speech = model.kind == "speech";
    const bool asr = model.kind == "transcription";
    if (output.empty() && !asr) output = model.id + "." + format;
    if (output == "-" && !asr && json_output)
        throw std::runtime_error("binary output to stdout cannot be combined with --json");
    const bool stream_wav = speech && stream && format == "wav";
    GenerationResult result;
    // An image or a video is streamed for its steps, which the progress line shows.
    auto request = build_request(model, params, inputs, prompt, task, stream_wav ? "pcm" : format,
                                 speech || asr ? stream : progress, result.input_chars, count, server, warned_wavs);
    if (server && request.body.size() > (asr ? max_recording_mb : max_request_mb) << 20)
        throw ServerRefused("the request is larger than a server takes");

    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(2, 0);
    client.set_read_timeout(reply_wait(request_timeout(), asr, count).count(), 0);
    client.set_write_timeout(30, 0);
    client.set_keep_alive(false);
    if (speech && stream) request.headers.emplace("TE", vc::kStreamError);  // see server/src/util.h
    const auto start = Clock::now();
    std::atomic<size_t> chunks{0};
    std::atomic<int> first_step{0}, step{0}, steps{0};
    std::atomic<double> first_step_s{0}, step_s{0};
    bool showed_progress = false;
    StopThread watcher([&](StopToken stop) {
        unsigned tick = 0;
        size_t width = 0;
        while (!stop.stop_requested()) {
            if (interrupted && interrupted()) end_wait(client);
            if (progress && ++tick >= 10 && tick % 4 == 2) {
                std::string bar(16, '-');
                const int done = step, all = steps;
                if (done) bar.replace(0, 16 * done / all, 16 * done / all, '=');
                else bar.replace(((tick - 10) / 4) % 12, 4, "====");
                std::ostringstream line;
                line << '\r' << (speech ? "speaking " : asr ? "listening" : "generating") << "  [" << bar << "]  "
                     << std::fixed << std::setprecision(1) << seconds_since(start) << " s";
                const auto count = chunks.load();
                if (all) {  // the step or frame being computed
                    line << (request.path == "/v1/videos/upscale" ? "    frame " : "    step ") << std::min(done + 1, all) << " of " << all;
                    // The first step also loads and warms up, so the time left is counted from the next.
                    const double left = done > first_step ? (step_s - first_step_s) / (done - first_step) * (all - done) : 0;
                    if (left >= 90) line << ", " << std::lround(left / 60) << " min left";
                    else if (left >= 1) line << ", " << std::lround(left) << " s left";
                    if (done == all) line << ", finishing";
                } else if (count) line << "    " << count << (count == 1 ? " chunk" : " chunks");
                // A server may still be loading the model.
                else if (!speech && !asr && !server) line << "    reading the prompt" << (inputs.empty() ? "" : " and your files");
                auto text = line.str();
                // The line stays inside the window: the bar goes first. '\r' takes no column and the last one stays empty.
                const auto columns = terminal_columns();
                const auto room = columns ? columns : std::string::npos;
                if (text.size() > room) text.erase(text.find("  ["), bar.size() + 4);
                if (text.size() > room) text.resize(room);
                text.resize(width = std::min(room, std::max(width, text.size())), ' ');  // over what the last line leaves
                write_stderr(text);
                showed_progress = true;
            }
            stop.sleep_for(std::chrono::milliseconds(50));
        }
        const auto columns = terminal_columns();
        if (showed_progress) write_stderr('\r' + std::string(columns ? std::min<size_t>(79, columns - 1) : 79, ' ') + '\r');
    });

    const bool raw_pcm = speech && format == "pcm";
    // A server has no route for its runner's rate: the catalog's is the one that it uses itself.
    if ((stream_wav || raw_pcm) && !(result.sample_rate = server ? model.outputs.value("sample_rate", 0)
                                                                 : speech_rate(client, model.server_model, verbose)))
        throw ServerRefused("the server cannot say the sample rate");
    const bool text_stdout = asr && (output.empty() || output == "-");
    // KittenASR may replace a hypothesis. Emit its authoritative final text on plain stdout;
    // the temporary output file can instead receive and replace live hypotheses safely.
    const bool revisable_stdout = text_stdout && (model.id.starts_with("kitten-asr-") ||
                                                   model.server_model.starts_with("kitten-asr-"));
    const bool live_text = asr && stream && (!text_stdout || (!json_output && !revisable_stdout));
    Output destination(live_text && text_stdout ? "-" : (text_stdout ? "" : output));
    if (stream_wav) destination.write(vc::wav_header(result.sample_rate, 0), true);

    if (!output.empty()) result.output_path = output;
    size_t bytes = 0;
    int status = 0;
    std::string buffered, audio_header, streamed_text;
    auto media = json::array();  // the video, or each image: the completed events of a stream
    bool stream_done = false, media_events = false;
    if (verbose) std::cerr << "http     POST " << request.path << '\n';
    const auto post_start = Clock::now();
    const auto first_output = [&] {
        if (result.first_output_s == 0) result.first_output_s = seconds_since(post_start);
    };
    request.response_handler = [&](const httplib::Response& response) {
        status = response.status;
        if (verbose) std::cerr << "http     " << status << ' ' << response.reason << '\n';
        const auto content_type = response.get_header_value("Content-Type");
        if (const auto timing = response.get_header_value("Server-Timing"); server && timing.starts_with("load;dur="))
            result.load_s = std::strtod(timing.c_str() + 9, nullptr) / 1000;
        media_events = !speech && !asr && content_type.starts_with("text/event-stream");
        if (status >= 200 && status < 300 && speech &&
            !content_type.starts_with("audio/") && content_type != "application/octet-stream") {
            throw std::runtime_error("runner returned an unexpected speech content type");
        }
        return !(interrupted && interrupted());
    };
    const auto text_delta = [&](std::string delta) {
        if (streamed_text.empty()) delta.erase(0, delta.find_first_not_of(' '));
        if (delta.empty()) return;
        first_output();
        chunks++;
        if (live_text) destination.write(delta, true);
        streamed_text += delta;
    };
    request.content_receiver = [&](const char* data, size_t size, uint64_t, uint64_t) {
        if (interrupted && interrupted()) return false;
        if (size == 0) return true;
        if (status < 200 || status >= 300) {
            buffered.append(data, size);
            return true;
        }
        if (speech) {
            first_output();
            chunks++;
            if (audio_tap && !audio_tap({data, size}, result.sample_rate)) return false;
            destination.write({data, size}, stream);
            if (format == "wav" && !stream_wav && audio_header.size() < 44)
                audio_header.append(data, std::min(size, 44 - audio_header.size()));
            bytes += size;
            return true;
        }
        size_t from = buffered.size(), newline;  // a finished video is one line of many chunks: look at each only once
        buffered.append(data, size);
        if (asr ? !stream : !media_events) {
            if (asr) first_output();
            return true;
        }
        while ((newline = buffered.find('\n', from)) != std::string::npos) {
            std::string line = buffered.substr(0, newline);
            buffered.erase(0, newline + 1);
            from = 0;
            if (!line.starts_with("data:")) continue;
            auto event = json::parse(std::string_view(line).substr(5), nullptr, false);
            if (!event.is_object()) continue;
            const auto type = event.value("type", "");
            if (type == "error") {
                if (live_text && text_stdout && !streamed_text.empty()) destination.write("\n", true);  // the error gets its own line
                throw RunnerResponseError(event.value("status", 500), error_field(event, "message", "the runner failed"),
                                          error_field(event, "hint"));
            }
            if (type.ends_with(".progress") && event.value("steps", 0) > 0) {
                steps = event.value("steps", 0);
                step_s = seconds_since(start);
                const int done = std::clamp(event.value("step", 0), 0, steps.load());
                if (!step) first_step_s = step_s.load(), first_step = done;
                step = done;
            }
            if (type.ends_with(".completed")) media.push_back(std::move(event));
            if (type == "transcript.text.delta") text_delta(event.value("delta", ""));
            if (type == "transcript.text.snapshot") {
                const auto replacement = event.value("text", "");
                if (replacement.starts_with(streamed_text)) text_delta(replacement.substr(streamed_text.size()));
                else if (!text_stdout || revisable_stdout) {
                    first_output();
                    if (live_text) destination.replace_text(replacement);
                    streamed_text = replacement;
                }
            }
            if (type == "transcript.text.done") {
                result.text = event.value("text", "");
                stream_done = true;
                first_output();
            }
        }
        return true;
    };
    const auto response = client.send(request);
    watcher.request_stop();
    watcher.join();
    if (interrupted && interrupted()) throw std::runtime_error("generation interrupted");
    if (!response && server && (response.error() == httplib::Error::Connection ||
                                response.error() == httplib::Error::ConnectionTimeout))
        throw ServerRefused("it does not answer");
    if (!response) throw RunnerConnectionError("could not read the runner response (" + httplib::to_string(response.error()) + ")");
    status = response->status;
    // The engine failed after the audio had started. The output, if a file, is dropped as after any other error.
    if (const auto failed = json::parse(response->get_header_value(vc::kStreamErrorTrailer), nullptr, false);
        failed.is_object())
        throw RunnerResponseError(failed.value("status", 500), error_field(failed, "message", "the runner failed"),
                                  error_field(failed, "hint"));
    if (status < 200 || status >= 300) {
        const auto body = json::parse(buffered, nullptr, false);
        const auto fallback = "runner rejected the " + model.kind + " request (HTTP " + std::to_string(status) + ")";
        // Refused before any work: this command's own runner takes it, or gives the same error.
        if (server && (status < 500 || status == 503)) throw ServerRefused(error_field(body, "message", fallback));
        throw RunnerResponseError(status, error_field(body, "message", fallback), error_field(body, "hint"));
    }

    if (speech) {
        if (bytes == 0) throw std::runtime_error("runner returned no audio bytes");
        if (stream_wav) {
            if (bytes > std::numeric_limits<uint32_t>::max() - 36 || bytes % 2 != 0)
                throw std::runtime_error("PCM response cannot be saved as a WAV file");
            destination.wav_header(result.sample_rate, static_cast<uint32_t>(bytes));
            audio_header = vc::wav_header(result.sample_rate, static_cast<uint32_t>(bytes));
            bytes += 44;
        }
        if (format == "wav") {
            summarize_wav(audio_header, bytes, result);
        } else if (raw_pcm) {
            result.audio_s = double(bytes) / (2 * result.sample_rate);
            result.summary = audio_summary(result.audio_s, result.sample_rate, 1) + " s16le";
        }
    } else if (asr) {
        if (stream) {
            if (!stream_done) throw RunnerConnectionError("runner closed the transcription stream before the final result");
            if (!live_text || streamed_text.empty()) {
                if (!text_stdout || live_text) destination.write(result.text);
            } else if (result.text.starts_with(streamed_text)) {
                destination.write(std::string_view(result.text).substr(streamed_text.size()));
            } else if (!text_stdout) {
                destination.replace_text(result.text);
            }
            if (live_text || !text_stdout) destination.write("\n");
            if (live_text || !text_stdout) result.text.clear();
        } else {
            const bool aligned = format == "verbose_json" && params.contains("align_text");  // the text was given, the times are the answer
            if (text_stdout && !aligned && (format == "json" || format == "verbose_json")) {
                const auto body = json::parse(buffered, nullptr, false);
                if (!body.is_object()) throw std::runtime_error("runner returned invalid transcription JSON");
                result.text = body.value("text", "");
                // Several files: one transcript per line, in input order.
                for (const auto& transcript : body.value("transcripts", json::array())) {
                    result.text += transcript.value("text", "") + "\n";
                }
                if (body.contains("transcripts") && !result.text.empty()) result.text.pop_back();
            } else if (text_stdout) {
                result.text = std::move(buffered);
            } else {
                destination.write(buffered);
            }
        }
    } else {
        if (media_events && media.empty()) throw RunnerConnectionError("runner closed the stream before the result");
        if (!media_events) {
            auto body = json::parse(buffered, nullptr, false);
            if (!body.is_object()) throw std::runtime_error("runner returned invalid media JSON");
            media = count > 1 ? body.value("data", json::array()) : json::array({std::move(body)});
        }
        if (media.size() != static_cast<size_t>(count))
            throw std::runtime_error("runner returned " + std::to_string(media.size()) + " of " + std::to_string(count) + " images");
        const bool video = model.kind == "video" || request.path == "/v1/videos/upscale";
        const char* key = media_events || count > 1 ? "b64_json" : model.kind == "music" ? "audio_b64" : video ? "video_b64" : "image_b64";
        for (int index = 0; index < count; ++index) {
            const auto& item = media[static_cast<size_t>(index)];
            if (index == 0) {
                destination.write(media_bytes(item, key));
            } else {
                Output next(numbered_output(output, index));
                next.write(media_bytes(item, key));
                next.finish();
            }
            if (count > 1) result.images.emplace_back(numbered_output(output, index), item.at("seed").get<int64_t>());
        }
        if (params.contains("seed") && params.at("seed") == -1) {
            const auto effective = media[0].find("effective");
            if (count > 1) result.random_seed = result.images.front().second;
            else if (effective != media[0].end() && effective->contains("seed"))
                result.random_seed = effective->at("seed").get<int64_t>();
        }
        first_output();
    }
    if (result.load_s > 0) result.first_output_s = std::max(0.0, result.first_output_s - result.load_s);
    destination.finish();
    return result;
}

}  // namespace mm
