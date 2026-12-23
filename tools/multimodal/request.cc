#include "request.h"

#include <httplib.h>

#include "../../server/src/util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "end_wait.h"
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
void set_multipart(httplib::Request& request, const json& fields, const json& audio) {
    httplib::MultipartFormDataItems form;
    for (const auto& path : audio.is_array() ? audio : json::array({audio})) {
        // The upload name labels each transcript of a several-file request; multipart headers cannot carry quotes,
        // backslashes or line breaks.
        auto name = path.get<std::string>();
        name.erase(0, name.find_last_of("/\\") + 1);
        std::replace_if(name.begin(), name.end(), [](char c) { return c == '"' || c == '\r' || c == '\n'; }, '_');
        form.push_back({"file", read_input_file(path.get<std::string>(), max_recording_mb), name, "application/octet-stream"});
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
        } else if (key == "model" || key == "language" || key == "prompt" || key == "temperature" ||
                   key == "response_format" || key == "stream" || key == "beam_size" || key == "vad") {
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
                               const std::string& format, bool stream, std::size_t& input_chars) {
    httplib::Request request;
    request.method = "POST";
    request.path = model.route;
    auto fields = server_params(model, params);
    fields["model"] = model.server_model;
    const auto main = main_input(model, inputs);
    if (model.kind == "transcription") {
        if (task == "translate" || task == "translation") request.path = "/v1/audio/translations";
        if (main.empty()) throw std::runtime_error("an audio input file is required");
        if (stream && inputs.at(main).is_array() && inputs.at(main).size() > 1)
            throw std::runtime_error("--stream takes one recording; drop --stream to transcribe several");
        fields["response_format"] = format;
        fields["stream"] = stream;
        if (!prompt.empty()) fields["prompt"] = prompt;
        set_multipart(request, fields, inputs.at(main));
        return request;
    }

    const bool speech = model.kind == "speech";
    fields[speech ? "input" : "prompt"] = main.empty() ? prompt : read_input_file(inputs.at(main).get<std::string>());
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
    }
    for (const auto& [role, path] : inputs.items()) {
        if (role == main) continue;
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

std::string output_format(const Model& model, const Precision& precision, const std::string& output, bool stream) {
    if (stream && !precision.stream)
        throw std::runtime_error(model.id + ":" + precision.tag + " does not support streaming output");

    std::string format;
    if (output.empty() || output == "-") {
        if (stream && model.kind == "speech") format = "pcm";
        else if (stream && model.kind == "transcription") format = "text";
        else format = model.outputs.at("default").get<std::string>();
    } else {
        format = file_path(output).extension().string();
        if (!format.empty()) format.erase(0, 1);
        std::transform(format.begin(), format.end(), format.begin(),
                       [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    }
    if (format == "txt") format = "text";
    if (format == "raw" && model.kind == "speech") format = "pcm";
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
                          const std::function<bool(std::string_view, int)>& audio_tap) {
    const auto format = output_format(model, precision, output, stream);
    const bool speech = model.kind == "speech";
    const bool asr = model.kind == "transcription";
    if (output.empty() && !asr) output = model.id + "." + format;
    if (output == "-" && !asr && json_output)
        throw std::runtime_error("binary output to stdout cannot be combined with --json");
    const bool stream_wav = speech && stream && format == "wav";
    GenerationResult result;
    // An image or a video is streamed for its steps, which the progress line shows.
    auto request = build_request(model, params, inputs, prompt, task, stream_wav ? "pcm" : format,
                                 speech || asr ? stream : progress, result.input_chars);

    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(2, 0);
    client.set_read_timeout(asr ? 4 * 3600 + 20 : 3600, 0);  // the runner allows a recording as long as it lasts
    client.set_write_timeout(30, 0);
    client.set_keep_alive(false);
    const auto start = Clock::now();
    std::atomic<size_t> chunks{0};
    std::atomic<int> first_step{0}, step{0}, steps{0};
    std::atomic<double> first_step_s{0}, step_s{0};
    bool showed_progress = false;
    StopThread watcher([&](StopToken stop) {
        unsigned tick = 0;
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
                if (done) {
                    line << "    step " << done << " of " << all;
                    // The first step also loads and warms up, so the time left is counted from the next.
                    const double left = done > first_step ? (step_s - first_step_s) / (done - first_step) * (all - done) : 0;
                    if (left >= 90) line << ", " << std::lround(left / 60) << " min left";
                    else if (left >= 1) line << ", " << std::lround(left) << " s left";
                    if (done == all) line << ", finishing";
                    line << "      ";
                } else if (count) line << "    " << count << (count == 1 ? " chunk" : " chunks");
                else line << "          ";
                write_stderr(line.str());
                showed_progress = true;
            }
            stop.sleep_for(std::chrono::milliseconds(50));
        }
        if (showed_progress) write_stderr('\r' + std::string(79, ' ') + '\r');
    });

    const bool raw_pcm = speech && format == "pcm";
    if (stream_wav || raw_pcm) result.sample_rate = speech_rate(client, model.server_model, verbose);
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
    json media;  // the last event of a streamed image or video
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
            if (media_events && type == "error")
                throw RunnerResponseError(500, error_field(event, "message", "the runner failed"), error_field(event, "hint"));
            if (type.ends_with(".progress") && event.value("steps", 0) > 0) {
                steps = event.value("steps", 0);
                step_s = seconds_since(start);
                const int done = std::clamp(event.value("step", 0), 0, steps.load());
                if (!step) first_step_s = step_s.load(), first_step = done;
                step = done;
            }
            if (type.ends_with(".completed")) media = std::move(event);
            if (type == "error") throw std::runtime_error(error_field(event, "message", "runner reported a streaming error"));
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
    if (!response) throw RunnerConnectionError("could not read the runner response (" + httplib::to_string(response.error()) + ")");
    status = response->status;
    if (status < 200 || status >= 300) {
        const auto body = json::parse(buffered, nullptr, false);
        const auto fallback = "runner rejected the " + model.kind + " request (HTTP " + std::to_string(status) + ")";
        throw RunnerResponseError(status, error_field(body, "message", fallback), error_field(body, "hint"));
    }

    if (speech) {
        if (bytes == 0) throw RunnerResponseError(status, "runner returned no audio bytes", "");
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
            if (text_stdout && (format == "json" || format == "verbose_json")) {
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
        if (media_events && media.is_null()) throw RunnerConnectionError("runner closed the stream before the result");
        const auto body = media_events ? std::move(media) : json::parse(buffered, nullptr, false);
        if (!body.is_object()) throw std::runtime_error("runner returned invalid media JSON");
        destination.write(media_bytes(body, media_events ? "b64_json" : model.kind == "image" ? "image_b64" : "video_b64"));
        if (params.contains("seed") && params.at("seed") == -1) {
            if (const auto effective = body.find("effective"); effective != body.end() && effective->contains("seed"))
                result.random_seed = effective->at("seed").get<int64_t>();
        }
        first_output();
    }
    destination.finish();
    return result;
}

GenerationResult speak_pieces(std::string first, const std::function<std::string()>& next,
                              const std::function<GenerationResult(const std::string& text, const std::string& pcm)>& speak,
                              const std::function<void(const fs::path&)>& play, const std::string& output,
                              const fs::path& scratch, const std::function<bool()>& interrupted) {
    struct Folder {
        fs::path path;
        ~Folder() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } folder{scratch / ("play-" + vc::new_request_id())};
    fs::create_directories(folder.path);

    // Plays the pieces in order while the next ones are made. A run that fails drops what has not started.
    struct Player {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<fs::path> files;
        bool closed = false;
        std::thread thread;
        void close(bool drop) {
            {
                const std::lock_guard lock(mutex);
                if (drop) files.clear();
                closed = true;
            }
            changed.notify_all();
            if (thread.joinable()) thread.join();
        }
        ~Player() { close(true); }
    } player;
    player.thread = std::thread([&] {
        for (;;) {
            fs::path file;
            {
                std::unique_lock lock(player.mutex);
                player.changed.wait(lock, [&] { return player.closed || !player.files.empty(); });
                if (player.files.empty()) return;
                file = std::move(player.files.front());
                player.files.pop_front();
            }
            play(file);
            std::error_code ignored;
            fs::remove(file, ignored);
        }
    });

    Output all(output);
    GenerationResult result;
    std::uint32_t bytes = 0;
    std::size_t chars = 0, piece = 0;
    const auto raw = folder.path / "piece.pcm";
    const auto name = raw.u8string();
    const std::string raw_file(name.begin(), name.end());
    GenerationResult made;
    // Sentences the runner refused, such as one in a script the model cannot read, and why.
    std::string held, why;
    std::exception_ptr refusal;
    const auto say = [&](const std::string& text) {
        try {
            made = speak(text, raw_file);
            return true;
        } catch (const RunnerResponseError& error) {
            why = error.what();
            refusal = std::current_exception();
            return false;
        }
    };
    const auto leave_out = [&] {
        for (char& c : held)
            if (static_cast<unsigned char>(c) < 32) c = ' ';
        held.erase(held.find_last_not_of(' ') + 1);
        std::cerr << "warning: could not speak, so left out: " << held << " (" << why << ")\n";
    };
    for (; !first.empty(); first = next()) {
        // A refused sentence goes in front of the next one. If the two are refused too and the new one alone is
        // not, the old one is left out, so that it cannot silence all that follows.
        if (!say(held + first)) {
            if (held.empty() || !say(first)) {
                held += first;
                continue;
            }
            leave_out();
        }
        held.clear();
        const auto pcm = read_input_file(raw_file, 4095);
        fs::remove(raw);
        if (piece == 0) {
            result = made;
            all.write(vc::wav_header(made.sample_rate, 0));
        }
        if (pcm.size() > std::numeric_limits<uint32_t>::max() - 36 - bytes || pcm.size() % 2 != 0)
            throw std::runtime_error("PCM response cannot be saved as a WAV file");
        all.write(pcm);
        bytes += static_cast<std::uint32_t>(pcm.size());
        chars += made.input_chars;

        const auto wav = folder.path / (std::to_string(piece) + ".wav");
        std::ofstream file(wav, std::ios::binary);
        file << vc::wav_header(made.sample_rate, static_cast<std::uint32_t>(pcm.size())) << pcm;
        file.close();
        if (!file) throw std::runtime_error("could not write " + wav.string());
        {
            const std::lock_guard lock(player.mutex);
            player.files.push_back(wav);
        }
        player.changed.notify_all();
        ++piece;
    }
    if (interrupted()) throw std::runtime_error("generation interrupted");
    if (!held.empty()) {
        if (piece == 0) std::rethrow_exception(refusal);
        leave_out();
    }
    all.wav_header(result.sample_rate, bytes);
    all.finish();
    player.close(false);
    result.output_path = output;
    result.input_chars = chars;
    result.audio_s = double(bytes) / (2 * result.sample_rate);
    result.summary = audio_summary(result.audio_s, result.sample_rate, 1);
    return result;
}

}  // namespace mm
