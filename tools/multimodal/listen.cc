// `multimodal listen`: FFmpeg reads the microphone, and the runner's live transcription writes it down.
#include "listen.h"

#include "cli_options.h"
#include "runner.h"

#include <httplib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace mm {
namespace {

namespace fs = std::filesystem;
namespace wire = httplib::detail;
using json = nlohmann::json;

// As much of the WebSocket protocol as live transcription needs, to a runner on this computer.
class LiveSocket {
public:
  explicit LiveSocket(int port) {
    auto error = httplib::Error::Success;
    socket_ = wire::create_client_socket("127.0.0.1", "", port, AF_INET, true, false, nullptr, 10, 0, 3600, 0, 3600, 0, "",
                                         error);
    if (socket_ == INVALID_SOCKET) fail();
    // A week to read: a quiet room gives the runner nothing to send back, and that is no reason to stop.
    stream_ = std::make_unique<wire::SocketStream>(socket_, 7 * 24 * 3600, 0, 3600, 0);
    const std::string request =
        "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
        "Sec-WebSocket-Key: bXVsdGltb2RhbC1taWNybw==\r\nSec-WebSocket-Version: 13\r\n\r\n";
    if (!write(request)) fail();
    std::string answer;
    for (char byte; !answer.ends_with("\r\n\r\n"); answer += byte)
      if (answer.size() > 8192 || !read(&byte, 1)) fail();
    if (!answer.starts_with("HTTP/1.1 101")) fail();
  }

  ~LiveSocket() {
    if (socket_ != INVALID_SOCKET) wire::close_socket(socket_);
  }
  LiveSocket(const LiveSocket&) = delete;
  LiveSocket& operator=(const LiveSocket&) = delete;

  // One message, from whichever thread. A zero mask leaves the bytes as they are: masks guard proxies, and there is none.
  bool send(unsigned char opcode, std::string_view payload) {
    std::string frame(1, static_cast<char>(0x80 | opcode));
    const std::uint64_t size = payload.size();
    if (size <= 125) {
      frame += static_cast<char>(0x80 | size);
    } else {
      const bool extended = size > 65535;
      frame += static_cast<char>(extended ? 0xff : 0xfe);
      for (int shift = extended ? 56 : 8; shift >= 0; shift -= 8) frame += static_cast<char>(size >> shift);
    }
    frame.append(4, '\0');
    frame += payload;
    const std::lock_guard lock(sending_);
    return write(frame);
  }

  // The next text message, or false once the runner has closed.
  bool receive(std::string& message) {
    message.clear();
    std::array<unsigned char, 2> head{};
    while (read(head.data(), head.size())) {
      std::uint64_t size = head[1] & 0x7f;
      if (size > 125) {
        std::array<unsigned char, 8> more{};
        const std::size_t count = size == 126 ? 2 : 8;
        if (!read(more.data(), count)) return false;
        size = 0;
        for (std::size_t i = 0; i < count; ++i) size = size << 8 | more[i];
      }
      if (size > 64u << 20) return false;
      std::string payload(static_cast<std::size_t>(size), '\0');
      if (!read(payload.data(), payload.size())) return false;
      const int opcode = head[0] & 0x0f;
      if (opcode == 8) return false;
      if (opcode == 9) send(10, payload);
      if (opcode > 2) continue;
      message += payload;
      if (head[0] & 0x80) return true;  // the last piece of the message
    }
    return false;
  }

  void shut() { wire::shutdown_socket(socket_); }

private:
  [[noreturn]] static void fail() {
    throw CliError(5, "cannot open the model's live transcription", "run it again with -v to see why");
  }
  // Not stream_->write: it first peeks at the socket, and waits there when the reading thread has just taken what it saw.
  bool write(const std::string& data) {
    for (std::size_t at = 0; at < data.size();) {
      const auto count = wire::send_socket(socket_, data.data() + at, data.size() - at, CPPHTTPLIB_SEND_FLAGS);
      if (count <= 0) return false;
      at += static_cast<std::size_t>(count);
    }
    return true;
  }
  bool read(void* data, std::size_t size) {
    auto* at = static_cast<char*>(data);
    while (size) {
      const auto count = stream_->read(at, size);
      if (count <= 0) return false;
      at += count;
      size -= static_cast<std::size_t>(count);
    }
    return true;
  }

  socket_t socket_ = INVALID_SOCKET;
  std::unique_ptr<wire::SocketStream> stream_;
  std::mutex sending_;
};

std::string ffmpeg_says(std::vector<std::string> args) {
  args.insert(args.begin(), {runner_ffmpeg_path().string(), "-hide_banner"});
  return run_tool(args, std::chrono::seconds(30)).output;
}

void require_ffmpeg() {
  if (const auto ffmpeg = runner_ffmpeg_path(); !ffmpeg_available(ffmpeg))
    throw CliError(5, "ffmpeg was not found at " + ffmpeg.string(),
                   "install FFmpeg or set MULTIMODAL_FFMPEG to an executable path");
}

// FFmpeg's input arguments for the microphone. With several, the next is tried when one gives no sound.
std::vector<std::vector<std::string>> microphones(const std::string& mic) {
  // For tests, and to try this without a microphone: a recording, read as fast as it plays.
  if (const char* file = std::getenv("MULTIMODAL_MIC_FILE"); file && *file) return {{"-re", "-i", file}};
#if defined(_WIN32)
  // DirectShow has no name for the default microphone, so it is the first one that FFmpeg lists.
  auto name = mic;
  if (name.empty()) {
    std::istringstream lines(ffmpeg_says({"-list_devices", "true", "-f", "dshow", "-i", "dummy"}));
    for (std::string line; name.empty() && std::getline(lines, line);) {
      const auto begin = line.find('"'), end = line.find("\" (audio)");
      if (end != std::string::npos && begin < end) name = line.substr(begin + 1, end - begin - 1);
    }
    if (name.empty()) throw CliError(5, "no microphone was found", "connect one; see: multimodal listen --list-mics");
  }
  return {{"-f", "dshow", "-audio_buffer_size", "50", "-i", "audio=" + name}};
#elif defined(__APPLE__)
  return {{"-f", "avfoundation", "-i", ":" + (mic.empty() ? std::string("default") : mic)}};
#else
  if (mic.starts_with("alsa:")) return {{"-f", "alsa", "-i", mic.substr(5)}};
  // PipeWire answers as PulseAudio too. Without fragment_size the sound server chooses how much it holds back before it
  // hands the sound over, which can be seconds.
  std::vector<std::vector<std::string>> inputs{{"-f", "pulse", "-sample_rate", "16000", "-channels", "1",
                                                "-fragment_size", "3200", "-i", mic.empty() ? "default" : mic}};
  if (mic.empty()) inputs.push_back({"-f", "alsa", "-i", "default"});
  return inputs;
#endif
}

std::string last_line(const fs::path& path) {
  std::ifstream file(path);
  std::string last;
  for (std::string line; std::getline(file, line);)
    if (!line.empty()) last = line;
  return last;
}

// Gives the runner the microphone as FFmpeg hands it over. Returns why the microphone failed, or "".
std::string feed(LiveSocket& socket, const std::vector<std::vector<std::string>>& inputs, const fs::path& log,
                 bool status, const std::function<bool()>& interrupted) {
  std::string why;
  for (const auto& input : inputs) {
    std::vector<std::string> args{runner_ffmpeg_path().string(), "-hide_banner", "-loglevel", "error",
                                  "-probesize", "32", "-analyzeduration", "0"};
    args.insert(args.end(), input.begin(), input.end());
    args.insert(args.end(), {"-ac", "1", "-ar", "16000", "-f", "f32le", "-flush_packets", "1", "pipe:1"});
    std::array<char, 6400> bytes{};  // a tenth of a second
    std::size_t kept = 0;
    bool heard = false, stopping = false;
    ToolInput ffmpeg(args, log, true);
    while (const auto count = ffmpeg.read(bytes.data() + kept, bytes.size() - kept)) {
      if (!std::exchange(heard, true) && status) std::cerr << "listening  Ctrl-C to stop\n";
      kept += count;
      const auto whole = kept - kept % sizeof(float);
      if (whole && !socket.send(2, {bytes.data(), whole})) return "";  // the runner ended the session, and says why
      std::memmove(bytes.data(), bytes.data() + whole, kept - whole);
      kept -= whole;
      // Ctrl-C in a terminal reaches FFmpeg too, but not on Windows, and not a signal sent to this program alone.
      if (interrupted() && !std::exchange(stopping, true)) ffmpeg.write("q");  // it hands over the rest, then ends
    }
    why = ffmpeg.finish() != 0 && !interrupted() ? "FFmpeg: " + last_line(log) : std::string();
    if (heard) {
      socket.send(1, R"({"type":"input_audio.done"})");
      return why;
    }
    if (interrupted()) break;
  }
  socket.shut();  // nothing was sent, so the runner has nothing to answer
  return interrupted() ? "" : why.empty() ? "it gave no sound" : why;
}

// The end of `text` that fits on a line of 79 columns: a preview that wrapped could not be written over.
std::string end_of_line(std::string text) {
  std::replace(text.begin(), text.end(), '\n', ' ');
  auto from = text.size();
  for (int columns = 0; from > 0;) {
    auto start = from - 1;
    while (start > 0 && (text[start] & 0xc0) == 0x80) --start;
    // From U+3000 on, as in Chinese, Japanese and Korean, a character takes two columns.
    columns += static_cast<unsigned char>(text[start]) >= 0xe3 ? 2 : 1;
    if (columns > 79) break;
    from = start;
  }
  return text.substr(from);
}

// The words so far. Those that a turn or a part ends with are printed for good. Those still being heard can change, so
// only a terminal shows them, on one line that the next event writes over.
struct Words {
  bool preview = false;
  std::string heard{};
  std::size_t printed = 0;
  bool shown = false;

  void add(const std::string& type, const json& event) {
    if (type == "transcript.text.delta") heard += event.value("delta", "");
    else if (type == "transcript.text.snapshot" || type == "transcript.text.done") heard = event.value("text", "");
    else return;
    heard.erase(0, heard.find_first_not_of(' '));
    if (std::exchange(shown, false)) std::cerr << '\r' << std::string(79, ' ') << '\r' << std::flush;
    auto rest = heard.size() > printed ? heard.substr(printed) : std::string();
    rest.erase(0, rest.find_first_not_of(' '));
    if (rest.empty()) return;
    // A guess that may still change carries "snapshot"; the text of a finished turn or part does not.
    if (type == "transcript.text.done" || (type == "transcript.text.snapshot" && !event.contains("snapshot"))) {
      std::cout << rest << '\n' << std::flush;
      printed = heard.size();
    } else if (preview) {
      std::cerr << end_of_line(rest) << std::flush;
      shown = true;
    }
  }
};

}  // namespace

void list_microphones() {
  require_ffmpeg();
#if defined(_WIN32)
  std::cout << ffmpeg_says({"-list_devices", "true", "-f", "dshow", "-i", "dummy"});
#elif defined(__APPLE__)
  std::cout << ffmpeg_says({"-f", "avfoundation", "-list_devices", "true", "-i", ""});
#else
  std::cout << "PulseAudio and PipeWire, for --mic NAME:\n" << ffmpeg_says({"-sources", "pulse"})
            << "ALSA, for --mic alsa:NAME:\n" << ffmpeg_says({"-sources", "alsa"});
#endif
}

void listen_to_microphone(int port, const json& session, const std::string& mic, const fs::path& log, bool json_events,
                          bool status, bool preview, const std::function<bool()>& interrupted) {
  require_ffmpeg();
  const auto inputs = microphones(mic);
  LiveSocket socket(port);
  std::string message;
  socket.receive(message);  // session.created
  socket.send(1, json{{"type", "session.config"}, {"session", session}}.dump());

  std::string broken;
  std::thread feeder([&] {
    try {
      broken = feed(socket, inputs, log, status, interrupted);
    } catch (const std::exception& error) {
      broken = error.what();
      socket.shut();
    }
  });
  Words words{preview};
  std::string failed, hint;
  bool done = false;
  while (!done && failed.empty() && std::cout && socket.receive(message)) {
    const auto event = json::parse(message, nullptr, false);
    if (!event.is_object()) continue;
    if (json_events) std::cout << message << '\n' << std::flush;
    const auto type = event.value("type", "");
    if (type == "error") {
      const auto error = event.value("error", json::object());
      failed = error.value("message", "the model could not listen");
      hint = error.value("hint", "");
    } else if (!json_events) {
      words.add(type, event);
    }
    done = type == "transcript.text.done";
  }
  socket.shut();  // whatever still sends stops
  feeder.join();
  std::error_code ignored;
  fs::remove(log, ignored);
  if (!failed.empty()) throw CliError(5, failed, hint);
  if (!broken.empty())
    throw CliError(5, "the microphone did not work: " + broken, "choose one with --mic; see: multimodal listen --list-mics");
  if (!done && !interrupted() && std::cout)
    throw CliError(5, "the model stopped listening", "run it again with -v to see why");
}

}  // namespace mm
