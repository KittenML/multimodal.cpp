// `multimodal listen`: the microphone is read (by FFmpeg, on Windows by Windows itself) and the runner's live
// transcription writes it down.
#include "listen.h"

#include "cli_options.h"
#include "mic_list.h"
#include "runner.h"

#include "../../server/src/speakers.h"

#include <httplib.h>
#ifdef _WIN32
#include <mmsystem.h>  // after httplib.h, which brings winsock2.h before windows.h
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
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

  // The other model that hears the same: it gets everything that is sent from now on.
  void share(LiveSocket* other) { other_ = other; }

  // One message, from whichever thread. A zero mask leaves the bytes as they are: masks guard proxies, and there is none.
  bool send(unsigned char opcode, std::string_view payload) {
    if (other_) other_->send(opcode, payload);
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

  void shut() {
    if (other_) other_->shut();
    wire::shutdown_socket(socket_);
  }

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
  LiveSocket* other_ = nullptr;
};

constexpr const char* kChooseMic = "choose one with --mic; see: multimodal listen --list-mics";

#ifdef _WIN32
std::string wave_error(MMRESULT code) {
  wchar_t text[MAXERRORLENGTH] = {};
  waveInGetErrorTextW(code, text, MAXERRORLENGTH);
  const auto utf8 = fs::path(text).u8string();
  return {utf8.begin(), utf8.end()};
}

// The names of the microphones, in the order of their device numbers.
std::vector<WaveName> wave_microphones() {
  std::vector<WaveName> names;
  for (UINT device = 0; device < waveInGetNumDevs(); ++device) {
    WAVEINCAPSW caps{};
    const auto found = waveInGetDevCapsW(device, &caps, sizeof caps) == MMSYSERR_NOERROR;
    std::wstring name = found ? caps.szPname : L"";
    const bool cut = name.size() >= MAXPNAMELEN - 1;
    // The cut can halve an emoji, which has no UTF-8, or leave a space at the end.
    while (!name.empty() && (name.back() == L' ' || (name.back() >= 0xd800 && name.back() <= 0xdbff))) name.pop_back();
    const auto utf8 = fs::path(name).u8string();
    names.push_back({{utf8.begin(), utf8.end()}, cut});
  }
  return names;
}

// The device number for --mic: the default microphone when it is empty or "default", else the one it names.
UINT wave_device(const std::string& mic) {
  const auto names = wave_microphones();
  if (names.empty()) throw CliError(5, "no microphone was found", "connect one, then see: multimodal listen --list-mics");
  if (mic.empty() || mic == "default") return WAVE_MAPPER;
  if (const auto device = named_microphone(names, mic)) return static_cast<UINT>(*device);
  throw CliError(5, "there is no microphone named '" + mic + "'", "see: multimodal listen --list-mics");
}

// The microphone as Windows records it: 16 kHz mono, a tenth of a second at a time.
class WaveMicrophone {
public:
  explicit WaveMicrophone(UINT device) {
    ready_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    const WAVEFORMATEX format{WAVE_FORMAT_PCM, 1, 16000, 32000, 2, 16, 0};
    const auto opened = waveInOpen(&input_, device, &format, reinterpret_cast<DWORD_PTR>(ready_), 0, CALLBACK_EVENT);
    // Windows says no more than MMSYSERR_ERROR when its privacy settings keep the microphone from programs.
    require(opened, opened == MMSYSERR_ERROR ? "turn on microphone access, also for desktop apps, in Windows Settings "
                                               "under Privacy & security, Microphone"
                                             : kChooseMic);
    for (std::size_t i = 0; i < kBlocks; ++i) {
      headers_[i].lpData = reinterpret_cast<LPSTR>(samples_[i].data());
      headers_[i].dwBufferLength = static_cast<DWORD>(sizeof samples_[i]);
      require(waveInPrepareHeader(input_, &headers_[i], sizeof(WAVEHDR)));
      require(waveInAddBuffer(input_, &headers_[i], sizeof(WAVEHDR)));
    }
    require(waveInStart(input_));
  }
  ~WaveMicrophone() { close(); }
  WaveMicrophone(const WaveMicrophone&) = delete;
  WaveMicrophone& operator=(const WaveMicrophone&) = delete;

  // Ends the recording. read() still hands over what was recorded before this.
  void stop() {
    stopped_ = true;
    waveInStop(input_);   // hands back the buffer being filled, with what it holds
    waveInReset(input_);  // and then every other one
    left_ = kBlocks;
  }

  // The next recorded sound as 32-bit floats, waiting up to a tenth of a second. False once stopped and all is read.
  bool read(std::vector<float>& out) {
    out.clear();
    if (stopped_ && left_ == 0) return false;
    auto& header = headers_[next_];
    if (!(header.dwFlags & WHDR_DONE)) {
      WaitForSingleObject(ready_, 100);
      if (!(header.dwFlags & WHDR_DONE)) return !stopped_;  // once stopped, a microphone that is gone has no more
    }
    const auto* recorded = samples_[next_].data();
    for (std::size_t i = 0; i < header.dwBytesRecorded / sizeof(std::int16_t); ++i) out.push_back(recorded[i] / 32768.f);
    if (stopped_) {
      --left_;
    } else {
      header.dwBytesRecorded = 0;
      check(waveInAddBuffer(input_, &header, sizeof(WAVEHDR)));
    }
    next_ = (next_ + 1) % kBlocks;
    return true;
  }

private:
  static constexpr std::size_t kBlocks = 50;  // five seconds, should the model be slow to take the sound

  // For the steps that open the microphone and start it.
  void require(MMRESULT code, const char* hint = kChooseMic) {
    if (code == MMSYSERR_NOERROR) return;
    const auto why = wave_error(code);
    close();
    throw CliError(5, "the microphone could not be opened: " + why, hint);
  }
  // While it records: feed_windows says what became of it.
  void check(MMRESULT code) {
    if (code == MMSYSERR_NOERROR) return;
    const auto why = wave_error(code);
    close();
    throw std::runtime_error(why);
  }
  void close() {
    if (input_) {
      waveInReset(input_);
      for (auto& header : headers_)
        if (header.dwFlags & WHDR_PREPARED) waveInUnprepareHeader(input_, &header, sizeof(WAVEHDR));
      waveInClose(input_);
      input_ = nullptr;
    }
    if (ready_) CloseHandle(std::exchange(ready_, nullptr));
  }

  HWAVEIN input_ = nullptr;
  HANDLE ready_ = nullptr;
  std::array<std::array<std::int16_t, 1600>, kBlocks> samples_{};
  std::array<WAVEHDR, kBlocks> headers_{};
  std::size_t next_ = 0, left_ = 0;
  bool stopped_ = false;
};

// feed() for the Windows microphone.
std::string feed_windows(LiveSocket& socket, WaveMicrophone& microphone, bool status,
                         const std::function<bool()>& interrupted) {
  std::vector<float> sound;
  std::string why;
  bool heard = false, stopping = false;
  auto last = std::chrono::steady_clock::now();
  try {
    while (microphone.read(sound)) {
      if (!sound.empty()) {
        last = std::chrono::steady_clock::now();
        if (!std::exchange(heard, true) && status) std::cerr << "listening  Ctrl-C to stop\n";
        if (!socket.send(2, {reinterpret_cast<const char*>(sound.data()), sound.size() * sizeof(float)}))
          return "";  // the runner ended the session, and says why
        // Only a microphone that has just handed over sound is stopped: where the Windows audio engine is stuck,
        // waveInStop never returns.
        if (interrupted() && !std::exchange(stopping, true)) microphone.stop();
      } else if (!stopping &&
                 std::chrono::steady_clock::now() - last > std::chrono::seconds(interrupted() ? 1 : 10)) {
        why = "it gave no sound";
        break;
      }
    }
  } catch (const std::runtime_error& error) {  // unplugged, or the Windows audio service stopped
    why = error.what();
  }
  if (heard) {
    socket.send(1, R"({"type":"input_audio.done"})");  // also when it failed: the words so far are still written
  } else {
    socket.shut();  // nothing was sent, so the runner has nothing to answer
  }
  return why;
}
#endif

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
#if defined(__APPLE__)
  return {{"-f", "avfoundation", "-i", ":" + (mic.empty() ? std::string("default") : mic)}};
#elif defined(_WIN32)
  (void)mic;
  return {};  // recorded by feed_windows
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
      // Ctrl-C in a terminal reaches FFmpeg too. A signal sent to this program alone does not.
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

// A time as subtitles write it, 00:01:02,345.
std::string subtitle_time(double seconds) {
  const auto ms = std::llround(seconds * 1000);
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "%02lld:%02lld:%02lld,%03lld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, ms % 1000);
  return text.data();
}

// The words so far. Those that a turn or a part ends with are printed for good. Those still being heard can change, so
// only a terminal shows them, on one line that the next event writes over.
struct Words {
  bool preview = false;
  std::string heard{};
  std::size_t printed = 0;
  bool shown = false;
  int turns = 0;
  bool names = false;  // the words are printed with their speakers, once those are known
  std::set<std::string> voices;

  // Nemotron 3 Diarization has eight names. It gives a ninth voice one of them, and does not know that it did.
  void count_voice(const std::string& speaker) {
    if (!speaker.empty() && voices.insert(speaker).second && voices.size() == 8)
      std::cerr << "note     8 speakers are the most that can be told apart; any other voice gets one of these names\n";
  }

  // What a diarizer hears: who speaks when, as `run` writes it, and in a terminal also who is speaking now.
  void add_turn(const json& event) {
    if (std::exchange(shown, false)) std::cerr << '\r' << std::string(79, ' ') << '\r' << std::flush;
    const auto times = subtitle_time(event.value("start", 0.0)) + " --> " + subtitle_time(event.value("end", 0.0));
    const auto speaker = event.value("speaker", "");
    count_voice(speaker);
    if (event.value("type", "") == "transcript.text.segment") {
      std::cout << ++turns << '\n' << times << '\n' << speaker << "\n\n" << std::flush;
    } else if (preview) {
      std::cerr << times << "  " << speaker << std::flush;
      shown = true;
    }
  }

  // A finished segment, with its speaker where one is known.
  void add_named(const json& segment) {
    const auto line = vc::speaker_lines(json::array({segment}));
    // What is printed is no longer among the words still being heard. The two may differ in their spaces.
    const auto text = segment.value("text", "");
    const auto letters = std::count_if(text.begin(), text.end(), [](char c) { return c != ' '; });
    for (auto left = letters; printed < heard.size() && left; ++printed) left -= heard[printed] != ' ';
    if (std::exchange(shown, false)) std::cerr << '\r' << std::string(79, ' ') << '\r' << std::flush;
    if (!line.empty()) std::cout << line << '\n' << std::flush;
    count_voice(segment.value("speaker", ""));
    show();
  }

  // The words that are not printed yet.
  void show() {
    auto rest = heard.size() > printed ? heard.substr(printed) : std::string();
    rest.erase(0, rest.find_first_not_of(' '));
    if (rest.empty() || !preview) return;
    std::cerr << end_of_line(rest) << std::flush;
    shown = true;
  }

  void add(const std::string& type, const json& event) {
    if (type == "transcript.text.segment" && names) return add_named(event);
    if (event.contains("speaker")) return add_turn(event);
    if (turns) return;  // the last event repeats the speakers' names
    if (type == "transcript.text.delta") heard += event.value("delta", "");
    else if (type == "transcript.text.snapshot" || type == "transcript.text.done") heard = event.value("text", "");
    else return;
    heard.erase(0, heard.find_first_not_of(' '));
    if (std::exchange(shown, false)) std::cerr << '\r' << std::string(79, ' ') << '\r' << std::flush;
    if (names && type == "transcript.text.done") return;  // all of it came in segments
    // A guess that may still change carries "snapshot"; the text of a finished turn or part does not.
    if (names || type == "transcript.text.delta" || event.contains("snapshot")) return show();
    auto rest = heard.size() > printed ? heard.substr(printed) : std::string();
    rest.erase(0, rest.find_first_not_of(' '));
    if (rest.empty()) return;
    std::cout << rest << '\n' << std::flush;
    printed = heard.size();
  }
};

}  // namespace

void list_microphones() {
  std::vector<Microphone> found;
#ifdef _WIN32
  for (const auto& microphone : wave_microphones()) found.push_back({std::to_string(found.size()), microphone.name});
  constexpr bool numbers = true;
#else
  require_ffmpeg();
  std::string said;
#if defined(__APPLE__)
  said = ffmpeg_says({"-f", "avfoundation", "-list_devices", "true", "-i", ""});
  const auto listed = avfoundation_microphones(said);
  constexpr bool numbers = true;
#else
  auto listed = pulse_microphones(ffmpeg_says({"-sources", "pulse"}));
  if (!listed) listed = alsa_microphones(said = ffmpeg_says({"-sources", "alsa"}));  // no sound server runs
  constexpr bool numbers = false;
#endif
  if (!listed) {
    std::string why;
    for (const auto& line : said_lines(said))
      if (!line.empty()) why = line;
    throw CliError(5, "FFmpeg could not list the microphones: " + why,
                   "set MULTIMODAL_FFMPEG to an FFmpeg that can read the microphone");
  }
  found = *listed;
#endif
  if (found.empty()) throw CliError(5, "no microphone was found", "connect one and run this again");
  std::cout << microphone_list(found, numbers);
}

void listen_to_microphone(const LiveModel& speech, const std::optional<LiveModel>& diarizer, const std::string& mic,
                          const fs::path& log, bool json_events, bool word_times, bool status, bool preview,
                          const std::function<bool()>& interrupted) {
  const auto inputs = microphones(mic);
  if (!inputs.empty()) require_ffmpeg();  // none: Windows records without it
#ifdef _WIN32
  // Opened here rather than by the thread below, so that a microphone that cannot be opened is reported with its hint.
  std::unique_ptr<WaveMicrophone> microphone;
  if (inputs.empty()) microphone = std::make_unique<WaveMicrophone>(wave_device(mic));
#endif
  const auto open = [](LiveSocket& socket, const json& session) {
    std::string message;
    socket.receive(message);  // session.created
    socket.send(1, json{{"type", "session.config"}, {"session", session}}.dump());
  };
  LiveSocket socket(speech.port);
  open(socket, speech.session);
  std::unique_ptr<LiveSocket> turns;
  if (diarizer) {
    turns = std::make_unique<LiveSocket>(diarizer->port);
    open(*turns, diarizer->session);
    socket.share(turns.get());
  }

  std::string broken, failed, hint;
  bool done = false;
  std::atomic<bool> ending{false};
  std::thread feeder([&] {
    try {
#ifdef _WIN32
      broken = microphone ? feed_windows(socket, *microphone, status, interrupted)
                          : feed(socket, inputs, log, status, interrupted);
#else
      broken = feed(socket, inputs, log, status, interrupted);
#endif
    } catch (const std::exception& error) {
      broken = error.what();
      socket.shut();
    }
  });
  Words words{preview};
  words.names = diarizer.has_value();
  const auto print = [&](const json& event) {
    if (json_events) std::cout << event.dump() << '\n' << std::flush;
    else words.add(event.value("type", ""), event);
  };
  // Each model's events come in a thread of their own, and either may complete a segment with its speakers.
  std::mutex printing;
  vc::LiveSpeakers speakers(json_events && word_times);
  const auto print_known = [&] {
    for (const auto& event : speakers.take()) print(event);
  };
  std::thread naming;
  if (diarizer) {
    naming = std::thread([&] {
      std::string message, type;
      while (type != "transcript.text.done" && type != "error" && turns->receive(message)) {
        const auto event = json::parse(message, nullptr, false);
        if (!event.is_object()) continue;
        type = event.value("type", "");
        const std::lock_guard lock(printing);
        speakers.turn(event);
        print_known();
      }
      if (type == "transcript.text.done" || ending) return;
      const std::lock_guard lock(printing);
      std::cerr << "note     the diarization model stopped, so the words go on without speakers\n";
      speakers.lost();
      print_known();
    });
  }
  std::string message;
  while (!done && failed.empty() && std::cout && socket.receive(message)) {
    auto event = json::parse(message, nullptr, false);
    if (!event.is_object()) continue;
    const auto type = event.value("type", "");
    done = type == "transcript.text.done";
    const std::lock_guard lock(printing);
    if (diarizer && (done || type == "transcript.text.segment")) {
      speakers.add(std::move(event));
      print_known();
      continue;
    }
    if (json_events) print(event);
    if (type == "error") {
      const auto error = event.value("error", json::object());
      failed = error.value("message", "the model could not listen");
      hint = error.value("hint", "");
    } else if (!json_events) {
      print(event);
    }
  }
  if (diarizer) {
    if (!done) {
      ending = true;
      turns->shut();
    }
    naming.join();  // the last turns come with the end of the sound
  }
  socket.shut();  // whatever still sends stops
  feeder.join();
#ifdef _WIN32
  // Closing a microphone that stopped answering can wait for ever. The program ends here, and Windows closes it then.
  if (!broken.empty()) static_cast<void>(microphone.release());
#endif
  std::error_code ignored;
  fs::remove(log, ignored);
  if (!failed.empty()) throw CliError(5, failed, hint);
  if (!broken.empty())
    throw CliError(5, "the microphone did not work: " + broken, kChooseMic);
  if (!done && !interrupted() && std::cout)
    throw CliError(5, "the model stopped listening", "run it again with -v to see why");
}

}  // namespace mm
