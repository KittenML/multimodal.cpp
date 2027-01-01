#include "catalog.h"
#include "cli_options.h"
#include "download.h"
#include "iphone.h"
#include "listen.h"
#include "local_weights.h"
#include "request.h"
#include "request_timeout.h"
#include "runner.h"
#include "voices.h"
#include "android.h"
#include "../../server/src/util.h"
#include "vc/words.h"
#include "vc/data_archive.h"

#ifdef MM_HAVE_SERVE
#include "serve.h"
#endif

#ifdef _WIN32
#include <io.h>
#include <process.h>
#include <windows.h>
#include <sddl.h>
#else
#include <dlfcn.h>
#include <poll.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <functional>
#include <future>
#include <optional>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

namespace fs = std::filesystem;

namespace mm {
namespace {

using Clock = std::chrono::steady_clock;
// Set by signal handlers and read by other threads: volatile does not cover that, a lock-free atomic does.
std::atomic<int> stop_requested{0};
static_assert(std::atomic<int>::is_always_lock_free);

void on_interrupt(int) { stop_requested = 1; }
bool interrupted() { return stop_requested != 0; }

// Used by the installers in a short-lived process before downloading the CUDA runtime.
bool check_cuda_runtime() {
  const auto manifest = frontend_prefix() / MM_INSTALL_LIBEXEC_DIR / "multimodal" / "runtime" / "cuda-libraries.txt";
  std::ifstream input(manifest);
  int minimum = 0;
  if (!(input >> minimum) || minimum <= 0) return false;
#ifdef _WIN32
  if (!SetDllDirectoryW(L"")) return false;
#endif
  bool version_checked = false;
  for (std::string name; input >> name;) {
    if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string::npos)
      return false;
#ifdef _WIN32
    const auto library = LoadLibraryA(name.c_str());
    if (!library) return false;
    if (!name.starts_with("cudart64_")) continue;
    const auto get_version = reinterpret_cast<int (*)(int*)>(GetProcAddress(library, "cudaRuntimeGetVersion"));
#else
    const auto library = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library) return false;
    if (!name.starts_with("libcudart.so")) continue;
    const auto get_version = reinterpret_cast<int (*)(int*)>(dlsym(library, "cudaRuntimeGetVersion"));
#endif
    int version = 0;
    if (!get_version || get_version(&version) != 0 || version < minimum) return false;
    version_checked = true;
  }
  return input.eof() && version_checked;
}

constexpr std::string_view help =
    "Usage: multimodal <command> [options]\n\n"
    "  pull  <model[:precision]>               Download model weights\n"
    "  run [--no-ui]                          Open the local Playground (Ctrl+C to stop)\n"
    "  ui                                     The same page, opened by name\n"
    "  run   <model[:precision]> [text|file|-] Run inference\n"
    "  listen <model[:precision]>             Write down what the microphone hears\n"
    "  serve                                  Start the model router\n"
    "  ps                                     Models a running serve holds\n"
    "  stop  <model[:precision]>               Unload a model from serve\n"
    "  list  [--all] [--device iphone]         List cached or available models\n"
    "  show  <model>                           Show model capabilities\n"
    "  rm    <model[:precision]>               Remove cached weights\n"
    "  mcp                                    Tools for an assistant that starts this command\n\n"
    "Run options:\n"
    "  -                   read the text or prompt from standard input\n"
    "  --in role=file      --set key=value    --task name\n"
    "  --device cpu|cuda:N|rocm:N|metal|iphone[:UDID]\n"
    "  --offload auto|none|SIZE\n"
    "  --text-encoder NAME                    (also pull and serve; names in: multimodal show <model>)\n"
    "  --seed N   --steps N   --size WxH      --threads N\n"
    "  --voice NAME        --language CODE    --instructions TEXT    --speed N\n"
    "  --voice NAME                          (also pull: download this voice for Sano)\n"
    "  --lyrics TEXT       --duration SECONDS   (music)\n"
    "  --stream            --play             -o FILE|-          -n IMAGES\n"
    "  --no-ui                                Run without the Playground (API only with no model)\n"
    "  -y, --yes                              (also pull: download without asking)\n"
    "  --extras                               (pull: all the files that only some settings need)\n\n"
    "Listen options (also --set, --language, --device):\n"
    "  --mic NAME          --list-mics\n\n"
    "Serve options (ps and stop take --host and --port):\n"
    "  --host ADDRESS      --port N           --keep-alive 5m\n"
    "  --max-memory 24GB   --models a,b       --no-ui\n"
    "  --allow-origin ORIGIN                  (a web app or extension that may use the models)\n"
    "  --set key=value                        (a setting that models are loaded with, such as lanes=8)\n\n"
    "Output options: --json  -v, --verbose  -q, --quiet\n"
    "Other: -h, --help  --version\n";

// What to type first, with models that this package has.
std::string getting_started(const Catalog& catalog) {
  std::ostringstream text;
  const auto line = [&](const std::string& command, std::string_view what) {
    text << "  multimodal " << std::left << std::setw(38) << command + "  " << what << '\n';
  };
  const auto example = [&](std::string_view kind, std::string_view input, std::string_view what) {
    if (const auto model = first_model(catalog, kind); !model.empty()) line("run " + model + std::string(input), what);
  };
  std::vector<std::string> makes;
  for (const auto& [kind, name] : {std::pair{"speech", "speech"}, {"transcription", "transcripts"}, {"image", "images"},
                                   {"video", "video"}})
    if (!first_model(catalog, kind).empty()) makes.push_back(name);
  text << "multimodal makes ";
  for (std::size_t i = 0; i < makes.size(); ++i)
    text << (i == 0 ? "" : i + 1 == makes.size() ? " and " : ", ") << makes[i];
  text << " on this computer. Start with one of these:\n\n";
  line("run", "open the local Playground");
  example("speech", " \"Hello\" -o hello.wav", "text to speech");
  example("transcription", " hello.wav", "speech to text");
  example("image", " \"A red kite\" -o kite.png", "an image");
  line("serve", "an HTTP API and a web page");
  const auto small = full_package_hint(catalog);
  line("list --all", small.empty() ? "every model" : "every model in this package");
  line("--help", "every command");
  text << "\nA model downloads the first time you use it.\n";
  if (!small.empty()) text << "hint: " << small << '\n';
  return text.str();
}

// A download of this size or more waits for the yes of a person at a shell.
constexpr std::uintmax_t ask_above = 20'000'000'000;

// A yes from the person at the terminal. Ctrl-C ends the program here: the handler that lets a run finish would leave
// the read waiting.
bool confirmed(std::string_view question) {
  std::cerr << question << " [y/N] " << std::flush;
  const auto previous = std::signal(SIGINT, SIG_DFL);
  std::cin.clear();
  std::string answer;
  std::getline(std::cin, answer);
  std::signal(SIGINT, previous);
  return answer == "y" || answer == "Y" || answer == "yes";
}

bool terminal(FILE* file) {
#ifdef _WIN32
  return _isatty(_fileno(file)) != 0;
#else
  return isatty(fileno(file)) != 0;
#endif
}

// Windows consoles start in an old code page, where "Zoë.wav" and "CPU…" come out garbled. The console belongs to the
// shell and keeps its code page after the program, so the one it had comes back at the end.
struct ConsoleText {
#ifdef _WIN32
  static inline std::atomic<UINT> before{0};
  static void restore() { if (const auto page = before.exchange(0)) SetConsoleOutputCP(page); }
  ConsoleText() {
    const auto page = GetConsoleOutputCP();
    if (page == 0 || page == CP_UTF8 || (!terminal(stdout) && !terminal(stderr))) return;
    // Ctrl-C reaches this only when nothing else handles it, just before Windows ends the program.
    SetConsoleCtrlHandler([](DWORD) -> BOOL { restore(); return FALSE; }, TRUE);
    before = page;
    SetConsoleOutputCP(CP_UTF8);
  }
  ~ConsoleText() { std::cout.flush(); restore(); }
#else
  static void restore() {}
#endif
};

// A person typed this command: it leads its terminal's foreground job. Not so in a script, under timeout or make, or
// with &. A container may have a terminal that nobody types into (docker run -t without -i), and Windows cannot tell.
bool typed_at_a_shell() {
#ifdef _WIN32
  return false;
#else
  return getpid() != 1 && getpgrp() == getpid() && tcgetpgrp(STDIN_FILENO) == getpid() && !in_a_container();
#endif
}

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Plays a WAV file with what the system has for it, and returns when it is over.
void play(const fs::path& file) {
#ifdef _WIN32
  const char* system = std::getenv("SystemRoot");
  const std::vector<std::string> player{
      std::string(system ? system : "C:\\Windows") + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "-NoProfile", "-Command",
      "$ErrorActionPreference = 'Stop'; (New-Object Media.SoundPlayer $env:MULTIMODAL_PLAY).PlaySync()"};
#else
  const std::vector<std::string> player{"/bin/sh", "-c",
      "for player in afplay pw-play paplay aplay; do command -v $player && $player \"$MULTIMODAL_PLAY\" && exit 0; done; exit 1"};
#endif
  const auto played = run_tool(player, std::chrono::hours(24), {{"MULTIMODAL_PLAY", utf8(fs::absolute(file))}},
                               [] { return !interrupted(); });
  if (played.code != 0 && !interrupted())
    throw CliError(1, "cannot play " + utf8(file), "check the sound output, or open the file yourself; Linux needs pw-play, paplay or aplay");
}

// Where the last whole sentence ends in text that is still arriving, or 0. A single line break is not an end:
// wrapped text breaks lines in the middle of sentences.
std::size_t sentences_end(std::string_view text) {
  std::size_t end = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const auto rest = text.substr(i);
    if (rest.starts_with("\n\n")) end = i + 2;
    // The full stops of Chinese, Japanese and Hindi, in UTF-8 bytes: MSVC would re-encode \u escapes.
    for (const std::string_view stop : {"\xe3\x80\x82", "\xef\xbc\x81", "\xef\xbc\x9f", "\xe0\xa5\xa4"})
      if (rest.starts_with(stop)) end = i + stop.size();
    if (rest[0] != '.' && rest[0] != '!' && rest[0] != '?') continue;
    auto after = i + 1;
    while (after < text.size() && std::string_view("\"')]").find(text[after]) != std::string_view::npos) ++after;
    if (after < text.size() && std::string_view(" \t\r\n").find(text[after]) != std::string_view::npos) end = after + 1;
  }
  return end;
}

// Adds what has arrived on standard input, waiting for it. False at the end of the input or on Ctrl-C.
bool read_more(std::string& text) {
  char buffer[4096];
#ifdef _WIN32
  const auto input = GetStdHandle(STD_INPUT_HANDLE);
  DWORD arrived = 0;
  // A blocked read never checks the interrupt flag, so a pipe is read only once it has something or has closed.
  while (GetFileType(input) == FILE_TYPE_PIPE && PeekNamedPipe(input, nullptr, 0, nullptr, &arrived, nullptr) && !arrived) {
    if (interrupted()) return false;
    Sleep(20);
  }
  const auto count = _read(0, buffer, sizeof buffer);
#else
  pollfd input{0, POLLIN, 0};
  while (poll(&input, 1, 100) <= 0)
    if (interrupted()) return false;
  const auto count = read(0, buffer, sizeof buffer);
#endif
  if (count <= 0) return false;
  text.append(buffer, static_cast<std::size_t>(count));
  return true;
}

// The whole sentences that have arrived, at the end of the input what is left; empty when there is no more.
std::string next_sentences(std::string& waiting) {
  for (;;) {
    if (const auto end = sentences_end(waiting)) {
      auto said = waiting.substr(0, end);
      waiting.erase(0, end);
      return said;
    }
    // Text with no sentence end, such as a log, is still spoken before it outgrows one request: up to the last
    // space, or in scripts without spaces up to the last character, which may not have arrived whole.
    if (waiting.size() > 4096) {
      auto cut = waiting.find_last_of(" \t\r\n") + 1;  // 0 when there is none
      if (cut == 0) {
        cut = waiting.size() - 1;
        while (cut > 0 && (static_cast<unsigned char>(waiting[cut]) & 0xC0) == 0x80) --cut;
      }
      auto said = waiting.substr(0, cut);
      waiting.erase(0, cut);
      return said;
    }
    if (!read_more(waiting)) return std::exchange(waiting, {});
  }
}

void stage(const std::string& name, const std::string& detail, double seconds) {
  std::ostringstream line;
  line << std::left << std::setw(9) << name << (name.size() >= 9 ? " " : "") << std::setw(51) << detail
       << std::right << std::fixed << std::setprecision(2) << std::setw(8) << seconds << " s";
  std::cerr << line.str() << '\n';
}

void diagnostic(const std::string& message, const std::string& hint, const fs::path& log = {}) {
  const auto one_line = [](std::string value) {
    for (char& c : value) if (static_cast<unsigned char>(c) < 32) c = ' ';
    return value;
  };
  std::cerr << "error: " << one_line(message) << '\n';
  if (!hint.empty()) std::cerr << "hint: " << one_line(hint) << '\n';
  if (!log.empty()) print_runner_tail(log, std::cerr);
}

fs::path catalog_dir() {
  if (const char* directory = std::getenv("MULTIMODAL_CATALOG_DIR"); directory && *directory) return utf8_path(directory);
  const auto installed = frontend_prefix() / MM_CATALOG_INSTALL_PATH;
  if (fs::is_directory(installed)) return installed;
  return utf8_path(MM_CATALOG_SOURCE_PATH);
}

std::pair<std::string, std::string> parse_model(const std::string& value) {
  const auto colon = value.find(':');
  if (colon == std::string::npos) return {value, {}};
  if (colon == 0 || colon + 1 == value.size() || value.find(':', colon + 1) != std::string::npos) {
    throw CliError(1, "invalid model selector '" + value + "'", "use model[:precision]");
  }
  return {value.substr(0, colon), value.substr(colon + 1)};
}

fs::path write_config(const fs::path& home, const std::string& key, const json& config) {
  const auto started = std::chrono::system_clock::now().time_since_epoch().count();
#ifdef _WIN32
  const int pid = _getpid();
#else
  const auto pid = getpid();
#endif
  const auto dir = home / "runners";
  fs::create_directories(dir);
  const auto path = dir / (key + "-" + std::to_string(started) + "-" + std::to_string(pid) + ".json");
  std::ofstream file(path);
  file << config.dump(2) << '\n';
  file.close();
  if (!file) throw CliError(4, "could not write runner config " + path.string(), "check space and permissions in MULTIMODAL_HOME");
  return path;
}

// A runner config can contain a user-selected local path. Keep it private until its runner exits.
struct PrivateConfigDir {
  fs::path path;
  ~PrivateConfigDir() { if (!path.empty()) { std::error_code ignored; fs::remove_all(path, ignored); } }
};

fs::path private_config_dir() {
  const auto base = fs::absolute(fs::temp_directory_path() / "multimodal-whisper");
#ifdef _WIN32
  HANDLE token = nullptr;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
    throw CliError(4, "could not identify the current user", "check temporary directory permissions");
  DWORD bytes = 0;
  GetTokenInformation(token, TokenUser, nullptr, 0, &bytes);
  std::vector<unsigned char> user(bytes);
  if (!bytes || !GetTokenInformation(token, TokenUser, user.data(), bytes, &bytes)) {
    CloseHandle(token);
    throw CliError(4, "could not identify the current user", "check temporary directory permissions");
  }
  CloseHandle(token);
  LPWSTR sid = nullptr;
  if (!ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(user.data())->User.Sid, &sid))
    throw CliError(4, "could not identify the current user", "check temporary directory permissions");
  const std::wstring acl = std::wstring(L"D:P(A;OICI;FA;;;") + sid + L")";
  LocalFree(sid);
  PSECURITY_DESCRIPTOR descriptor = nullptr;
  if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(acl.c_str(), SDDL_REVISION_1, &descriptor, nullptr))
    throw CliError(4, "could not create a private runner directory", "check temporary directory permissions");
  SECURITY_ATTRIBUTES attributes{sizeof(attributes), descriptor, FALSE};
  std::random_device random;
  fs::path result;
  for (int attempt = 0; attempt != 16; ++attempt) {
    const auto candidate = base.wstring() + L".tmp-" + std::to_wstring(random()) + L"-" + std::to_wstring(random());
    if (CreateDirectoryW(candidate.c_str(), &attributes)) { result = candidate; break; }
    if (GetLastError() != ERROR_ALREADY_EXISTS) break;
  }
  LocalFree(descriptor);
  return result;
#else
  return vc::data_archive_detail::make_staging_dir(base);
#endif
}

json run_report(const Model& model, const Precision& precision, const Device& device,
                const json& timings, json output_path) {
  json report = {{"model", model.id}, {"precision", precision.tag}, {"device", device.name},
          {"backend", device.backend}, {"timings", timings}, {"output_path", std::move(output_path)},
          {"warnings", json::array()}};
  if (!precision.voice.empty()) report["voice"] = precision.voice;
  return report;
}

void render_catalog(const Catalog& catalog, const fs::path& home, const fs::path& files_dir, const CliOptions& options,
                    const std::optional<std::vector<std::string>>& phone = std::nullopt) {
  std::vector<std::string> pulled;
  json models = json::array();
  const auto on_phone = phone ? std::set<std::string>(phone->begin(), phone->end()) : std::set<std::string>{};
  const auto cached = [&](const Model& model, const Precision& precision) {
    return phone ? phone_precision_cached(precision, on_phone) : mm::pulled(home, files_dir, model, precision);
  };
  for (const auto* model : catalog.all()) {
    json installed = json::array();
    for (const auto& [tag, precision] : model->precisions) {
      if (!cached(*model, precision)) continue;
      if (options.json) installed.push_back(tag);
      else pulled.push_back(model->id + ":" + tag);
    }
    if (options.json && (options.all || !installed.empty())) {
      models.push_back({{"id", model->id}, {"name", model->name}, {"kind", model->kind},
                        {"pulled", std::move(installed)}, {"source", model->source}});
    }
  }
  // options.device names the iPhone here, or nothing: list takes no other device.
  const auto runnable = [&](const Model& model, const Precision& precision) {
    return runs_here(model, precision, options.device);
  };
  if (options.json) std::cout << json{{"models", std::move(models)}}.dump() << '\n';
  else std::cout << render_list(catalog, pulled, options.all, runnable);
}

// The iPhone runner has no ffmpeg: compressed audio is decoded and encoded by this computer's ffmpeg.
bool compressed_audio(const fs::path& path) {
  auto extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return std::tolower(c); });
  return !extension.empty() && extension != ".wav" && extension != ".txt" && extension != ".json" &&
         extension != ".png" && extension != ".jpg" && extension != ".jpeg" && extension != ".webp";
}

void run_ffmpeg(const std::vector<std::string>& args, const std::string& what) {
  std::vector<std::string> command{runner_ffmpeg_path().string(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"};
  command.insert(command.end(), args.begin(), args.end());
  const auto result = run_tool(command, std::chrono::seconds(600));
  if (result.code != 0) throw CliError(5, "ffmpeg could not " + what + ": " + result.output, "check the file");
}

// Scratch files of one iPhone run (decoded inputs, raw PCM, the encoder log), removed when the run ends either way.
struct PhoneScratch {
  std::vector<fs::path> paths;
  PhoneScratch() = default;
  PhoneScratch(const PhoneScratch&) = delete;
  PhoneScratch& operator=(const PhoneScratch&) = delete;
  ~PhoneScratch() {
    for (const auto& path : paths) {
      std::error_code ignored;
      fs::remove(path, ignored);
    }
  }
};

fs::path phone_scratch(const fs::path& home, const std::string& name) {
  const auto dir = home / "iphone" / "io";
  fs::create_directories(dir);
  return dir / (std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + name);
}

// --voice with the name of a saved voice stands for its recording and words.
CliOptions with_saved_voice(const Model& model, CliOptions options) {
  const auto fields = voice_fields(model);
  const auto voice = std::find_if(options.params.begin(), options.params.end(),
                                  [](const auto& param) { return param.flag == "--voice"; });
  const auto copied = std::any_of(options.inputs.begin(), options.inputs.end(),
                                  [&](const auto& input) { return input.name == fields.audio; });
  if (fields.audio.empty() || voice == options.params.end() || built_in_voice(model, voice->value)) return options;
  const auto saved = saved_voice(voice->value);
  if (!saved) {
    if (model.params.contains("voice")) return options;
    std::string names;
    for (const auto& name : saved_voices()) names += (names.empty() ? "" : ", ") + name;
    throw CliError(1, "no saved voice '" + voice->value + "'",
                   names.empty() ? "save a recording as NAME.wav, and its words as NAME.txt, in " + voices_dir().string()
                                 : "saved voices: " + names);
  }
  options.params.erase(voice);
  if (copied) return options;  // the recording of this command comes first
  const auto path = saved->audio.u8string();
  options.inputs.push_back({fields.audio, std::string(path.begin(), path.end()), "--in"});
  const auto given = [&](const std::string& name) {
    const auto named = [&](const auto& option) { return option.name == name; };
    return name.empty() || std::any_of(options.params.begin(), options.params.end(), named) ||
           std::any_of(options.inputs.begin(), options.inputs.end(), named);
  };
  if (given(fields.words) || (!fields.words_input.empty() && given(fields.words_input))) return options;
  if (!saved->words.empty()) {
    options.params.push_back({fields.words, saved->words, "--set"});
  } else if (!given(fields.sound_only)) {
    options.params.push_back({fields.sound_only, "true", "--set"});
  }
  return options;
}

// A transcript of a part of a file, with its times on the whole file's clock, as NeMo's diarizer gives them. A
// transcript that is only text has no times.
std::string later(const std::string& transcript, const std::string& format, double seconds) {
  if (format == "json" || format == "verbose_json") {
    auto answer = json::parse(transcript, nullptr, false);
    if (!answer.is_object()) return transcript;
    for (const char* list : {"segments", "words"}) {
      if (!answer.contains(list)) continue;
      for (auto& item : answer[list])
        for (const char* edge : {"start", "end"})
          if (item.contains(edge)) item[edge] = std::round((item[edge].get<double>() + seconds) * 1000) / 1000;
    }
    return answer.dump(-1, ' ', false, json::error_handler_t::replace);
  }
  if (format != "srt" && format != "vtt" && format != "rttm") return transcript;
  std::istringstream lines(transcript);
  std::string moved, line;
  while (std::getline(lines, line)) {
    int from[4], to[4], read = 0;
    char point;
    if (format == "rttm") {  // SPEAKER name channel start duration ...
      std::istringstream fields(line);
      std::string type, name, channel, rest;
      double start;
      if (fields >> type >> name >> channel >> start && std::getline(fields, rest)) {
        char stamp[32];
        std::snprintf(stamp, sizeof(stamp), "%.3f", start + seconds);
        line = type + ' ' + name + ' ' + channel + ' ' + stamp + rest;
      }
    } else if (std::sscanf(line.c_str(), "%d:%d:%d%c%d --> %d:%d:%d%*c%d%n", &from[0], &from[1], &from[2], &point,
                           &from[3], &to[0], &to[1], &to[2], &to[3], &read) == 9 &&
               read == static_cast<int>(line.size())) {
      const auto stamp = [&](const int (&t)[4]) {
        const long long ms = (t[0] * 3600LL + t[1] * 60 + t[2]) * 1000 + t[3] + std::llround(seconds * 1000);
        char out[32];
        std::snprintf(out, sizeof(out), "%02lld:%02lld:%02lld%c%03lld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60,
                      point, ms % 1000);
        return std::string(out);
      };
      line = stamp(from) + " --> " + stamp(to);
    }
    moved += line + '\n';
  }
  return moved;
}

int run_model(const Catalog& catalog, const CliOptions& options, const fs::path& home, const fs::path& files_dir,
              RunnerHandle* kept = nullptr);

// `--set diarizer=` without a `multimodal serve`: asks the diarization model who spoke when, and puts its turns in place
// of its name, for the speech model's runner. Returns 0, or the exit code of a diarization run that failed.
int add_speaker_turns(const Catalog& catalog, const CliOptions& options, const fs::path& home, const fs::path& files_dir,
                      bool word_times, json& params) {
  const auto asked = params.find("diarizer");
  if (asked == params.end() || !asked->is_string()) return 0;
  PhoneScratch scratch;
  const auto answer = scratch.paths.emplace_back(
      fs::temp_directory_path() /
      ("multimodal-turns-" + std::to_string(Clock::now().time_since_epoch().count()) + ".verbose_json"));
  CliOptions turns = options;
  turns.model = asked->get<std::string>();
  turns.output = utf8(answer);
  turns.params.clear();
  // pyannote's one-speaker-at-a-time turns are the ones its publisher gives for matching words to speakers.
  if (const auto name = parse_model(turns.model).first; catalog.find(name) && catalog.find(name)->params.count("exclusive"))
    turns.params.push_back({"exclusive", "true", "--set"});
  turns.more.clear();
  turns.task.clear();
  turns.offload.clear();
  turns.listed_offset = 0;  // the speech model gets the same part, so its turns stay on the part's clock
  turns.stream = turns.json = turns.play = false;
  turns.quiet = true;
  const auto started = Clock::now();
  int code = 0;
  {
    // run_model prints where it wrote, which is no result of this command.
    std::ostringstream path_line;
    struct Restore {
      std::streambuf* out;
      ~Restore() { std::cout.rdbuf(out); }
    } const restore{std::cout.rdbuf(path_line.rdbuf())};
    try {
      code = run_model(catalog, turns, home, files_dir);
    } catch (const RunnerError& error) {  // as a failed recording, so that the other recordings still run
      if (interrupted()) throw;           // Ctrl-C while it loaded
      diagnostic(error.what(), error.hint, error.log_path);
      return 4;
    }
  }
  if (code != 0) return code;
  std::ifstream file(answer);
  const auto body = json::parse(file, nullptr, false);
  if (!body.is_object() || !body.contains("segments"))
    throw CliError(5, turns.model + " gave no speaker turns", "run it alone on the recording to see why");
  json found = json::array();
  std::set<std::string> speakers;
  for (const auto& segment : body["segments"]) {
    found.push_back({{"speaker", segment.value("speaker", "")},
                     {"start", segment.value("start", 0.0)},
                     {"end", segment.value("end", 0.0)}});
    speakers.insert(segment.value("speaker", ""));
  }
  if (!options.json && !options.quiet)
    stage("speakers", turns.model + "  " + std::to_string(speakers.size()) + " found", elapsed(started));
  params["diarizer"] = {{"words", word_times}, {"turns", std::move(found)}};
  return 0;
}

// `kept` holds the started model between runs of the same command.
int run_model(const Catalog& catalog, const CliOptions& options, const fs::path& home, const fs::path& files_dir,
              RunnerHandle* kept) {
  auto [id, tag] = parse_model(options.model);
  const bool explicit_precision = !tag.empty();
  if (tag.empty()) tag = catalog.alias_precision(id);
  const Model* model = catalog.find(id);
  if (!model) throw CliError(2, "no model named '" + id + "'", model_hint(catalog, id));
  CliOptions request_options = options;
  std::optional<std::string> local_weights;
  for (auto it = request_options.params.begin(); it != request_options.params.end();) {
    if (it->name != "weights") { ++it; continue; }
    // An assistant may choose how a model works, not which file on this computer it loads. Checked here, after the
    // setting is parsed, so no spelling of the key gets past it.
    if (std::getenv("MULTIMODAL_MCP_CALL"))
      throw CliError(1, "an assistant cannot set weights", "the user can use multimodal run --set weights=FILE");
    if (options.command != "run" || !model->accepts_local_weights())
      throw CliError(1, "--set weights is only supported by multimodal run for whisper-turbo and kokoro",
                     "see local weights in multimodal show whisper-turbo or multimodal show kokoro");
    if (local_weights) throw CliError(1, "--set weights was given more than once", "give one local weights file");
    local_weights = it->value;
    it = request_options.params.erase(it);
  }
  const bool listening = options.command == "listen";
  if (const auto live = model->features.value("live_microphone", ""); listening && live != "now" && live != "partial")
    throw CliError(1, model->id + " cannot write down a microphone",
                   std::string("use a model such as ") + (catalog.find("whisper-turbo") || !catalog.find("kitten-asr-tiny")
                                                              ? "whisper-turbo" : "kitten-asr-tiny"));
  if (options.command == "show") {
    if (options.json) std::cout << model->manifest.dump() << '\n';
    else std::cout << render_show(*model);
    return 0;
  }
  // Only one precision of a model may copy a voice: a run with a recording, and no precision, takes that one.
  const auto voiced = options.command == "run" ? with_saved_voice(*model, request_options) : request_options;
  const auto copied = voice_fields(*model);
  const auto recording = std::ranges::find(voiced.inputs, copied.audio, &Assignment::name);
  const bool copies = !copied.audio.empty() && recording != voiced.inputs.end();
  if (copies && tag.empty()) tag = copying_precision(*model);
  const auto voice = std::ranges::find(voiced.params, "voice", &Assignment::name);
  const auto wanted_voice = model->manifest.contains("voice_catalog") && voice != voiced.params.end() ? voice->value : "";
  auto requested_device = options.device;
  auto device = select_device(requested_device, model, tag, options.text_encoder, false, options.command == "run" || listening);
  if (!wanted_voice.empty() && requested_device.empty() && device.backend != "cpu") {
    const auto found = model->precisions.find(tag.empty() ? default_precision(*model, device.backend) : std::string(tag));
    if (found != model->precisions.end()) {
      if (const auto* pack = select_voice_pack(*model, found->second, wanted_voice);
          pack && !pack->voice.empty() && std::ranges::find(pack->backends, device.backend) == pack->backends.end() &&
          std::ranges::find(pack->backends, "cpu") != pack->backends.end()) {
        requested_device = "cpu";
        device = select_device(requested_device, model, tag, options.text_encoder);
      }
    }
  }
  // A `multimodal serve` on this computer keeps models loaded between commands, so `run` sends its work there.
  // --verbose shows this command's own model log, and a phone takes its model from the command that started it.
  const bool started_before = kept && kept->port != 0;
  std::optional<int> server;
  std::string alone;  // why a server on this computer does not take it
#ifdef MM_HAVE_SERVE
  if (options.command == "run" && !local_weights && !started_before && !options.verbose && device.phone.empty()) {
    if (requested_device.empty()) {
      const auto served = select_device("", model, tag, options.text_encoder, true);
      if ((server = local_server(options, home, *model, tag, served, alone))) device = served;
    }
    if (!server) server = local_server(options, home, *model, tag, device, alone);
  }
#endif
  // rm names what was published as the default, not what this card would be given. A given file has its own precision.
  device.keep_default = options.command == "rm" || local_weights || (!options.offload.empty() && options.offload != "none");
  // rm with an explicit precision removes it whichever device it was pulled for.
  const auto cached = options.command == "rm" && !tag.empty() ? model->precisions.find(std::string(tag))
                                                              : model->precisions.end();
  std::string picked;  // why it is not the model's default precision
  const bool runs = (options.command == "run" || listening) && !local_weights;
  const auto& listed = cached != model->precisions.end() ? cached->second
                     : runs ? precision_to_run(*model, tag, device, options.text_encoder, id, &picked)
                            : select_precision(*model, tag, device, id, &picked);
  const auto& chosen = select_text_encoder(*model, listed, options.command == "rm" ? "" : options.text_encoder);
  const auto* pack = select_voice_pack(*model, chosen, wanted_voice);
  if (!pack) throw CliError(1, voice_blocker(*model, wanted_voice), "see voices in multimodal show " + model->id);
  if (!pack->voice.empty() && std::ranges::find(pack->backends, device.backend) == pack->backends.end())
    throw CliError(2, "voice '" + pack->voice + "' is unavailable on " + device.name,
                   "see supported devices in multimodal show " + model->id);
  const auto* selected = options.command == "rm" ? pack : with_backend_files(*pack, device.backend);
  if (!selected) throw CliError(2, "no artifact set for " + device.name, "see: multimodal show " + model->id);
  const auto& precision = options.command == "rm" ? *selected : installed_form(home, *model, *selected, device.backend);
  if (!check_offload(*model, precision, device, options.offload, id) && options.offload == "auto" && !options.json && !options.quiet)
    std::cerr << "note     " << id << " does not support --offload\n";
  const auto label = model->id + ":" + precision.tag + (precision.voice.empty() ? "" : " --voice " + precision.voice);
  const auto key = model->id + "--" + precision.tag + (precision.voice.empty() ? "" : "-voice-" + precision.voice);
  const bool show_stages = !options.json && !options.quiet;
  const bool progress = show_stages && terminal(stderr);
  const auto started = Clock::now();
  json timings = {{"pull", 0.0}, {"load", nullptr}, {"first_output", nullptr}, {"total", 0.0}};
  if (options.command == "rm") {
    std::size_t removed = 0;
    if (!device.phone.empty()) {
      const auto listed = iphone::phone_files(device.phone, home);
      const std::set<std::string> on_phone(listed.begin(), listed.end());
      const auto unshared = unshared_phone_files(catalog, *model, precision, on_phone);
      if (!unshared.empty()) removed = iphone::remove_files(device.phone, home, unshared);
    } else {
      DownloadOptions waiting;
      waiting.progress = progress;
      waiting.interrupted = interrupted;
      removed = remove_weights(home, files_dir, *model, precision, waiting);
    }
    if (options.json) {
      auto result = run_report(*model, precision, device, timings, nullptr);
      result["removed_files"] = removed;
      result["timings"]["total"] = elapsed(started);
      std::cout << result.dump() << '\n';
    } else {
      std::cout << (removed ? "removed " : "no unshared files cached for ") << label << '\n';
    }
    return 0;
  }

  check_architecture(*model, precision, device, id, options.command != "pull");
  if (options.command == "pull" && device.phone.empty()) {
    if (const auto fix = driver_fix(device.backend); !fix.empty())
      std::cerr << "warning: the " << (device.backend == "cuda" ? "NVIDIA" : "AMD")
                << " GPU here has no working driver. To run the model, " << fix << '\n';
  }
  fs::path weights_path;
  if (local_weights) {
    const std::string weights = model->id == "kokoro" ? "local Kokoro weights" : "local Whisper weights";
    if (!device.phone.empty()) throw CliError(1, weights + " cannot be used on a phone", "choose a local device");
    std::error_code error;
    weights_path = fs::absolute(utf8_path(*local_weights), error);
    std::ifstream file;
    if (!local_weights->empty() && !error && fs::is_regular_file(weights_path, error) && !error)
      file.open(weights_path, std::ios::binary);
    if (!file.is_open())
      throw CliError(1, "cannot read " + weights + " '" + *local_weights + "'", "provide a readable regular file");
    const bool kokoro = model->id == "kokoro";
    const auto metadata = local_metadata(file, kokoro ? "kokoro_tts" : "whisper");
    // Leave unfamiliar converter names to the runner.
    if (metadata.other_architecture == (kokoro ? "whisper" : "kokoro_tts"))
      throw CliError(1, kokoro ? "these weights are for Whisper" : "these weights are for Kokoro",
                     kokoro ? "choose a Kokoro GGUF" : "choose a Whisper Turbo GGUF");
    if (explicit_precision) {
      const auto& declared = metadata.precision;
      if (!declared.empty() && declared != precision.tag && !(declared == "f32" && precision.tag == "f32-multilingual"))
        throw CliError(1, weights + " declare " + declared + ", but you selected " + precision.tag,
                       "use " + model->id + ":" + declared + " or provide a " + precision.tag + " file");
    }
  }
  if (show_stages && !device.cpu_reason.empty()) std::cerr << "note     " << label << " runs on the CPU: " << device.cpu_reason << '\n';
  if (!server && !alone.empty() && show_stages)
    std::cerr << "note     " << alone << ", so this run loads the model itself\n";
  const auto address = server ? "127.0.0.1:" + std::to_string(*server) : std::string();
  PhoneScratch scratch;
  json params = json::object();
  json inputs = json::object();
  json offload;
  std::string prompt, task, output = options.output;
  bool live = false;  // --play of piped text
  if (options.command == "run") {
    params = parse_params(*model, voiced.params);
    use_listed_voice(*model, params, &precision);
    prompt = prepare_inputs(*model, voiced, inputs, &live);
    task = resolve_task(*model, options, inputs);
    offload = offload_value(options.offload);
    if (params.contains("diarizer") && options.stream)
      throw CliError(1, "speaker labels need the whole recording", "leave out --stream");
    if (auto error = validate_request(*model, params, inputs, task, &precision, device.backend); !error.empty()) {
      const auto name = error.rfind(model->id);
      if (name != std::string::npos && id != model->id) error.replace(name, model->id.size(), id);
      if (error.starts_with("unknown voice '"))
        throw CliError(1, error, "see voices in multimodal show " + model->id);
      if (const auto other = error.find(". The "); other != std::string::npos && error.ends_with(" precision has it"))
        throw CliError(1, error.substr(0, other), "use " + model->id + ":" +
                       error.substr(other + 6, error.find(' ', other + 6) - other - 6));
      if (const auto listed = error.find(". Closest of "); listed != std::string::npos)
        throw CliError(1, error.substr(0, listed), "closest " + error.substr(listed + 10) + "; multimodal show " +
                       model->id + " lists all");
      if (const auto values = error.find(". Valid values: "); values != std::string::npos)
        throw CliError(1, error.substr(0, values), "use one of: " + error.substr(values + 16));
      const auto hint = error.starts_with("input '") || error.starts_with("missing input '") ||
                        error.starts_with("invalid number of files for input '")
          ? inputs_hint(*model) : params_hint(*model);
      throw CliError(1, error, hint);
    }
    // Only a definite answer from the exact fresh local runner can refuse an edit. An attached or already running
    // runner, a phone, and old/custom runners with no recognized answer keep their existing request path.
    if ((model->id == "ltx-2.5-distilled" || model->id == "ltx-2.5-dev") && task == "retake" && !server && !started_before && device.phone.empty()) {
      bool unsupported = false;
      try {
        RunOptions probe;
        probe.backend = device.backend;
        probe.cancelled = interrupted;
        const auto model_files = needs_conversion(*model, precision) ? converted_dir(home, *model, precision) : files_dir;
        const auto config = runner_config(*model, precision, device.backend, model_files);
        if (config.at("models").at(0).value("backend", "") == "edge-ltx") {
          probe.environment = runner_environment(precision, device.backend, model_files);
          probe.environment["ED_BACKEND"] = device.backend == "rocm" ? "ROCm" + std::to_string(device.index) : device.backend;
          const auto answer = probe_runner(precision.runner, probe, std::chrono::seconds(2));
          if (answer.code == 0) {
            const auto capability = json::parse(answer.output, nullptr, false);
            unsupported = capability.is_object() && capability.value("schema", "") == "multimodal.edge-ltx-retake.v1" &&
                          capability.contains("supported") && capability["supported"].is_boolean() && !capability["supported"].get<bool>();
          }
        }
      } catch (const std::exception&) { /* An unavailable or unrecognized probe is not a negative answer. */ }
      if (unsupported) throw CliError(1, "this build of the video engine cannot edit videos", "use a runner that supports LTX video editing");
    }
    if (model->kind == "transcription" && inputs.empty()) {
      throw CliError(1, model->id + " needs an audio input", "pass an audio file after the model name");
    }
    if (model->kind == "speech") {
      if (const auto text = inputs.find("text"); text != inputs.end()) {
        try {
          prompt = read_input_file(text->get<std::string>());
        } catch (const std::exception& error) {
          throw CliError(1, error.what(), "pass a readable text file after the model name");
        }
        inputs.erase(text);
      }
      if (!live && prompt.find_first_not_of(" \t\r\n\f\v") == std::string::npos)
        throw CliError(1, model->id + " needs text to speak", "pass nonblank text or a text file after the model name");
      // Otherwise the model is downloaded and loaded first, and the request then fails as invalid JSON.
      try {
        static_cast<void>(json(prompt).dump());
      } catch (const json::exception&) {
        throw CliError(1, model->id + " needs UTF-8 text", "save or convert the text as UTF-8");
      }
      if (copies && inputs.contains(copied.audio)) {
        std::string wav, words = params.value(copied.words, "");
        try {
          wav = read_input_file(inputs.at(copied.audio).get<std::string>());
          if (inputs.contains(copied.words_input)) words = read_input_file(inputs.at(copied.words_input).get<std::string>());
        } catch (const std::exception& error) {
          throw CliError(1, error.what(), "see its inputs with: multimodal show " + model->id);
        }
        if (const auto problem = recording_problem(*model, precision, wav, words.find_first_not_of(" \t\r\n") != words.npos))
          throw CliError(1, problem->error, problem->hint);
      }
    }
    if (options.json && options.output == "-" && model->kind != "transcription") {
      throw CliError(1, "binary stdout cannot be combined with --json", "pass -o FILE to save the output");
    }
    if (output == "-" && model->kind != "transcription" && terminal(stdout)) {
      throw CliError(1, "refusing to write binary output to a terminal", "redirect stdout or use -o FILE");
    }
    const bool upscaling = model->route == "/v1/images/upscale";
    std::string source;  // the picture or video an upscaler reads
    if (upscaling && inputs.contains("image")) source = inputs.at("image").get<std::string>();
    if (upscaling && output.empty() && !source.empty()) output = upscaled_name(source);
    std::string format;
    try {
        format = output_format(*model, precision, upscaling ? output : options.output, options.stream, params);
    } catch (const std::exception& ex) {
      throw CliError(1, ex.what(), "see: multimodal show " + model->id);
    }
    if (upscaling && output != "-" && video_input(source) != (format == "mp4"))
      throw CliError(1, video_input(source) ? "a video is upscaled to a .mp4 file" : "a picture is not saved as .mp4",
                     video_input(source) ? "use -o with a name that ends in .mp4" : "use -o with .png, .jpg, .webp, .bmp or .tiff");
    if (output.empty() && model->kind != "transcription") output = model->id + "." + format;
    if (options.count > 1 && upscaling)
      throw CliError(1, "-n makes several images, and " + model->id + " upscales one", "leave out -n");
    if (options.count > 1 && model->kind != "image")
      throw CliError(1, "-n makes several images, and " + model->id + " is not an image model", "leave out -n");
    if (options.count > 1 && output == "-")
      throw CliError(1, "several images cannot go to standard output", "pass -o FILE, and each image gets a number");
    if (options.play && (model->kind != "speech" || format != "wav" || output == "-"))
      throw CliError(1, "--play needs speech in a .wav file", "leave out --stream, and use -o with a name that ends in .wav");
    // Several recordings only: "-o subtitles/.srt" names a folder to fill. Made here, after the request was checked.
    if (const auto folder = utf8_path(output).parent_path(); kept && !folder.empty()) {
      std::error_code error;
      fs::create_directories(folder, error);
      if (error)
        throw CliError(1, "could not make the folder '" + utf8(folder) + "' (" + error.message() + ")",
                       "choose a writable path with -o");
    }
    try {
      for (int index = 0; index < options.count; ++index) probe_output(numbered_output(output, index));
    } catch (const std::exception& ex) {
      throw CliError(1, ex.what(), "choose a writable path with -o");
    }
    const bool compressed_speech = model->kind == "speech" && format != "pcm" && format != "wav";
    bool compressed_input = false;
    if (model->kind == "transcription") {
      std::uintmax_t recorded = 0;
      for (const auto& [role, files] : inputs.items()) {
        for (const auto& file : files.is_array() ? files : json::array({files})) {
          if (!file.is_string()) continue;
          std::error_code unreadable;  // said below, with the reason
          const auto size = fs::file_size(utf8_path(file.get<std::string>()), unreadable);
          if (!unreadable) recorded += size;
          const auto extension = utf8_path(file.get<std::string>()).extension().string();
          compressed_input |= extension != ".wav" && extension != ".WAV";
        }
      }
      if (recorded > max_recording_mb << 20) {
        throw CliError(1, "one run takes recordings of up to " + format_size(max_recording_mb << 20) + ", and this is " + format_size(recorded),
                       "convert it to MP3, which is about ten times smaller than a WAV file");
      }
    }
    if (compressed_speech || compressed_input) {
      const auto ffmpeg = runner_ffmpeg_path();
      if (!ffmpeg_available(ffmpeg)) {
        throw CliError(5, "ffmpeg was not found at " + ffmpeg.string(),
                       "install FFmpeg or set MULTIMODAL_FFMPEG to an executable path");
      }
    }
    if (!device.phone.empty()) {
      std::vector<std::pair<std::string, json*>> files;
      for (auto& [role, value] : inputs.items()) {
        if (!value.is_array()) files.emplace_back(role, &value);
        for (size_t i = 0; value.is_array() && i < value.size(); ++i) {
          files.emplace_back(role + "-" + std::to_string(i + 1), &value[i]);
        }
      }
      for (auto& [name, entry] : files) {
        auto& file = *entry;
        if (!file.is_string() || !compressed_audio(utf8_path(file.get<std::string>()))) continue;
        const auto wav = scratch.paths.emplace_back(phone_scratch(home, name + ".wav"));
        // Speech recognition runs at 16 kHz: decoding at that rate keeps long recordings within the phone's body limit.
        std::vector<std::string> decode{"-i", file.get<std::string>(), "-ac", "1"};
        if (model->kind == "transcription") decode.insert(decode.end(), {"-ar", "16000"});
        decode.insert(decode.end(), {"-c:a", "pcm_s16le", wav.string()});
        run_ffmpeg(decode, "decode " + file.get<std::string>());
        file = wav.string();
      }
    }
    const bool explicit_size = params.contains("size");
    const bool explicit_axes = params.contains("width") || params.contains("height");
    // An area without a size leaves the sides to the model, as over HTTP: an edit keeps its reference's shape.
    const bool explicit_area = params.contains("output_resolution");
    const bool auto_size = explicit_size && params.at("size") == "auto";
    for (const auto& [name, param] : model->params) {
      if (((explicit_size || explicit_area) && (name == "width" || name == "height")) ||
          (explicit_axes && name == "size") || (auto_size && name == "output_resolution") ||
          (name == "steps" && params.contains("sigmas"))) continue;
      // Video editing takes its size, length, frame rate and sound from the source video.
      if (task == "retake" && (name == "width" || name == "height" || name == "size" || name == "frames" ||
                               name == "fps" || name == "strength" || name == "audio")) continue;
      if (params.contains(name)) continue;
      if (auto value = param_default(param, device.backend, &precision); !value.is_null()) params[name] = std::move(value);
    }
  } else if (options.command == "pull") {
    params = parse_params(*model, options.params);  // the settings whose extra files are wanted too
  } else if (listening) {
    params = parse_params(*model, options.params);
    use_listed_voice(*model, params);
    if (const auto error = validate_request(*model, params, nullptr, {}, &precision, device.backend); !error.empty())
      throw CliError(1, error, params_hint(*model));
    if (const auto name = params.find("diarizer"); name != params.end()) {
      const auto [turns, turns_tag] = parse_model(name->get<std::string>());
      if (const auto why = no_live_turns(*catalog.find(turns)); !why.empty())
        throw CliError(1, why, "record first, then use multimodal run");
      const auto beside = select_device(options.device, catalog.find(turns), turns_tag, {}, false, true);
      for (const auto& backend : {device.backend, beside.backend})
        if (const auto why = no_live_speakers(*model, backend); !why.empty())
          throw CliError(1, why, "record first, then use multimodal run");
    }
    offload = offload_value(options.offload);
  }
  check_offload(*model, precision, device, offload);

  if (show_stages && !started_before && !picked.empty()) std::cerr << "note     " << picked << '\n';
  if (model->kind == "speech" && show_stages) {
    if (const auto note = unknown_tags(*model, prompt); !note.empty()) std::cerr << "note     " << note << '\n';
  }
  // No note about an NVIDIA GPU that has told its kind: nvidia-smi works, and is not started again to see that.
  if (show_stages &&
      (device.backend == "cuda" ? gpu_kind(device).empty() : options.device.empty() && device.backend == "cpu") &&
      driver_fix(device.backend).empty()) {  // a missing driver has its own warning
    if (const auto note = gpu_note(); !note.empty())
      std::cerr << "note     " << note << (device.backend == "cpu" ? " (--device cpu hides this)" : "") << '\n';
  }
  // Before anything large is downloaded. A server's model takes a card's memory, so a card is not judged then; main
  // memory is this computer's either way.
  const bool card = device.backend == "cuda" || device.backend == "rocm";
  if (!started_before && (!server || !card))
    warn_low_memory(*model, precision, device, options.offload, id, options.command != "pull");

  // Extra files are published beside the release's weights, so they do not go with converted ones.
  if (options.command == "pull" && needs_conversion(*model, precision) &&
      (options.extras || !extra_files(*model, precision, params).empty()))
    std::cerr << "note     no file that only some settings need is downloaded for converted weights\n";

  // A converted model runs from the folder its converted files were copied to; the rest pull from the release.
  fs::path model_files = files_dir;
  if (needs_conversion(*model, precision)) {
    model_files = converted_dir(home, *model, precision);
    if (!converted(precision, device.backend, model_files)) {
      const auto& command = precision.convert_command;
      if (command.empty()) throw CliError(3, label + " needs conversion", "see: multimodal show " + model->id);
      if (const auto* use = show_stages ? license_use(model->license) : nullptr; use && use->terms != "open")
        std::cerr << "license  " << model->license << ": " << use->use << '\n';
      if (options.command == "run" || listening) {
        throw CliError(3, label + " needs conversion", conversion_hint(precision, device.backend, model_files));
      }
      if (options.json) {
        auto result = run_report(*model, precision, device, timings, nullptr);
        result["convert_command"] = command;
        result["converted_dir"] = model_files.string();
        std::cout << result.dump() << '\n';
      } else {
        std::cout << command << '\n';
        std::cerr << conversion_hint(precision, device.backend, model_files) << '\n';
      }
      return 0;
    }
  }

  const auto pulling = Clock::now();
  auto download = download_options(*model, precision);
  download.progress = progress;
  download.reuse_verification = options.command == "run" || listening;
  download.interrupted = interrupted;
  download.offline = std::getenv("MULTIMODAL_MCP_CALL");
  // Files that only some settings need come with the first request that has one, or ahead of time with `pull`, with the
  // setting or with --extras for all of them.
  const bool published = !local_weights && !needs_conversion(*model, precision);
  const auto extras = !published ? std::vector<Extra>{} : extra_files(*model, precision, options.extras ? json() : params);
  auto wanted = precision.files;
  for (const auto& extra : extras) wanted.push_back(extra.file);
  // Before a download under a license that limits use: what it allows. No question is asked, so scripts keep working.
  if (const auto notice = show_stages && published ? download_license_notice(*model, precision) : std::string{};
      !notice.empty() && !files_cached(model_files, wanted))
    std::cerr << "license  " << notice << '\n';
  // The size before anything starts, on a terminal. Only a person at a shell is asked; others go ahead.
  if (progress && published && !download.offline) {
    auto missing = wanted;
    std::erase_if(missing, [&](const auto& file) { return files_cached(model_files, {file}); });
    if (const auto size = download_size(missing)) {
      std::cerr << "download " << label << "  " << format_size(size) << '\n';
      if (size >= ask_above && !options.yes && typed_at_a_shell() && !confirmed("Download it?"))
        throw CliError(1, "nothing was downloaded",
                       "answer y to download, or look for a smaller precision with: multimodal show " + model->id);
    }
  }
  // Converted models run from the copied pack; their release entries (e.g. an archive the converter unpacks) are not
  // needed and would need the network.
  auto pull = published ? pull_files(model_files, precision.files, download) : PullResult{};
  for (const auto& extra : extras) {
    const auto more = pull_files(model_files, {extra.file}, extra_options(*model, extra, download));
    pull.downloaded |= more.downloaded;
    pull.bytes += more.bytes;
  }
  const double pull_seconds = elapsed(pulling);
  timings["pull"] = pull_seconds;

  if (options.command == "pull" && !device.phone.empty()) {
    // pull --device iphone: the computer's cache first, then the phone's runner app.
    const auto copying = Clock::now();
    const auto copied = iphone::push_files(device.phone, home, files_dir, wanted);
    timings["copy_to_phone"] = elapsed(copying);
    if (options.json) {
      timings["total"] = elapsed(started);
      auto result = run_report(*model, precision, device, timings, nullptr);
      result["cache_hit"] = !pull.downloaded;
      result["copied_bytes"] = copied;
      std::cout << result.dump() << '\n';
    } else {
      std::cout << label << (copied ? " copied to the iPhone  " + format_size(copied) : std::string(" already on the iPhone"))
                << '\n';
    }
    return 0;
  }
  if (options.command == "pull") {
    if (options.json) {
      timings["total"] = elapsed(started);
      auto result = run_report(*model, precision, device, timings, model_files.string());
      result["cache_hit"] = !pull.downloaded;
      std::cout << result.dump() << '\n';
    } else if (pull.downloaded) {
      std::cout << label << " pulled  " << format_size(pull.bytes) << "  "
                << std::fixed << std::setprecision(1) << pull_seconds << " s\n";
    } else {
      std::cout << label << " already up to date\n";
    }
    return 0;
  }
  RunnerHandle own;
  RunnerHandle& runner = kept ? *kept : own;
  if (show_stages && !started_before && !local_weights) stage(pull.downloaded ? "pulled" : "cached", label, pull_seconds);
  if (server && show_stages) std::cerr << "using    multimodal serve at " << address << '\n';
  auto device_detail = label + " on " + device.label;
  // The runner has stopped by the time a hint is written, so what it held is free again.
  const auto smaller_precision = [&] {
    const auto named = smaller_precision_hint(*model, precision, device, false);
    return named.empty() ? named : "; " + named;
  };
  // Starts this command's own model runner, unless one is kept from the recording before.
  // --offload 8GB is worth naming in an out-of-memory hint only when the command did not set --offload.
  const auto offload_untried = [&] {
    return options.offload.empty() &&
           offload_size_helps(runner_config(*model, precision, device.backend, model_files), device);
  };
  RunOptions run;
  fs::path path;
  std::shared_ptr<PrivateConfigDir> temporary_config;
  const auto load = [&] {
    json config = runner_config(*model, precision, device.backend, model_files, gpu_kind(device));
    select_gpu(config, device.backend, device.index);
    auto& model_config = config["models"].at(0);
    if (!device.phone.empty()) keep_engine_check(model_config);  // the phone's copy has no record of a check
    if (local_weights) {  // the catalog's revision and precision describe its own file, not this one
      if (model->id == "kokoro" && !prepare_local_kokoro(model_config, weights_path))
        throw CliError(4, "could not verify local Kokoro weights", "provide the matching .gguf.sha256 file beside the GGUF");
      model_config["pack"] = utf8(weights_path);
      for (const char* key : {"revision", "dtype", "quant"}) model_config.erase(key);
    }
    if (options.threads != 0) set_threads(model_config, options.threads);
    set_offload(model_config, offload, device);
    if (const auto chosen = load_options(*model, params); !chosen.empty()) model_config["options"].update(chosen);
    if (!started_before) {
      if (local_weights) {
        temporary_config = std::make_shared<PrivateConfigDir>();
        temporary_config->path = private_config_dir();
        if (temporary_config->path.empty()) throw CliError(4, "could not create a private runner directory", "check temporary directory permissions");
        path = write_config(temporary_config->path, key, config);
      } else path = write_config(home, key, config);
    }
    run.home = home;
    run.threads = options.threads;
    run.verbose = options.verbose;
    run.cancelled = interrupted;
    run.backend = device.backend;
    run.model = id;
    run.local_weights = local_weights.has_value();
    run.environment = runner_environment(precision, device.backend, model_files);
    run.phone = device.phone;
    run.files_dir = files_dir;
    run.files = wanted;
    const auto backend = model_config.value("backend", "");
    if (backend == "edge-wan" || backend == "edge-ltx") {
      run.environment["ED_BACKEND"] = device.backend == "rocm" ? "ROCm" + std::to_string(device.index) : device.backend;
    }

    const auto loading = Clock::now();
    const std::string loading_line = progress && !options.verbose && !started_before ? "loading  " + device_detail + "…" : "";
    if (!loading_line.empty()) std::cerr << loading_line << '\r' << std::flush;
    const auto clear_loading = [&] {
      if (!loading_line.empty()) std::cerr << '\r' << std::string(loading_line.size(), ' ') << '\r';
    };
    try {
      if (!started_before) {
        runner = start_runner(precision.runner, path, run);
        runner.config_lifetime = temporary_config;
      }
    } catch (const RunnerError& error) {
      clear_loading();
      if (!device.phone.empty())
        if (auto memory = phone_memory_error(error, *model, precision, files_dir, model->id)) throw *memory;
      if (error.load_failure == RunnerError::LoadFailure::out_of_memory && error.hint == device_memory_hint)
        throw RunnerError(error.what(), error.log_path,
                          (offload_untried() ? device_memory_offload_hint : error.hint) + smaller_precision(),
                          error.load_failure);
      throw;
    } catch (...) {
      clear_loading();
      throw;
    }
    clear_loading();
    if (!started_before) timings["load"] = elapsed(loading);
    if (show_stages && !started_before) stage("loaded", device_detail, timings["load"].get<double>());
  };
  if (listening) {
    load();
    if (kept) return 0;  // the caller listens
    std::optional<LiveModel> diarizer;
    RunnerHandle turns;
    if (const auto name = params.find("diarizer"); name != params.end()) {
      CliOptions loads = options;
      loads.model = name->get<std::string>();
      loads.params.clear();
      loads.offload.clear();  // the speech model's own
      try {
        if (const int code = run_model(catalog, loads, home, files_dir, &turns)) return code;
        diarizer = LiveModel{turns.port, speakers_session(catalog.find(parse_model(loads.model).first)->server_model)};
      } catch (const RunnerError& error) {  // most often: no room for it beside the speech model
        if (interrupted()) throw;
        std::cerr << "note     the words come without speakers: " << error.what() << '\n';
      }
      params.erase("diarizer");
    }
    auto session = live_session(*model, params);
    const bool word_times = session.value("timestamp_granularities", json::array()) == json::array({"word"});
    if (diarizer) session["timestamp_granularities"] = json::array({"word"});
#if !defined(__ANDROID__)  // parse_cli refuses `listen` there, and listen.cc is not built
    listen_to_microphone({runner.port, session}, diarizer, options.mic,
                         fs::path(runner.log_path).replace_extension(".mic.log"), options.json, word_times, show_stages, progress,
                         interrupted);
#endif
    stop_runner(runner);
    return 0;
  }
  const ServeTarget target{label, options.device.empty() ? "" : device.name, options.text_encoder,  // a server chooses its own
                           options.offload == "none" ? "" : options.offload};  // such a server was started with it
  Clock::time_point generating;
  GenerationResult result;
  // The iPhone runner has no ffmpeg: for mp3, opus, aac or flac it sends raw PCM, and this computer's ffmpeg encodes
  // the audio as it arrives (streaming stays streaming).
  std::string phone_encoded;
  std::unique_ptr<ToolInput> encoder;
  fs::path encoder_log;
  std::function<bool(std::string_view, int)> audio_tap;
  if (!device.phone.empty() && model->kind == "speech" && output != "-" && !output.empty()) {
    const auto format = output_format(*model, precision, output, options.stream);
    if (format == "mp3" || format == "opus" || format == "aac" || format == "flac") {
      phone_encoded = output;
      output = scratch.paths.emplace_back(phone_scratch(home, "speech.pcm")).string();
      encoder_log = scratch.paths.emplace_back(phone_scratch(home, "ffmpeg.log"));
      audio_tap = [&, format](std::string_view data, int rate) {
        if (!encoder) {
          encoder = std::make_unique<ToolInput>(pcm_encoder_args(format, rate, phone_encoded), encoder_log);
        }
        return encoder->write(data);
      };
    }
  }
  // Piped text with --play: sentences are spoken as they arrive, and the next are made while the last ones play.
  // What has been read and said lives out here, for the retry after multimodal serve refuses a request.
  std::string waiting, sentences;
  std::ofstream saved;  // the .wav: whole after every piece, so that nothing said is lost when a run ends early
  std::size_t chars = 0, bytes = 0, pieces = 0;
  std::optional<CliError> cannot_speak, unplayable;
  std::vector<fs::path> scratch_files;  // the audio being made, and two .wav files that take turns
  std::future<void> playing;
  const auto finish_playing = [&] {
    try {
      if (playing.valid()) playing.get();
    } catch (const CliError& error) {
      unplayable.emplace(error.code, "cannot play " + output, error.hint);
    }
  };
  const auto port = [&] {
    if (server) return *server;
    // Once the runner has ended, its port can belong to any program. An iPhone's port is this command's own.
    if (device.phone.empty() && !runner_alive(runner)) throw RunnerConnectionError("the runner has stopped");
    return runner.port;
  };
  const auto speak = [&] {
    for (const auto* name : {"sentences.pcm", "sentences-1.wav", "sentences-2.wav"})
      scratch_files.push_back(scratch.paths.emplace_back(phone_scratch(home, name)));
    while (!interrupted()) {
      if (sentences.empty()) sentences = next_sentences(waiting);
      if (sentences.empty() || interrupted()) break;
      // A line such as "---" has nothing to say, and some models refuse it.
      if (!vc::has_words(sentences)) {
        sentences.clear();
        continue;
      }
      try {
        static_cast<void>(json(sentences).dump());
      } catch (const json::exception&) {
        cannot_speak.emplace(1, model->id + " needs UTF-8 text", "save or convert the text as UTF-8");
        return;
      }
      const auto said = generate(*model, precision, port(), params, inputs, sentences, task,
                                 utf8(scratch_files[0]), false, false, options.verbose, false, interrupted, {}, 1,
                                 server ? &target : nullptr);
      std::ifstream file(scratch_files[0], std::ios::binary);
      const std::string audio{std::istreambuf_iterator<char>(file), {}};
      if (chars == 0) result = said;
      chars += said.input_chars;
      bytes += audio.size();
      const auto header = [&](std::size_t size) { return vc::wav_header(said.sample_rate, static_cast<uint32_t>(size)); };
      if (!saved.is_open()) {
        saved.open(utf8_path(output), std::ios::binary);
        saved << header(0);
      }
      saved.seekp(0);
      saved << header(bytes);
      saved.seekp(0, std::ios::end);
      if (!(saved << audio).flush()) {
        cannot_speak.emplace(1, "could not write " + output, "choose a writable path with -o");
        return;
      }
      result.sample_rate = said.sample_rate;
      sentences.clear();
      const auto& wav = scratch_files[1 + pieces++ % 2];
      if (!unplayable) std::ofstream(wav, std::ios::binary) << header(audio.size()) << audio;
      finish_playing();
      // Without a player the rest is still made and saved, as when the text is typed.
      // shortcut: one player process per piece, so Windows pauses while PowerShell starts; stream to one player if it matters.
      if (!unplayable) playing = std::async(std::launch::async, play, wav);
    }
    if (interrupted()) throw std::runtime_error("interrupted");
    finish_playing();
    if (chars == 0) {
      cannot_speak.emplace(1, model->id + " needs text to speak", "pass nonblank text or a text file after the model name");
      return;
    }
    result.input_chars = chars;
    result.output_path = output;
    std::ostringstream length;  // 16-bit mono
    length << std::fixed << std::setprecision(1) << bytes / 2.0 / result.sample_rate << " s";
    result.summary = length.str();
  };
  std::set<std::string> warned_wavs;
  const auto request = [&] {
    if (live) return speak();
    result = generate(*model, precision, port(), params, inputs, prompt, task, output,
                      options.stream, options.json, options.verbose, progress, interrupted, audio_tap,
                      options.count, server ? &target : nullptr, &warned_wavs);
  };
  for (;;) {
    if (!server) {
      const auto times = model->params.find("timestamps");
      const bool words = times != model->params.end() &&
                         std::find(times->second.values.begin(), times->second.values.end(), "word") !=
                             times->second.values.end();
      if (const int code = add_speaker_turns(catalog, options, home, files_dir, words, params)) return code;
      load();
    }
    generating = Clock::now();
    try {
      try {
        request();
      } catch (const RunnerConnectionError&) {
        if (interrupted() || model->kind != "video" || !runner_stuck(runner)) throw;
        std::cerr << runner_stuck_warning;
        run.environment["ED_LTX_FUSED_DIT"] = "next";
        runner = start_runner(precision.runner, path, run);
        request();
      }
      if (!phone_encoded.empty()) {
        const int code = encoder ? encoder->finish() : -1;
        std::error_code ignored;
        fs::remove(utf8_path(output), ignored);
        if (code != 0) {
          std::ifstream log_file(encoder_log);
          const std::string detail((std::istreambuf_iterator<char>(log_file)), std::istreambuf_iterator<char>());
          throw CliError(5, "ffmpeg could not encode " + phone_encoded + (detail.empty() ? "" : ": " + detail),
                         "check the output name and that ffmpeg supports the format");
        }
        result.output_path = phone_encoded;
      }
      break;
    } catch (const ServerRefused& refused) {
      if (show_stages)
        std::cerr << "note     multimodal serve did not take it (" << refused.what() << "), so this run loads the model itself\n";
      server.reset();
      if (requested_device.empty() && precision.voice.empty()) {  // on its own, this command judges the card's free memory after all
        device = select_device("", model, tag, options.text_encoder);
        device_detail = label + " on " + device.label;
        if (show_stages && !device.cpu_reason.empty())
          std::cerr << "note     " << label << " runs on the CPU: " << device.cpu_reason << '\n';
      }
      if (card) warn_low_memory(*model, precision, device, options.offload, id, true);
    } catch (const std::exception& ex) {
      const bool connection_lost = dynamic_cast<const RunnerConnectionError*>(&ex) != nullptr;
      const auto* response_error = dynamic_cast<const RunnerResponseError*>(&ex);
      const bool invalid_input = response_error && (response_error->status == 400 || response_error->status == 422);
      const auto* load_error = dynamic_cast<const RunnerError*>(&ex);  // the runner that should repeat the clip did not start
      auto failure = interrupted() || invalid_input ? std::nullopt
                     : load_error                   ? std::optional(*load_error)
                                                    : runner_request_failure(runner, id, connection_lost);
      if (!kept || !invalid_input || interrupted()) stop_runner(runner);
      if (interrupted()) {
        diagnostic("interrupted", "run the command again to retry");
        return 130;
      }
      if (failure) {
        if (!device.phone.empty()) {
          if (auto memory = phone_memory_error(*failure, *model, precision, files_dir, model->id)) {
            diagnostic(memory->what(), memory->hint, memory->log_path);
            return 4;  // out of memory: the same exit code as a model that cannot load
          }
        }
        if (failure->hint == device_memory_hint)
          failure->hint = (offload_untried() ? device_memory_offload_hint : failure->hint) + smaller_precision();
        diagnostic(failure->what(), failure->hint, failure->log_path);
        return 5;
      }
      const std::string_view error = ex.what();
      std::string hint = "see: multimodal show " + model->id + " for accepted inputs and parameters";
      if (response_error && !response_error->hint.empty()) {
        hint = response_error->hint;
      } else if (const auto attributes = instructions_hint(error); !attributes.empty()) {
        hint = attributes;
      } else if (connection_lost) {
        hint = server ? "multimodal serve stopped answering; see its output"
                      : "the runner disconnected before completing inference; see the runner log";
      } else if (error.find("FFmpeg") != std::string_view::npos) {
        hint = "check that this runner was built with the required FFmpeg codec";
      }
      if (!invalid_input && error == "request deadline exceeded") {
        diagnostic("the request took longer than 1 hour", "use a smaller size, fewer steps or frames, or a GPU");
        return 5;
      }
      std::string message = ex.what();
      if (!invalid_input && runner_out_of_memory(runner.log_path)) {
        if (message.find("memory") == std::string::npos) message += ": out of memory";
        const bool offload = offload_untried();
        hint = model->params.contains("output_resolution") && inputs.contains("image")
                 ? offload ? "use fewer pictures, add --set output_resolution=768, or add --offload 8GB"
                           : "use fewer pictures, or add --set output_resolution=768"
                 : offload ? "free memory, choose a smaller precision, size or length, or add --offload 8GB"
                           : "free memory, or choose a smaller precision, size or length";
        hint += smaller_precision();
      }
      // A rejected request is not a runner failure: keep its error and hint last on stderr, without the log tail.
      diagnostic(message, hint, invalid_input ? fs::path{} : runner.log_path);
      return invalid_input ? 1 : 5;
    }
  }
  if (cannot_speak) {
    if (!kept) stop_runner(runner);
    throw *cannot_speak;
  }
  if (result.load_s > 0) {
    timings["load"] = result.load_s;
    if (show_stages) stage("loaded", device_detail, result.load_s);
  }
  timings["first_output"] = result.first_output_s;
  if (show_stages && !live) {  // live speech spends its time waiting for text and playing
    const std::string mode = model->kind == "speech" ? "speaking" : model->kind == "transcription" ? "listening"
                             : model->route == "/v1/images/upscale" ? "upscaling" : "generating";
    const double generation_time = elapsed(generating) - result.load_s;
    if (model->kind == "speech") {
      std::ostringstream description;
      description << result.input_chars << (result.input_chars == 1 ? " char" : " chars");
      if (result.audio_s > 0) description << " (RTF " << std::fixed << std::setprecision(2) << generation_time / result.audio_s << ")";
      stage(mode, description.str(), generation_time);
    } else stage(mode, label, generation_time);
  }
  // Also with --quiet: without its seed, a result made with --seed -1 cannot be made again.
  if (result.random_seed && !options.json) std::cerr << "seed     " << *result.random_seed << '\n';
  for (const auto& [file, seed] : result.images)
    if (show_stages && !options.intermediate) std::cerr << "wrote    " << file << "   seed " << seed << '\n';
  if (show_stages && !options.intermediate && result.images.empty() && !result.output_path.empty() && result.output_path != "-") {
    std::cerr << "wrote    " << result.output_path;
    if (!result.summary.empty()) std::cerr << "   " << result.summary;
    std::cerr << '\n';
  }
  if (!kept) stop_runner(runner);
  timings["total"] = elapsed(started);
  if (options.listed_offset > 0) {
    const auto format = output_format(*model, precision, options.output, options.stream, params);
    if (result.output_path.empty() || result.output_path == "-") {
      result.text = later(result.text, format, options.listed_offset);
    } else {
      const auto moved = later(read_input_file(result.output_path, max_recording_mb), format, options.listed_offset);
      std::ofstream file(utf8_path(result.output_path), std::ios::binary | std::ios::trunc);
      file << moved;
      if (!file.flush()) throw CliError(4, "could not write output '" + result.output_path + "'", "check space and permissions");
    }
  }
  // In a terminal the "wrote" lines have just shown the paths. A pipe or a file gets them as before.
  const bool paths_shown = show_stages && terminal(stderr) && terminal(stdout);
  if (options.json) {
    auto json_result = run_report(*model, precision, device, timings,
                                  result.output_path.empty() ? json(nullptr) : json(result.output_path));
    if (local_weights) json_result["precision"] = json_result["cache_hit"] = nullptr;  // neither is known for a given file
    else json_result["cache_hit"] = !pull.downloaded;
    if (server) json_result["server"] = address;
    if (result.sample_rate > 0) json_result["sample_rate"] = result.sample_rate;
    if (result.random_seed) json_result["seed"] = *result.random_seed;
    for (const auto& [file, seed] : result.images) json_result["images"].push_back({{"output_path", file}, {"seed", seed}});
    if (!result.text.empty()) json_result["text"] = result.text;
    if (kept) json_result["input"] = options.listed_path.empty() ? options.positional : options.listed_path;
    if (!options.listed_name.empty()) json_result["name"] = options.listed_name;
    std::cout << json_result.dump(-1, ' ', false, json::error_handler_t::replace) << '\n' << std::flush;
  } else if (!result.images.empty()) {
    for (const auto& image : result.images)
      if (!paths_shown) std::cout << image.first << '\n';
    std::cout << std::flush;
  } else if (!result.output_path.empty() && result.output_path != "-") {
    if (!paths_shown) std::cout << result.output_path << '\n' << std::flush;
  } else if (!result.text.empty()) {
    std::cout << result.text;
    if (result.text.back() != '\n') std::cout << '\n';
  }
  if (options.play && !live) play(utf8_path(result.output_path));
  if (unplayable) throw *unplayable;
  return options.play && interrupted() ? 130 : 0;
}

// "-o .srt" and "-o folder/.srt" name only the ending: each recording's own name goes before it.
bool only_ending(const fs::path& output) {
  const auto name = utf8(output.filename());
  return name.size() > 1 && name.front() == '.' && name.find('.', 1) == std::string::npos;
}

int run_upscales(const Catalog& catalog, CliOptions options, const fs::path& home, const fs::path& files_dir);

// "--set upscaler=" on a picture model makes the picture and then upscales it, as sd.cpp does with --upscale-model.
// Settings that only the upscaler takes, such as outscale or repeats, go to it.
int run_then_upscale(const Catalog& catalog, const CliOptions& options, const Model& model, const fs::path& home,
                     const fs::path& files_dir) {
  std::string name;
  for (const auto& param : options.params)
    if (param.name == "upscaler") name = param.value;
  const auto* upscaler = catalog.find(parse_model(name).first);
  if (!upscaler || upscaler->route != "/v1/images/upscale")
    throw CliError(1, "'" + name + "' is not an upscaler", "use --set upscaler=real-esrgan");
  CliOptions make = options, enlarge = options;
  make.params.clear();
  enlarge.params.clear();
  for (const auto& param : options.params)
    if (param.name != "upscaler")
      (upscaler->params.contains(param.name) && !model.params.contains(param.name) ? enlarge : make).params.push_back(param);

  // what would stop the upscaler is said before the picture is made
  auto [upscaler_id, upscaler_tag] = parse_model(name);
  if (upscaler_tag.empty()) upscaler_tag = catalog.alias_precision(upscaler_id);
  if (const auto error = validate_request(*upscaler, parse_params(*upscaler, enlarge.params), nullptr, {}); !error.empty())
    throw CliError(1, error, params_hint(*upscaler));
  select_precision(*upscaler, upscaler_tag, select_device(options.device, upscaler, upscaler_tag), upscaler_id);
  const auto target = options.output.empty() ? model.id + ".png" : options.output;
  if (options.count > 1 && target == "-")
    throw CliError(1, "several images cannot go to standard output", "pass -o FILE, and each image gets a number");
  if (target != "-" && (video_input(target) || !upscaler_input(target)))
    throw CliError(1, "an upscaled picture is not saved as '" + target + "'", "use -o with .png, .jpg, .webp, .bmp or .tiff");
  if (target != "-") {
    try {
      for (int index = 0; index < options.count; ++index) probe_output(numbered_output(target, index));
    } catch (const std::exception& ex) {
      throw CliError(1, ex.what(), "choose a writable path with -o");
    }
  }

  PhoneScratch scratch;
  const auto made = utf8(fs::temp_directory_path() /
                         ("multimodal-made-" + std::to_string(Clock::now().time_since_epoch().count()) + ".png"));
  for (int index = 0; index < options.count; ++index) scratch.paths.push_back(utf8_path(numbered_output(made, index)));
  make.output = made;
  make.intermediate = true;
  // run_model prints where it wrote, or its report; neither is the result yet
  const auto quietly = [](std::ostringstream& into, const auto& run) {
    struct Restore {
      std::streambuf* out;
      ~Restore() { std::cout.rdbuf(out); }
    } const restore{std::cout.rdbuf(into.rdbuf())};
    return run();
  };
  std::ostringstream first;
  if (const int code = quietly(first, [&] { return run_model(catalog, make, home, files_dir); })) return code;
  const auto made_report = options.json ? json::parse(first.str(), nullptr, false) : json();

  enlarge.model = name;
  enlarge.inputs.clear();
  enlarge.task.clear();
  enlarge.offload.clear();
  enlarge.count = 1;
  enlarge.stream = enlarge.play = false;
  enlarge.has_positional = true;
  RunnerHandle runner;
  for (int index = 0; index < options.count; ++index) {
    enlarge.positional = numbered_output(made, index);
    enlarge.output = numbered_output(target, index);
    if (!options.json) {
      if (const int code = run_model(catalog, enlarge, home, files_dir, &runner)) return code;
      continue;
    }
    std::ostringstream second;
    if (const int code = quietly(second, [&] { return run_model(catalog, enlarge, home, files_dir, &runner); })) return code;
    auto report = json::parse(second.str(), nullptr, false);
    if (!report.is_object() || !made_report.is_object()) throw CliError(5, "the run gave no report", "leave out --json");
    report.erase("input");
    if (const auto images = made_report.find("images"); images != made_report.end()) report["seed"] = images->at(index).at("seed");
    else if (made_report.contains("seed")) report["seed"] = made_report.at("seed");
    report["generation"] = {{"model", made_report.value("model", model.id)}, {"precision", made_report.value("precision", "")},
                            {"timings", made_report.value("timings", json::object())}};
    std::cout << report.dump(-1, ' ', false, json::error_handler_t::replace) << '\n' << std::flush;
  }
  return 0;
}

// One recording of a run. A list gives each a name, and can give a part of its file only.
struct Recording {
  std::string path, name;
  double offset = 0;
  std::optional<double> duration;
  bool listed = false;
};

// A list in place of a recording: Kaldi's wav.scp, or a NeMo manifest, which is one JSON object a line.
std::string list_ending(const fs::path& path) {
  auto extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return extension;
}

bool recording_list(const fs::path& path) {
  const auto ending = list_ending(path);
  return ending == ".scp" || ending == ".jsonl" || ending == ".json";
}

std::vector<Recording> read_recording_list(const std::string& list) {
  const bool manifest = list_ending(utf8_path(list)) != ".scp";
  std::string text;
  try {
    text = read_input_file(list);
  } catch (const std::exception& error) {
    throw CliError(1, error.what(), "provide an existing list of recordings");
  }
  std::istringstream lines(text);
  std::vector<Recording> found;
  std::string line;
  for (int number = 1; std::getline(lines, line); ++number) {
    if (number == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
    while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
    const auto start = line.find_first_not_of(" \t");
    if (start == std::string::npos) continue;
    const auto wrong = [&](const std::string& what) {
      throw CliError(1, what + " on line " + std::to_string(number) + " of '" + list + "'",
                     manifest ? "write one JSON object a line, such as {\"audio_filepath\": \"talk.wav\"}"
                              : "write a name and a file a line, such as: talk talk.wav");
    };
    Recording recording;
    recording.listed = true;
    if (manifest) {
      const auto entry = json::parse(line, nullptr, false);
      const auto file = entry.is_object() ? entry.find("audio_filepath") : entry.end();
      if (!entry.is_object() || file == entry.end() || !file->is_string()) wrong("no audio_filepath");
      recording.path = file->get<std::string>();
      for (const char* key : {"offset", "duration"}) {
        const auto value = entry.find(key);
        if (value == entry.end() || value->is_null()) continue;
        if (!value->is_number() || value->get<double>() < 0) wrong(std::string(key) + " is not a number of seconds");
        if (key[0] == 'o') recording.offset = value->get<double>();
        else recording.duration = value->get<double>();
      }
      if (const auto id = entry.find("uniq_id"); id != entry.end() && id->is_string()) recording.name = id->get<std::string>();
    } else {
      const auto space = line.find_first_of(" \t", start);
      if (space == std::string::npos) wrong("no file");
      recording.name = line.substr(start, space - start);
      recording.path = line.substr(line.find_first_not_of(" \t", space));
    }
    if (recording.path.find('\0') != std::string::npos) wrong("a file name with a NUL character");
    if (recording.name.empty()) recording.name = utf8(utf8_path(recording.path).stem());
    // The name becomes a file's: nothing in it may leave the folder, end the name early, or be a drive on Windows.
    std::replace_if(recording.name.begin(), recording.name.end(), [](unsigned char c) {
      return c < 0x20 || c == 0x7f || std::string_view("/\\:*?\"<>|").find(static_cast<char>(c)) != std::string_view::npos;
    }, '_');
    if (recording.name.find_first_not_of(". ") == std::string::npos) wrong("a name of dots only");
    // Windows takes CON, NUL, COM1 and the like, with any ending, for devices: a result would be lost in one.
    auto device = recording.name.substr(0, recording.name.find('.'));
    device.erase(device.find_last_not_of(' ') + 1);
    std::transform(device.begin(), device.end(), device.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool port = device.size() == 4 && (device.starts_with("com") || device.starts_with("lpt")) &&
                      std::isdigit(static_cast<unsigned char>(device[3]));
    if (port || device == "con" || device == "prn" || device == "aux" || device == "nul" || device == "conin$" ||
        device == "conout$")
      recording.name.insert(0, 1, '_');
    // As NeMo does, a file that is not found from here is looked for beside the list.
    std::error_code error;
    const auto source = utf8_path(recording.path);
    if (source.is_relative() && !fs::exists(source, error)) recording.path = utf8(utf8_path(list).parent_path() / source);
    found.push_back(std::move(recording));
  }
  if (found.empty()) throw CliError(1, "'" + list + "' lists no recordings", "give one recording a line");
  return found;
}

// The upload's name is what an answer such as RTTM calls the recording. A listed recording whose file has another
// name, or of which only a part is wanted, goes as a copy under its own name.
std::string listed_upload(const Recording& recording, const fs::path& home, PhoneScratch& scratch) {
  const auto source = utf8_path(recording.path);
  const bool cut = recording.offset > 0 || recording.duration;
  if (!cut && utf8(source.stem()) == recording.name) return recording.path;
  const auto folder = home / "tmp" / std::to_string(Clock::now().time_since_epoch().count());
  fs::create_directories(folder);
  auto copy = folder / utf8_path(recording.name);
  copy += cut ? fs::path(".wav") : source.extension();
  scratch.paths.push_back(copy);
  scratch.paths.push_back(folder);  // removed once the file in it is
  if (!cut) {
    fs::copy_file(source, copy, fs::copy_options::overwrite_existing);
    return utf8(copy);
  }
  if (!ffmpeg_available(runner_ffmpeg_path()))
    throw CliError(5, "ffmpeg was not found at " + runner_ffmpeg_path().string(),
                   "install FFmpeg or set MULTIMODAL_FFMPEG to an executable path");
  std::vector<std::string> args{"-ss", std::to_string(recording.offset)};
  if (recording.duration) args.insert(args.end(), {"-t", std::to_string(*recording.duration)});
  args.insert(args.end(), {"-i", "file:" + recording.path, "-vn", "-c:a", "pcm_s16le", utf8(copy)});  // a ':' in a name
  run_ffmpeg(args, "cut " + recording.path);
  if (fs::file_size(copy) > max_recording_mb << 20)
    throw CliError(1, "the part of '" + recording.path + "' is larger than " + format_size(max_recording_mb << 20),
                   "give it a shorter duration");
  return utf8(copy);
}

// Transcribes recordings one after the other with one start of the model. A recording that fails does not stop the rest.
int run_recordings(const Catalog& catalog, CliOptions options, const fs::path& home, const fs::path& files_dir) {
  const auto* model = catalog.find(parse_model(options.model).first);
  if (model && model->route == "/v1/images/upscale" && options.command == "run" && !options.positional.empty())
    return run_upscales(catalog, std::move(options), home, files_dir);
  if (!model || model->kind != "transcription") {
    if (!model || options.more.empty()) return run_model(catalog, options, home, files_dir);
    throw CliError(1, "unexpected argument '" + options.more.front() + "'", "put a prompt of several words in quotes");
  }
  auto given = std::move(options.more);
  given.insert(given.begin(), options.positional);
  std::vector<Recording> recordings;
  for (const auto& item : given) {
    if (!recording_list(utf8_path(item))) {
      recordings.push_back({item, utf8(utf8_path(item).stem())});
      continue;
    }
    for (auto& recording : read_recording_list(item)) recordings.push_back(std::move(recording));
  }
  const auto output = utf8_path(options.output);
  const bool files = !options.output.empty() && options.output != "-";
  if (files && !only_ending(output) && recordings.size() > 1)
    throw CliError(1, "several recordings cannot share the output '" + options.output + "'",
                   "use an ending such as -o .txt or -o folder/.txt, and each text gets the name of its recording");
  std::vector<std::string> outputs;
  std::set<std::string> places;
  for (const auto& recording : recordings) {
    const auto source = utf8_path(recording.path);
    std::error_code error;
    if (!fs::is_regular_file(source, error))
      throw CliError(1, "cannot read input file '" + recording.path + "'", "provide an existing audio file");
    const bool part = recording.offset > 0 || recording.duration;
    if (!part && fs::file_size(source, error) > max_recording_mb << 20)
      throw CliError(1, "'" + recording.path + "' is larger than " + format_size(max_recording_mb << 20),
                     "convert it to MP3, which is about ten times smaller than a WAV file");
    if (!files) continue;
    if (!only_ending(output)) {
      outputs.push_back(options.output);
      continue;
    }
    auto target = (output.has_parent_path() ? output.parent_path() : source.parent_path()) / utf8_path(recording.name);
    target += output.filename();
    outputs.push_back(utf8(target));
    auto place = utf8(fs::weakly_canonical(fs::absolute(target).parent_path()) / target.filename());  // linked folders are one folder
#if defined(_WIN32) || defined(__APPLE__)  // Talk.txt and talk.txt are one file
    std::transform(place.begin(), place.end(), place.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    if (!places.insert(place).second)
      throw CliError(1, "two recordings would be written to '" + outputs.back() + "'", "transcribe them in separate runs");
  }
  RunnerHandle runner;
  int first_error = 0;
  std::string failed;
  for (std::size_t i = 0; i < recordings.size(); ++i) {
    const auto& recording = recordings[i];
    const auto& shown = recording.listed ? recording.name : recording.path;
    if (files) options.output = outputs[i];
    else if (!options.json && recordings.size() > 1) std::cout << (i ? "\n" : "") << "==> " << shown << " <==\n" << std::flush;
    PhoneScratch scratch;
    int code;
    bool prepared = false;
    try {
      options.positional = recording.listed ? listed_upload(recording, home, scratch) : recording.path;
      options.listed_path = recording.listed ? recording.path : std::string();
      options.listed_name = recording.listed ? recording.name : std::string();
      options.listed_offset = recording.offset;
      prepared = true;
      code = run_model(catalog, options, home, files_dir, &runner);
    } catch (const CliError& error) {
      if (prepared && i == 0) throw;  // most often an option, which is wrong for all of them
      diagnostic(error.what(), error.hint);
      code = error.code;
    } catch (const std::exception& error) {
      if (prepared) throw;
      diagnostic("could not prepare " + shown + ": " + error.what(), "check the file and the name the list gives it");
      code = 1;
    }
    if (interrupted()) return 130;
    if (!code) continue;
    if (!runner_alive(runner)) runner = RunnerHandle();
    if (!first_error) first_error = code;
    failed += (failed.empty() ? "" : ", ") + shown;
  }
  if (!failed.empty() && recordings.size() > 1) diagnostic("not transcribed: " + failed, "");
  return first_error;
}

// Upscales several pictures and videos, or those in a folder, with one start of the model. A file that fails does not
// stop the rest. "-o folder/" puts each result in that folder, and "-o .jpg" names them <name>.jpg.
int run_upscales(const Catalog& catalog, CliOptions options, const fs::path& home, const fs::path& files_dir) {
  auto given = std::move(options.more);
  given.insert(given.begin(), options.positional);
  std::vector<std::string> sources;
  bool folder_given = false;
  for (const auto& name : given) {
    std::error_code error;
    const auto path = utf8_path(name);
    if (fs::is_directory(path, error)) {
      folder_given = true;
      std::vector<std::string> found;
      for (const auto& entry : fs::directory_iterator(path, error))
        if (entry.is_regular_file(error) && upscaler_input(utf8(entry.path()))) found.push_back(utf8(entry.path()));
      std::sort(found.begin(), found.end());
      if (found.empty()) throw CliError(1, "no pictures or videos in '" + name + "'", "name the files to upscale");
      sources.insert(sources.end(), found.begin(), found.end());
    } else {
      if (!fs::is_regular_file(path, error))
        throw CliError(1, "cannot read input file '" + name + "'", "provide an existing picture, video or folder");
      sources.push_back(name);
    }
  }
  const auto output = utf8_path(options.output);
  std::error_code error;
  const bool into = !options.output.empty() && (options.output.back() == '/' || options.output.back() == '\\' ||
                                                fs::is_directory(output, error));
  const bool ending = !into && !options.output.empty() && only_ending(output);
  if (!into && !ending && !options.output.empty() && (folder_given || sources.size() > 1))
    throw CliError(1, "several files cannot share the output '" + options.output + "'",
                   "use a folder such as -o results/, or an ending such as -o .jpg");
  if (!folder_given && sources.size() == 1 && !into && !ending) return run_model(catalog, options, home, files_dir);
  RunnerHandle runner;
  int first_error = 0;
  std::string failed;
  std::set<std::string> places;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const auto source = utf8_path(sources[i]);
    fs::path target;
    if (ending) {
      target = (output.has_parent_path() ? output.parent_path() : source.parent_path()) / source.stem();
      target += output.filename();
    } else {
      target = utf8_path(upscaled_name(sources[i]));
      if (into) target = output / target;
    }
    int code = 0;
    try {
      if (!places.insert(utf8(fs::absolute(target))).second)
        throw CliError(1, "two inputs would be written to '" + utf8(target) + "'", "upscale them in separate runs");
      if (into) fs::create_directories(output, error);
      options.positional = sources[i];
      options.output = utf8(target);
      code = run_model(catalog, options, home, files_dir, &runner);
      options.output = utf8(output);
    } catch (const CliError& problem) {
      options.output = utf8(output);
      if (i == 0) throw;  // most often an option, which is wrong for all of them
      diagnostic(problem.what(), problem.hint);
      code = problem.code;
    }
    if (interrupted()) return 130;
    if (!code) continue;
    if (!runner_alive(runner)) runner = RunnerHandle();
    if (!first_error) first_error = code;
    failed += (failed.empty() ? "" : ", ") + sources[i];
  }
  if (!failed.empty() && sources.size() > 1) diagnostic("not upscaled: " + failed, "");
  return first_error;
}

int ask_router(const CliOptions& options) {
#ifdef MM_HAVE_SERVE
  return router_command(options);
#else
  (void)options;
  throw CliError(1, "ps and stop are unavailable in this build", "build with the multimodal serve sources");
#endif
}

int start_serve(const CliOptions& options, const Catalog& catalog) {
#ifdef MM_HAVE_SERVE
  return serve_main(options, catalog, options.command == "run" ? Playground::foreground : Playground::off);
#else
  (void)options;
  (void)catalog;
  throw CliError(1, "serve is unavailable in this build", "build with the multimodal serve sources");
#endif
}

#ifdef MM_HAVE_SERVE
bool open_after_run(const CliOptions& options) noexcept try {
  if (options.command != "run" || options.no_ui || options.quiet || options.json || options.stream ||
      options.output == "-" || options.positional == "-" || options.positional == "/dev/stdin" ||
      iphone::requested(options.device) || !terminal(stdin) || !terminal(stdout) || !terminal(stderr)) return false;
#ifdef _WIN32
  DWORD mode;
  for (auto handle : {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE})
    if (!GetConsoleMode(GetStdHandle(handle), &mode)) return false;
#else
  if (!typed_at_a_shell()) return false;
#endif
  return desktop_session();
} catch (...) {
  return false;
}

// The helper stays after its command, so it must not keep that folder, USB stick or network drive in use.
void leave_folder() {
  // From another folder a relative path in the environment would lead elsewhere.
  for (const auto* name : {"MULTIMODAL_HOME", "MULTIMODAL_CATALOG_DIR", "MULTIMODAL_RUNNER_DIR", "MULTIMODAL_FFMPEG",
                           "HF_HOME", "HF_TOKEN_PATH", "CURL_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR"})
    if (const auto* path = std::getenv(name); path && *path && fs::path(path).is_relative()) return;
  std::error_code ignored;
  fs::current_path(frontend_binary().root_path(), ignored);
}
#endif

}  // namespace
}  // namespace mm

int main(int argc, char** argv) {
  using namespace mm;
  [[maybe_unused]] ConsoleText console;
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--check-cuda-runtime")
      return check_cuda_runtime() ? 0 : 1;
#ifdef MM_HAVE_SERVE
    // The short-lived helper receives no model, input or command options.
    if (argc == 2 && std::string_view(argv[1]) == "--run-playground") {
      if (!desktop_session()) return 1;
      check_cpu();
      leave_folder();
      return serve_main({}, Catalog::load(catalog_dir()), Playground::background);
    }
#endif
    if (argc < 2) {
      std::cerr << getting_started(Catalog::load(catalog_dir()));
      return 1;
    }
    const auto options = parse_cli(argc, argv);
    if (options.help) {
      std::cout << help;
      return 0;
    }
    if (options.command == "--version") {
      std::cout << "multimodal " MM_VERSION "\n";
      return 0;
    }
#if defined(__ANDROID__)
    prepare_android_environment();
#endif
    check_cpu();
#if !defined(__ANDROID__)
    if (options.list_mics) {
      list_microphones();
      return 0;
    }
#endif
    // Checked once here, so that a bad value stops the command by its name instead of failing every request.
    if (options.command == "run" || options.command == "serve" || options.command == "listen") {
      if (const char* text = std::getenv("MULTIMODAL_REQUEST_TIMEOUT"); text && *text && !parse_request_timeout(text))
        throw CliError(1, "MULTIMODAL_REQUEST_TIMEOUT must be a number of seconds from 1 to 604800",
                       "unset it for the default of four hours");
    }
    if (options.command == "ps" || options.command == "stop") return ask_router(options);
    // --device iphone reads the catalog as the phone's package would, so a runner that ships only for other
    // platforms (cpu_platforms) is refused before anything is downloaded or copied.
    if (iphone::requested(options.device)) set_target_platform(iphone::cpu_platform, iphone::cpu_cores);
#ifdef MM_TEST_QUEUE_LIMIT  // test builds only: the catalog as the package for another system reads it
    if (const char* platform = std::getenv("MULTIMODAL_TEST_PLATFORM")) override_cpu_platform(platform);
#endif
    const auto catalog = Catalog::load(catalog_dir());
    if (options.command == "serve" || (options.command == "run" && options.model.empty()))
      return start_serve(options, catalog);
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    if (options.command == "mcp") {
      if (terminal(stdin)) std::cerr << "An assistant starts this command itself, for example: claude mcp add multimodal -- multimodal mcp\n";
      const auto home = multimodal_home();
      return mcp_main(catalog, home, release_files_dir(home));
    }
    std::signal(SIGINT, on_interrupt);
    if (options.command == "listen")  // Ctrl-C ends the listening; a second one does not wait for the last words
      std::signal(SIGINT, [](int) { if (stop_requested.exchange(1)) { ConsoleText::restore(); std::_Exit(130); } });
    std::signal(SIGTERM, on_interrupt);
#ifdef SIGBREAK
    std::signal(SIGBREAK, on_interrupt);
#endif
#ifdef SIGHUP
    std::signal(SIGHUP, [](int) { std::_Exit(130); });
#endif
    if (std::getenv("MULTIMODAL_MCP_CALL")) {  // `multimodal mcp` started this run
      std::thread([] {
        char byte;
#ifdef _WIN32
        while (_read(0, &byte, 1) > 0) {}
#else
        while (read(0, &byte, 1) > 0) {}
#endif
        on_interrupt(0);
      }).detach();
    }
    const auto home = multimodal_home();
    const auto files = release_files_dir(home);
    if (options.command == "list") {
      if (iphone::requested(options.device)) render_catalog(catalog, home, files, options, iphone::phone_files(options.device, home));
      else render_catalog(catalog, home, files, options);
      return 0;
    }
    // Upscalers also take folders and "-o folder/".
    const auto* named = options.command == "run" ? catalog.find(parse_model(options.model).first) : nullptr;
    const bool then_upscale = named && named->kind == "image" &&
        std::any_of(options.params.begin(), options.params.end(), [](const auto& param) { return param.name == "upscaler"; });
    const bool recordings = options.command == "run" && !options.positional.empty() &&
        (!options.more.empty() || only_ending(utf8_path(options.output)) || recording_list(utf8_path(options.positional)) ||
         (named && named->route == "/v1/images/upscale"));
    const int result = then_upscale ? run_then_upscale(catalog, options, *named, home, files)
                       : recordings ? run_recordings(catalog, options, home, files)
                                    : run_model(catalog, options, home, files);
#ifdef MM_HAVE_SERVE
    if (!result && !interrupted() && open_after_run(options)) start_playground();
#endif
    return result;
  } catch (const CliError& ex) {
    diagnostic(ex.what(), ex.hint);
    return ex.code;
  } catch (const DownloadError& ex) {
    diagnostic(ex.what(), ex.hint);
    return ex.interrupted || interrupted() ? 130 : 3;
  } catch (const RunnerError& ex) {
    diagnostic(interrupted() ? "interrupted" : ex.what(),
               interrupted() ? "run the command again to retry" :
               ex.hint.empty() ? "check the runner installation and log" : ex.hint,
               interrupted() ? fs::path{} : ex.log_path);
    return interrupted() ? 130 : 4;
  } catch (const std::exception& ex) {
    diagnostic(interrupted() ? "interrupted" : ex.what(),
               interrupted() ? "run the command again to retry" : "check the catalog, inputs and MULTIMODAL_HOME");
    return interrupted() ? 130 : 1;
  }
}
