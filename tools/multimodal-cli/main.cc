// multimodal-cli: drive one model through the multimodal.h C ABI (bring-up, golden checks, smoke runs).
//
//   multimodal-cli --model kitten2 --pack models/kitten-tts-2 --device-kind cuda --text "Hello" --voice Bruno
//                --seed 7 --stream false --format pcm --output out.pcm
//   multimodal-cli --model stub-tts --text "Hello" --output out.pcm
//   multimodal-cli --model stub-asr --audio in.pcm --pcm-rate 16000
//   multimodal-cli --model whisper-turbo --audio in.f32 --pcm-rate 16000 --pcm-format f32
//   multimodal-cli --build-info | --model M [--pack P] --list-voices | --info
//
// Requests mirror kitten-tts-native exactly (speed 1.0, default speech mode, the voice prepared before the first
// request, seed via MM_REQ_SEED), so a kitten2 seeded complete-mode run is byte-comparable with it.
#include "models/cohere_asr/language.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "multimodal.h"

namespace {
namespace fs = std::filesystem;

struct CliError {
  std::string message;
  int exit_code;
};
[[noreturn]] void die(const std::string& msg, int code = 1) {
  throw CliError{msg, code};
}

void check(int32_t rc, const mm_error& err, const char* what) {
  if (rc == MM_OK) return;
  const std::string_view message(err.message);
  if (message == "g2p helper processes are not available on Android below API 28") {
    die("This Android build cannot run Kokoro text input.\n"
        "Rebuild with -DANDROID_PLATFORM=android-28 using the Android Kokoro guide.");
  }
  if (rc == MM_ERR_NO_BACKEND && !message.empty()) {
    die(std::string(message) + "\nCheck --device-kind and the build guide for your hardware.");
  }
  if (!message.empty()) die(std::string(message));
  die(std::string(what) + " failed (" + mm_error_lookup(rc)->code + ")");
}

template <typename T>
T integer(std::string_view input, std::string_view name, T minimum) {
  T value{};
  const auto result = std::from_chars(input.data(), input.data() + input.size(), value);
  if (result.ec != std::errc{} || result.ptr != input.data() + input.size() || value < minimum)
    die(std::string(name) + " must be an integer of at least " + std::to_string(minimum), 2);
  return value;
}

// Reserve a unique sibling directory so the final rename stays on the same filesystem.
// The final path is untouched until the terminal event and the last write both succeed.
class OutputFile {
 public:
  explicit OutputFile(const std::string& destination) : destination_(fs::path(destination)) {
    if (!destination_.has_filename()) die("--output must name a file", 2);
  }
  ~OutputFile() {
    std::error_code ignored;
    if (stream_.is_open()) stream_.close();
    if (!staging_.empty()) {
      fs::remove(staging_ / "output", ignored);
      fs::remove(staging_, ignored);
    }
  }

  std::ofstream& open() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int index = 0; index < 32; ++index) {
      auto candidate = destination_.parent_path() /
                       (".multimodal-" + std::to_string(nonce) + "-" + std::to_string(index));
      std::error_code error;
      if (fs::create_directory(candidate, error)) {
        staging_ = std::move(candidate);
        stream_.open(staging_ / "output", std::ios::binary);
        if (!stream_) die("Cannot write " + destination_.string());
        return stream_;
      }
      if (error) die("Cannot create an output file beside " + destination_.string() + ": " + error.message());
    }
    die("Cannot reserve an output file beside " + destination_.string());
  }

  void publish(bool streaming_wav) {
    stream_.close();
    if (!stream_) die("Writing " + destination_.string() + " failed");
    if (streaming_wav) finish_streaming_wav();
    std::error_code error;
    fs::rename(staging_ / "output", destination_, error);
    if (error) die("Cannot save " + destination_.string() + ": " + error.message());
  }

 private:
  void finish_streaming_wav() {
    const auto path = staging_ / "output";
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    char header[44];
    if (!file.read(header, sizeof header)) die("Cannot read the completed WAV header");
    constexpr char unknown_length[] = "\xff\xff\xff\xff";
    if (std::memcmp(header, "RIFF", 4) != 0 ||
        std::memcmp(header + 4, unknown_length, 4) != 0) return;
    // Streaming PCM encoders write this header before the request's length is known.
    if (std::memcmp(header + 8, "WAVEfmt ", 8) != 0 ||
        std::memcmp(header + 16, "\x10\x00\x00\x00", 4) != 0 ||
        std::memcmp(header + 36, "data", 4) != 0 ||
        std::memcmp(header + 40, unknown_length, 4) != 0)
      die("Cannot finalize the streamed WAV header");
    const auto bytes = fs::file_size(path);
    if (bytes - 8 >= std::numeric_limits<uint32_t>::max()) die("WAV output exceeds the RIFF size limit");
    const auto length = [&](std::streamoff offset, uint32_t value) {
      char encoded[4];
      for (int i = 0; i < 4; ++i) encoded[i] = static_cast<char>((value >> (8 * i)) & 0xffu);
      file.seekp(offset);
      file.write(encoded, sizeof encoded);
    };
    length(4, static_cast<uint32_t>(bytes - 8));
    length(40, static_cast<uint32_t>(bytes - sizeof header));
    file.close();
    if (!file) die("Cannot write the completed WAV header");
  }

  fs::path destination_;
  fs::path staging_;
  std::ofstream stream_;
};

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) die("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
    std::cout << "Usage: multimodal-cli --model MODEL [--pack PATH] --text TEXT [--output FILE] [--report FILE]\n"
              << "       multimodal-cli --model MODEL [--pack PATH] --audio FILE [--pcm-rate HZ]\n"
              << "       multimodal-cli --model MODEL [--pack PATH] --info | --list-voices\n"
              << "       multimodal-cli --build-info\n";
    return 0;
  }
  std::map<std::string, std::string> a;
  std::vector<std::string> flags;
  constexpr std::string_view options_with_values[] = {
    "--model", "--pack", "--device-kind", "--device", "--lanes", "--lane", "--options", "--mode", "--output",
    "--language", "--control", "--repeat", "--report", "--audio", "--pcm-rate", "--pcm-format", "--text",
    "--text-file", "--voice", "--format", "--stream", "--seed",
  };
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) die("unexpected argument " + k, 2);
    if (k == "--build-info" || k == "--list-voices" || k == "--info" || k == "--no-normalize" || k == "--lab") {
      flags.push_back(k);
      continue;
    }
    if (std::find(std::begin(options_with_values), std::end(options_with_values), k) == std::end(options_with_values))
      die("Unknown option " + k + ". Run multimodal-cli --help for usage.", 2);
    if (i + 1 >= argc || (k != "--text" && std::string_view(argv[i + 1]).starts_with("--")))
      die("Missing value for " + k, 2);
    a[k] = argv[++i];
  }
  auto has = [&](const char* f) { return std::find(flags.begin(), flags.end(), f) != flags.end(); };
  auto get = [&](const char* k) -> std::optional<std::string> {
    auto it = a.find(k);
    return it == a.end() ? std::nullopt : std::optional<std::string>(it->second);
  };
  if (has("--build-info")) {
    std::cout << mm_build_info() << "\n";
    return 0;
  }
  const auto model_name = get("--model");
  if (!model_name) die("--model is required", 2);

  const auto format = get("--format").value_or("pcm");
  if (format != "wav" && format != "pcm" && format != "f32") die("--format must be wav, pcm, or f32", 2);
  const auto stream_option = get("--stream").value_or("true");
  if (stream_option != "true" && stream_option != "false") die("--stream must be true or false", 2);
  const auto repeat = integer<int>(get("--repeat").value_or("1"), "--repeat", 1);
  const auto seed = get("--seed");
  const auto seed_value = seed ? integer<uint64_t>(*seed, "--seed", 0) : 0;
  const auto output = get("--output");
  const auto report_path = get("--report");
  if (output && report_path) {
    std::error_code error;
    if (fs::weakly_canonical(fs::absolute(*output)) == fs::weakly_canonical(fs::absolute(*report_path)) ||
        fs::equivalent(*output, *report_path, error))
      die("--output and --report must refer to different files", 2);
  }

  const auto language = get("--language");
  const bool cohere = *model_name == "cohere-transcribe-2.0" || *model_name == "cohere-transcribe-2.0-nano";
  if (cohere && language && !mm_cohere_asr::valid_language(*language))
    die("invalid --language for Cohere Transcribe 2.0, use auto or a supported language code", 2);
  if (std::string mode, align_text; cohere) {
    if (const auto control = get("--control")) {
      if (const auto error = mm_cohere_asr::control_error(control->c_str(), &mode, &align_text); !error.empty())
        die("invalid --control: " + error, 2);
      if (!align_text.empty()) die("invalid --control: align_text needs word timestamps from multimodal-server", 2);
    }
  }

  mm_engine_config cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = MM_ABI_VERSION;
  const std::string dk = get("--device-kind").value_or("auto");
  if (dk != "auto" && dk != "cpu" && dk != "cuda" && dk != "hip" && dk != "metal" && dk != "vulkan")
    die("--device-kind must be auto, cpu, cuda, hip, metal, or vulkan", 2);
  cfg.device_kind = dk == "cuda" ? MM_DEVICE_CUDA : dk == "hip" ? MM_DEVICE_HIP
                  : dk == "cpu" ? MM_DEVICE_CPU : dk == "metal" ? MM_DEVICE_METAL
                  : dk == "vulkan" ? MM_DEVICE_VULKAN : MM_DEVICE_AUTO;
  cfg.device = integer<int>(get("--device").value_or("0"), "--device", 0);
  const auto lanes = get("--lanes");
  const auto lane = get("--lane");
  cfg.lanes_json = lanes ? lanes->c_str() : nullptr;
  cfg.lane = lane ? lane->c_str() : nullptr;
  if (has("--lab")) cfg.flags |= MM_CFG_LAB;
  mm_engine* engine = nullptr;
  mm_error err{};
  check(mm_engine_create(&cfg, &engine, &err), err, "Engine setup");
  std::unique_ptr<mm_engine, decltype(&mm_engine_destroy)> engine_owner(engine, &mm_engine_destroy);

  mm_model_desc desc{};
  desc.struct_size = sizeof(desc);
  desc.name = model_name->c_str();
  const auto pack = get("--pack");
  const auto options = get("--options");
  const auto mode = get("--mode");
  desc.pack = pack ? pack->c_str() : nullptr;
  desc.options_json = options ? options->c_str() : nullptr;
  desc.mode = mode ? mode->c_str() : nullptr;
  mm_model_id model = 0;
  const auto t0 = std::chrono::steady_clock::now();
  check(mm_model_load(engine, &desc, &model, &err), err, "Model loading");
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  mm_model_info info{};
  info.struct_size = sizeof(info);
  if (mm_model_info_get(engine, model, &info) != MM_OK) die("mm_model_info_get failed");

  if (has("--info") || has("--list-voices")) {
    std::vector<char> buf(1 << 20);
    size_t len = 0;
    const int32_t rc = has("--info") ? mm_models_json(engine, buf.data(), buf.size(), &len)
                                     : mm_voices_json(engine, model, buf.data(), buf.size(), &len);
    if (rc != MM_OK) die("listing failed: status " + std::to_string(rc));
    std::cout << buf.data() << "\n";
    return 0;
  }

  const auto control = get("--control");
  std::ofstream report;
  if (report_path) {
    report.open(*report_path, std::ios::trunc);
    if (!report) die("cannot write " + *report_path);
  }

  // Request inputs (built once; the same request is submitted `repeat` times, as kitten-tts-native --repeat).
  std::string text, audio;
  mm_audio_input audio_input = MM_AUDIO_IN_ENCODED;
  int audio_rate = 0;
  mm_voice_id voice = MM_INVALID_ID;
  if (info.task == MM_TASK_ASR) {
    const auto audio_path = get("--audio");
    if (!audio_path) die("--audio is required for an ASR model", 2);
    audio = read_file(*audio_path);
    const auto rate = get("--pcm-rate");
    const auto pcm_format = get("--pcm-format");
    if (pcm_format && !rate) die("--pcm-format requires --pcm-rate", 2);
    if (rate) {
      if (pcm_format && *pcm_format != "s16" && *pcm_format != "f32") die("--pcm-format must be s16 or f32", 2);
      audio_input = pcm_format == "f32" ? MM_AUDIO_IN_PCM_F32 : MM_AUDIO_IN_PCM_S16;
      audio_rate = integer<int>(*rate, "--pcm-rate", 1);
    }
  } else {
    if (auto t = get("--text")) text = *t;
    else if (auto f = get("--text-file")) text = read_file(*f);
    else die("--text or --text-file is required", 2);
    if (auto v = get("--voice")) {
      check(mm_voice_lookup(engine, model, v->c_str(), &voice, &err), err, "mm_voice_lookup");
      (void)mm_voice_prepare(engine, voice, nullptr);  // as kitten-tts-native: prepare before the request
    }
  }

  int32_t status = MM_OK;
  mm_error terminal{};
  std::optional<OutputFile> destination;
  if (output) destination.emplace(*output);
  for (int iter = 0; iter < repeat && status == MM_OK; ++iter) {
    auto* out = destination && iter == repeat - 1 ? &destination->open() : nullptr;
    uint64_t id = 0;
    const auto start = std::chrono::steady_clock::now();
    if (info.task == MM_TASK_ASR) {
      mm_asr_params p{};
      p.struct_size = sizeof(p);
      p.model = model;
      p.audio = audio.data();
      p.audio_len = audio.size();
      p.input = audio_input;
      p.sample_rate = audio_rate;
      p.language = language ? language->c_str() : nullptr;
      p.control_json = control ? control->c_str() : nullptr;
      check(mm_asr_submit(engine, &p, &id, &err), err, "mm_asr_submit");
    } else {
      mm_tts_params p{};
      p.struct_size = sizeof(p);
      p.model = model;
      p.text = text.c_str();
      p.text_len = text.size();
      p.voice = voice;
      p.speed = 1.0;
      p.format = format == "wav" ? MM_FORMAT_WAV : format == "f32" ? MM_FORMAT_F32 : MM_FORMAT_PCM;
      p.output = stream_option == "false" ? MM_OUTPUT_COMPLETE : MM_OUTPUT_STREAM;
      p.control_json = control ? control->c_str() : nullptr;
      p.language = language ? language->c_str() : nullptr;
      if (seed) {
        p.seed = seed_value;
        p.flags |= MM_REQ_SEED;
      }
      if (has("--no-normalize")) p.flags |= MM_REQ_NORMALIZE_OFF;
      check(mm_tts_submit(engine, &p, &id, &err), err, "mm_tts_submit");
    }
    double first_ms = -1;
    uint64_t bytes = 0;
    int64_t samples = 0;
    bool done = false;
    while (!done) {
      mm_event ev[16];
      int32_t n = 0;
      if (mm_poll(engine, ev, 16, 100, &n) != MM_OK) die("mm_poll failed");
      for (int32_t i = 0; i < n; ++i) {
        if (ev[i].id != id) continue;
        if (ev[i].kind == MM_EVENT_AUDIO) {
          if (first_ms < 0 && ev[i].data_len)
            first_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
          if (out) out->write(reinterpret_cast<const char*>(ev[i].data), std::streamsize(ev[i].data_len));
          bytes += ev[i].data_len;
          samples += ev[i].samples;
        } else if (ev[i].kind == MM_EVENT_TRANSCRIPT) {
          if (iter == repeat - 1) {
            std::ostringstream segment;
            segment << "[" << ev[i].t0_ms << "-" << ev[i].t1_ms << " ms] " << (ev[i].text ? ev[i].text : "") << "\n";
            std::cout << segment.str();
            if (out) *out << segment.str();
          }
        } else if (ev[i].kind == MM_EVENT_DONE) {
          done = true;
          status = ev[i].status;
          if (ev[i].error) terminal = *ev[i].error;
        }
      }
      mm_events_release(engine, ev, n);
    }
    (void)mm_release(engine, id);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double audio_seconds = info.sample_rate > 0 ? double(samples) / info.sample_rate : 0;
    if (report.is_open()) {
      report << "{\"model\":\"" << info.name << "\",\"iteration\":" << iter + 1 << ",\"status\":" << status
             << ",\"bytes\":" << bytes << ",\"samples\":" << samples << ",\"first_audio_ms\":" << first_ms
             << ",\"elapsed_s\":" << elapsed << ",\"rtf\":" << (audio_seconds > 0 ? elapsed / audio_seconds : -1)
             << ",\"load_s\":" << load_s << "}\n";
      report.flush();
      if (!report) die("Writing " + *report_path + " failed");
    }
    if (status != MM_OK || iter != repeat - 1) continue;
    if (info.task == MM_TASK_TTS && !bytes) die("The request completed without producing audio.");
    if (out) destination->publish(info.task == MM_TASK_TTS && format == "wav" && stream_option == "true");
    if (out || info.task == MM_TASK_TTS) {
      if (out) std::cerr << "Saved " << *output << ". ";
      std::cerr << info.name << " on " << info.lane << ", " << std::fixed << std::setprecision(2);
      if (info.task == MM_TASK_TTS) std::cerr << audio_seconds << " s of audio generated in ";
      std::cerr << elapsed << " s.\n";
    }
  }
  if (status != MM_OK) check(status, terminal, "Request");
  return 0;
} catch (const CliError& error) {
  std::cerr << "Error: " << error.message << '\n';
  return error.exit_code;
} catch (const std::exception& error) {
  std::cerr << "Error: " << error.what() << '\n';
  return 1;
}
