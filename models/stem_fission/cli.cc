// mm-stem-fission: the command-line form of the request. --check stops after the weights are bound.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <thread>

#include "dsp.h"
#include "ggml-backend.h"
#include "network.h"
#include "request.h"
#include "wav.h"
#include "weights.h"

int main(int argc, char** argv) {
  using namespace vc::stem_fission;
  constexpr const char* usage =
      "mm-stem-fission --encoder E.gguf --separator S.gguf --input SONG.wav --output DIR\n"
      "                [--stems vocals,drums,bass,other] [--quality medium|high|highest] [--check]\n"
      "                [--device auto|NAME] [--threads N]\n";
  std::map<std::string, std::string> fields, paths;
  bool check = false;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--check") {
        check = true;
        continue;
      }
      if (flag.rfind("--", 0) != 0 || i + 1 == argc) throw std::invalid_argument("bad argument " + flag);
      const std::string name = flag.substr(2), value = argv[++i];
      if (name == "encoder" || name == "separator" || name == "input" || name == "output" || name == "device" ||
          name == "threads")
        paths[name] = value;
      else fields[name] = value;
    }
    for (const char* name : {"encoder", "separator", "input"})
      if (!paths.count(name)) throw std::invalid_argument(std::string("--") + name + " is required");
    if (!check && !paths.count("output")) throw std::invalid_argument("--output is required");
    const Request request = parse_request(fields);

    std::ifstream file(paths["input"], std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open " + paths["input"]);
    const Audio audio = read_wav({std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()});
    if (audio.rate < 8000 || audio.rate > 192000) throw std::invalid_argument("sample rate must be 8000 to 192000 Hz");
    // A song at another rate is separated at 44100 Hz and its stems come back at its own rate and length.
    const auto convert = [](const std::vector<float>& planar, int from, int to, size_t frames) {
      const size_t n = planar.size() / kChannels;
      std::vector<float> out;
      for (int c = 0; c < kChannels; ++c) {
        std::vector<float> channel =
            resample({planar.begin() + c * n, planar.begin() + (c + 1) * n}, from, to, kSongSinc);
        if (frames) channel.resize(frames);
        out.insert(out.end(), channel.begin(), channel.end());
      }
      return out;
    };
    const std::vector<float> mixture =
        audio.rate == kSampleRate ? audio.planar : convert(audio.planar, audio.rate, kSampleRate, 0);
    const Plan plan = plan_song(mixture.size() / kChannels, request.overlap);

    if (const char* dir = std::getenv("MM_STEM_GGML_DIR")) ggml_backend_load_all_from_path(dir);
    else ggml_backend_load_all();
    const std::string device = paths.count("device") ? paths["device"] : "auto";
    ggml_backend_dev_t dev = nullptr;
    if (device == "auto") dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    else if (!(dev = ggml_backend_dev_by_name(device.c_str()))) throw std::invalid_argument("no device " + device);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) throw std::runtime_error("no device");
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(dev, nullptr),
                                                                        ggml_backend_free);
    if (!backend) throw std::runtime_error("cannot start the device");
    const int threads = paths.count("threads") ? std::stoi(paths["threads"])
                                               : int(std::max(1u, std::thread::hardware_concurrency()));
    if (threads < 1) throw std::invalid_argument("--threads must be at least 1");
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads"));
    if (set_threads) set_threads(backend.get(), threads);

    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto since = [&](std::chrono::steady_clock::time_point t) {
      return std::chrono::duration<double, std::milli>(now() - t).count();
    };
    auto start = now();
    const Weights weights = load_weights(backend.get(), paths["encoder"], paths["separator"]);
    const double load_ms = since(start);
    std::printf("{\"frames\":%zu,\"chunks\":%zu,\"padding\":%zu,\"weight_bytes\":%zu,\"load_ms\":%.3f,"
                "\"device\":\"%s\",\"threads\":%d}\n",
                audio.frames(), plan.chunks.size(), plan.padding, weights.bytes(), load_ms, ggml_backend_dev_name(dev),
                threads);
    if (check) return 0;
    Network network(weights, backend.get());
    // MM_STEM_REPEAT=N separates the song N more times first and prints each time, for measuring.
    if (const char* repeat = std::getenv("MM_STEM_REPEAT"))
      for (int i = 0; i < std::atoi(repeat); ++i) {
        start = now();
        separate_song(mixture, request, [&](const std::vector<float>& chunk) { return network.separate(chunk); });
        std::printf("{\"repeat_ms\":%.3f}\n", since(start));
      }
    network.times = {};
    start = now();
    auto stems = separate_song(mixture, request,
                               [&](const std::vector<float>& chunk) { return network.separate(chunk); });
    if (audio.rate != kSampleRate)
      for (auto& stem : stems) stem = convert(stem, kSampleRate, audio.rate, audio.frames());
    const double separate_ms = since(start);
    write_bundle(paths["output"], audio.rate, request.stems, stems);
    std::printf("{\"separate_ms\":%.3f,\"front_ms\":%.3f,\"network_ms\":%.3f,\"inverse_ms\":%.3f}\n", separate_ms,
                network.times.front_ms, network.times.network_ms, network.times.inverse_ms);
    return 0;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "mm-stem-fission: %s\n%s", e.what(), usage);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mm-stem-fission: %s\n", e.what());
    return 1;
  }
}
