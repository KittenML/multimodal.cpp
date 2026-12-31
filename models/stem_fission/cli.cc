// mm-stem-fission: the command-line form of the request. The network graph is not built yet, so a separation stops
// after the weights are bound; --check reports up to there.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>

#include "ggml-cpu.h"
#include "request.h"
#include "wav.h"
#include "weights.h"

int main(int argc, char** argv) {
  using namespace vc::stem_fission;
  constexpr const char* usage =
      "mm-stem-fission --encoder E.gguf --separator S.gguf --input SONG.wav --output DIR\n"
      "                [--stems vocals,drums,bass,other] [--quality medium|high|highest] [--check]\n";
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
      if (name == "encoder" || name == "separator" || name == "input" || name == "output") paths[name] = value;
      else fields[name] = value;
    }
    for (const char* name : {"encoder", "separator", "input"})
      if (!paths.count(name)) throw std::invalid_argument(std::string("--") + name + " is required");
    if (!check && !paths.count("output")) throw std::invalid_argument("--output is required");
    const Request request = parse_request(fields);

    std::ifstream file(paths["input"], std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open " + paths["input"]);
    const Audio audio = read_wav({std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()});
    if (audio.rate != kSampleRate)
      throw std::invalid_argument("only 44100 Hz input is supported yet: the publisher's resampler is not ported");
    const Plan plan = plan_song(audio.frames(), request.overlap);

    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
    if (!cpu) throw std::runtime_error("no CPU backend");
    const auto start = std::chrono::steady_clock::now();
    const Weights weights = load_weights(cpu.get(), paths["encoder"], paths["separator"]);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("{\"frames\":%zu,\"chunks\":%zu,\"padding\":%zu,\"weight_bytes\":%zu,\"load_ms\":%.3f}\n",
                audio.frames(), plan.chunks.size(), plan.padding, weights.bytes(), load_ms);
    if (check) return 0;
    std::fputs("mm-stem-fission: the network is not implemented yet; nothing was written\n", stderr);
    return 3;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "mm-stem-fission: %s\n%s", e.what(), usage);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mm-stem-fission: %s\n", e.what());
    return 1;
  }
}
