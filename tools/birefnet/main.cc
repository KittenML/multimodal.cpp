// birefnet: PNG pictures in, alpha masks out, and the measurement loop (load, first request, latency, throughput,
// memory). One request is decoded RGB -> alpha mask at the picture's size; PNG files are read before the clock starts.
//
//   birefnet --model m.gguf [--device cpu|cuda|metal] [--threads N] [--tile N] [--quant q8_0|q4_0] [--out DIR] [--rgba] [--raw DIR]
//            [--requests N] [--concurrency N] picture.png...

#include <ggml-backend.h>
#include <png.h>
#ifdef __APPLE__
#include <sys/resource.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "birefnet.h"

namespace {

struct Picture {
  std::string name;
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;
};

Picture read_png(const std::string& path) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_file(&image, path.c_str())) throw std::runtime_error("cannot read " + path);
  image.format = PNG_FORMAT_RGB;
  Picture picture{path.substr(path.find_last_of('/') + 1), int(image.width), int(image.height), {}};
  picture.name = picture.name.substr(0, picture.name.find_last_of('.'));
  picture.rgb.resize(PNG_IMAGE_SIZE(image));
  if (!png_image_finish_read(&image, nullptr, picture.rgb.data(), 0, nullptr)) throw std::runtime_error("bad " + path);
  return picture;
}

void write_output(const std::string& path, const Picture& picture, const std::vector<uint8_t>& mask, bool rgba) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = png_uint_32(picture.width);
  image.height = png_uint_32(picture.height);
  image.format = rgba ? PNG_FORMAT_RGBA : PNG_FORMAT_GRAY;
  std::vector<uint8_t> cutout;
  if (rgba) {
    cutout.resize(PNG_IMAGE_SIZE(image));
    for (size_t i = 0; i < mask.size(); ++i) {
      std::memcpy(cutout.data() + 4 * i, picture.rgb.data() + 3 * i, 3);
      cutout[4 * i + 3] = mask[i];
    }
  }
  const uint8_t* pixels = rgba ? cutout.data() : mask.data();
  if (!png_image_write_to_file(&image, path.c_str(), 0, pixels, 0, nullptr))
    throw std::runtime_error("cannot write " + path);
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double peak_rss_mib() {
#ifdef __APPLE__
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return double(usage.ru_maxrss) / 1048576;  // bytes on macOS
#endif
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024;
  return 0;
}

ggml_backend_t make_backend(bool gpu, int threads) {
  ggml_backend_dev_t device = ggml_backend_dev_by_type(gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU);
  if (!device) throw std::runtime_error("no such device in the ggml build");
  ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
  if (!backend) throw std::runtime_error("cannot start the backend");
  auto* set_threads = reinterpret_cast<void (*)(ggml_backend_t, int)>(
      ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
  if (set_threads) set_threads(backend, threads);
  return backend;
}

}  // namespace

int main(int argc, char** argv) try {
  const double start = now_ms();
  std::string model_path, out_dir, raw_dir;
  vc::media::BirefnetOptions options;
  options.tile = 0;
  int threads = int(std::thread::hardware_concurrency()), requests = 0, concurrency = 1;
  bool profile = false, rgba = false;
  std::vector<std::string> inputs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&] {
      if (++i >= argc) throw std::runtime_error(a + " needs a value");
      return std::string(argv[i]);
    };
    if (a == "--model") model_path = value();
    else if (a == "--device") {
      const std::string d = value();
      if (d != "cpu" && d != "cuda" && d != "metal") throw std::runtime_error("--device takes cpu, cuda or metal");
      options.gpu = d != "cpu";
    } else if (a == "--f32-math") options.f32_math = true;
    else if (a == "--threads") threads = std::stoi(value());
    else if (a == "--tile") options.tile = std::stoi(value());
    else if (a == "--quant") {
      const std::string q = value();
      if (q != "q8_0" && q != "q4_0") throw std::runtime_error("--quant takes q8_0 or q4_0");
      options.quant = q == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    } else if (a == "--out") out_dir = value();
    else if (a == "--rgba") rgba = true;
    else if (a == "--raw") raw_dir = value();
    else if (a == "--requests") requests = std::stoi(value());
    else if (a == "--concurrency") concurrency = std::stoi(value());
    else if (a == "--profile") profile = true;
    else inputs.push_back(a);
  }
  if (rgba && out_dir.empty()) throw std::runtime_error("--rgba requires --out DIR");
  // Larger tiles save copies putting the pieces back together: 77 ms at 4096 and 71 ms at 16384 or 32768 on an RTX 4090
  // at the same memory. The CUDA kernel takes at most 65535 pixels a step.
  if (options.tile == 0) options.tile = options.gpu ? 32768 : 4096;
  options.threads = threads;
  if (model_path.empty() || inputs.empty() || concurrency < 1 || options.tile < 1 || (options.gpu && options.tile > 65535)) {
    std::fprintf(stderr, "usage: birefnet --model m.gguf [options] picture.png...\n");
    return 2;
  }
  if (const char* dir = std::getenv("BIREFNET_GGML_DIR"))
    ggml_backend_load_all_from_path(dir);
  else
    ggml_backend_load_all();

  std::vector<Picture> pictures;
  for (const auto& path : inputs) pictures.push_back(read_png(path));

  const double load_start = now_ms();
  std::vector<ggml_backend_t> backends{make_backend(options.gpu, threads)};
  vc::media::BirefnetModel model(model_path, backends[0], options);
  std::vector<std::unique_ptr<vc::media::BirefnetSession>> sessions;
  sessions.push_back(std::make_unique<vc::media::BirefnetSession>(model, backends[0]));
  const double load_ms = now_ms() - load_start;

  const double first_start = now_ms();
  auto mask = sessions[0]->mask(pictures[0].rgb.data(), pictures[0].width, pictures[0].height);
  const double first_ms = now_ms() - first_start;
  const double cold_ms = now_ms() - start;  // main() to the first mask
  std::fprintf(stderr, "first mask\n");     // the driver times process start to this line

  // Masks and raw probabilities of every picture, for comparison with the publisher.
  for (const auto& p : pictures) {
    if (out_dir.empty() && raw_dir.empty()) break;
    if (!raw_dir.empty()) {
      const auto probability = sessions[0]->forward(vc::media::birefnet_pixels(p.rgb.data(), p.width, p.height));
      std::ofstream raw(raw_dir + "/" + p.name + ".f32", std::ios::binary);
      raw.write(reinterpret_cast<const char*>(probability.data()), std::streamsize(probability.size() * sizeof(float)));
    }
    if (!out_dir.empty())
      write_output(out_dir + "/" + p.name + ".png", p, sessions[0]->mask(p.rgb.data(), p.width, p.height), rgba);
  }

  if (profile) {
    std::vector<std::pair<double, std::string>> kinds;
    double sum = 0;
    const auto first = vc::media::birefnet_pixels(pictures[0].rgb.data(), pictures[0].width, pictures[0].height);
    for (const auto& [kind, ms] : sessions[0]->profile(first)) kinds.emplace_back(ms, kind), sum += ms;
    std::sort(kinds.rbegin(), kinds.rend());
    std::fprintf(stderr, "node by node: %.1f ms\n", sum);
    for (size_t i = 0; i < kinds.size() && i < 30; ++i)
      std::fprintf(stderr, "%9.1f ms %5.1f%%  %s\n", kinds[i].first, 100 * kinds[i].first / sum, kinds[i].second.c_str());
  }

  std::vector<double> latency;
  double wall_s = 0;
  if (requests > 0) {
    while (int(sessions.size()) < concurrency) {
      backends.push_back(make_backend(options.gpu, threads));
      sessions.push_back(std::make_unique<vc::media::BirefnetSession>(model, backends.back()));
    }
    for (int i = 0; i < concurrency; ++i)  // one untimed request per session
      sessions[size_t(i)]->mask(pictures[0].rgb.data(), pictures[0].width, pictures[0].height);
    latency.resize(size_t(requests));
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    const double begin = now_ms();
    for (int w = 0; w < concurrency; ++w)
      workers.emplace_back([&, w] {
        for (int r = next++; r < requests; r = next++) {
          const Picture& p = pictures[size_t(r) % pictures.size()];
          const double t = now_ms();
          sessions[size_t(w)]->mask(p.rgb.data(), p.width, p.height);
          latency[size_t(r)] = now_ms() - t;
        }
      });
    for (auto& worker : workers) worker.join();
    wall_s = (now_ms() - begin) / 1000;
  }

  std::printf("{\"load_ms\":%.1f,\"first_ms\":%.1f,\"cold_ms\":%.1f,\"concurrency\":%d,\"threads\":%d,\"tile\":%d,"
              "\"weights_mib\":%.1f,\"working_mib\":%.1f,\"peak_rss_mib\":%.1f,\"images_per_s\":%.4f,\"latency_ms\":[",
              load_ms, first_ms, cold_ms, concurrency, threads, options.tile, double(model.weight_bytes()) / 1048576,
              double(sessions[0]->working_bytes()) / 1048576, peak_rss_mib(), wall_s > 0 ? requests / wall_s : 0.0);
  for (size_t i = 0; i < latency.size(); ++i) std::printf("%s%.1f", i ? "," : "", latency[i]);
  std::printf("]}\n");
  sessions.clear();
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "birefnet: %s\n", e.what());
  return 1;
}
