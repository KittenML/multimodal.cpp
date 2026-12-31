// What the upscaler finds wrong with a request only when it runs it is answered as the caller's mistake, not as a server
// error. The weights are a small network of zeros.
#include "host.h"
#include "png_encode.h"

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>

using namespace std::chrono_literals;

struct Result final : vc::Sink {
  std::promise<int> done;
  std::future<int> status = done.get_future();
  void on_headers(const vc::json&) override {}
  void on_audio(std::string&&, bool, int64_t) override {}
  void on_event(const vc::json&) override {}
  void on_done(int code, vc::json) override { done.set_value(code); }
};

// SRVGGNetCompact with one inner convolution.
static bool write_model(const std::string& path) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({size_t(8) << 20, nullptr, false}), &ggml_free);
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
  gguf_set_val_str(file.get(), "general.architecture", "realesrgan");
  gguf_set_val_str(file.get(), "realesrgan.network", "srvgg");
  gguf_set_val_u32(file.get(), "realesrgan.scale", 4);
  gguf_set_val_u32(file.get(), "realesrgan.convs", 1);
  const auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
    ggml_tensor* t = ggml_new_tensor(context.get(), GGML_TYPE_F32, int(shape.size()), shape.data());
    ggml_set_name(t, name.c_str());
    std::memset(t->data, 0, ggml_nbytes(t));
    gguf_add_tensor(file.get(), t);
  };
  for (int i = 0; i <= 2; ++i) {
    const int64_t inputs = i == 0 ? 3 : 64, outputs = i == 2 ? 48 : 64;
    add("body." + std::to_string(2 * i) + ".weight", {3, 3, inputs, outputs});
    add("body." + std::to_string(2 * i) + ".bias", {outputs});
    if (i <= 1) add("body." + std::to_string(2 * i + 1) + ".weight", {64});
  }
  return gguf_write_to_file(file.get(), path.c_str(), false);
}

int main() {
  ggml_backend_load_all();
  if (!ggml_backend_dev_by_name("CPU")) return std::getenv("MM_REQUIRE_REAL_ESRGAN_CPU") ? 1 : 77;
  const auto folder = std::filesystem::temp_directory_path() / "mm-upscale-errors-test";
  std::filesystem::create_directories(folder);
  const auto path = (folder / "srvgg.gguf").string();
  if (!write_model(path)) return std::printf("FAIL: cannot write %s\n", path.c_str()), 1;

  std::string error;
  auto host = vc::Host::create({{"models", {{{"name", "m"}, {"backend", "real-esrgan"}, {"assets", {{"model", path}}},
                                             {"options", {{"device", "CPU"}}}}}}},
                               &error);
  if (!host) return std::printf("FAIL: %s\n", error.c_str()), 1;

  const std::vector<uint8_t> pixels(4 * 4 * 3, 128);
  const std::string picture = vc::encode_png(pixels.data(), 4, 4, 3, 8);
  const auto answer = [&](const vc::json& settings, const std::string& video = {}) {
    auto result = std::make_shared<Result>();
    vc::MediaParams p;
    p.model = "m";
    p.settings = settings;
    if (video.empty()) p.reference = picture;
    else p.video = video;
    uint64_t id = 0;
    if (const auto refused = host->submit_media(std::move(p), "upscale", result, &id)) return refused.status;
    return result->status.wait_for(30s) == std::future_status::ready ? result->status.get() : -1;
  };

  int failures = 0;
  const auto expect = [&](const char* what, int status, int wanted) {
    if (status == wanted) return;
    std::printf("FAIL: %s: status %d, expected %d\n", what, status, wanted);
    ++failures;
  };
  expect("a small picture", answer(vc::json::object()), MM_OK);
  expect("a padding wider than the picture", answer({{"pre_pad", 1024}}), MM_ERR_INVALID_REQUEST);
  expect("an outscale that leaves no pixel", answer({{"outscale", 0.001}}), MM_ERR_INVALID_REQUEST);
  expect("a file that is no video", answer(vc::json::object(), "not a video"), MM_ERR_INVALID_REQUEST);
  host.reset();
  std::filesystem::remove_all(folder);
  if (!failures) std::puts("upscale errors ok");
  return failures != 0;
}
