// engine/backend.h's language model and decoder factories on ggml: KT2N_GGML builds link this file instead of the CUDA
// or HIP backends.
#include <mutex>
#include <stdexcept>
#include <string>

#include "../engine/backend.h"
#include "device.h"
#include "kt2n/prefill.h"
#include "lm_ggml.h"
#include "render_ggml.h"

namespace kt2n::engine {
namespace {

// The language model and the decoder take turns on one device, so they share its threads.
std::shared_ptr<gg::Device> open_device(int index, int threads) {
  static std::mutex mutex;
  static std::weak_ptr<gg::Device> open[2];
  const bool metal = index >= 0;
  std::lock_guard<std::mutex> lock(mutex);
  std::shared_ptr<gg::Device> device = open[metal].lock();
  if (!device || (threads > 0 && device->threads() != threads)) {
    device = std::make_shared<gg::Device>(metal ? "metal" : "cpu", threads);
    open[metal] = device;
  }
  return device;
}

template <typename Backend, typename Make>
std::unique_ptr<Backend> guarded(std::string* err, Make make) {
  try {
    return make();
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return nullptr;
  }
}

}  // namespace

std::unique_ptr<LmBackend> make_l3_lm(const lm::Config& cfg, std::string* err) {
  return guarded<LmBackend>(err, [&] {
    gg::LmConfig config;
    config.path = cfg.engine_path;
    config.max_rows = cfg.max_rows;
    config.max_context = cfg.max_ctx;
    return gg::make_lm(open_device(cfg.device, cfg.threads), config);
  });
}

std::unique_ptr<RenderBackend> make_l7_render(const L7RenderOptions& opts, std::string* err) {
  return guarded<RenderBackend>(err, [&] {
    return gg::make_render(open_device(opts.device, opts.threads), opts.s3gen_path, GGML_TYPE_F32);
  });
}

std::unique_ptr<RenderBackend> make_l7_standin_render(int, int, int, int, std::string* err) {
  if (err) *err = "the stand-in decoder needs a CUDA or HIP build";
  return nullptr;
}

}  // namespace kt2n::engine

// Only the low-memory fit for small GPUs asks for this size.
extern "C" size_t kt2n_pf_ctx_workspace_bytes2(int, int, int, unsigned, int) { return 0; }
