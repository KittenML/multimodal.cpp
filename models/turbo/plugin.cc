// models/turbo/plugin.cc: the "chatterbox-turbo" plugin (Chatterbox Turbo text-to-speech, the pinned reference's
// ChatterboxTurboTTS.generate() semantics). SHARED by the turbo-cpu, turbo-cuda and turbo-hip lanes
// (lanes/TURBO-PLUGIN-LAYOUT.md); byte-identical in the three lane branches. It only picks the backend; each
// backend implements vc::ModelInstance itself.
#include <string>

#include "backend.h"
#include "vc/gguf_fallback.h"
#include "vc/registry.h"
#include "../../core/src/registry/json_lite.h"

#ifdef MM_TURBO_HAS_CLONE
namespace vc::turbo {
Status load_clone(const LoadContext& ctx, bool sentence_streaming, std::unique_ptr<ModelInstance>* out);
}
#endif

namespace {

class TurboPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "chatterbox-turbo"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &options, &error) || !options.is_object())
      return vc::Status::Error(MM_ERR_INVALID_REQUEST, "invalid Chatterbox Turbo options: " + error, "options");
    if (const auto* option = options.get("onnx_clone")) {
      if (!option->is_bool())
        return vc::Status::Error(MM_ERR_INVALID_REQUEST, "onnx_clone must be a boolean", "onnx_clone");
      if (option->b) {
#ifdef MM_TURBO_HAS_CLONE
        const auto* streaming = options.get("sentence_streaming");
        if (streaming && !streaming->is_bool())
          return vc::Status::Error(MM_ERR_INVALID_REQUEST, "sentence_streaming must be a boolean", "sentence_streaming");
        return vc::turbo::load_clone(ctx, streaming && streaming->b, out);
#else
        return vc::Status::Error(MM_ERR_NO_BACKEND, "this build lacks the Chatterbox Turbo ONNX clone SDK", "onnx_clone");
#endif
      }
    }
    // The hand-tuned routes read F32, F16, Q8_0 and I32 tensors; BF16, Q4_K and the like go through the GGML graph route.
    const bool native_float_packs = ctx.device_kind == MM_DEVICE_CUDA || ctx.device_kind == MM_DEVICE_HIP;
    vc::Status fallback;
    if (vc::load_graph_fallback(ctx, {0, 1, 8, 26}, "chatterbox-turbo", "chatterbox-turbo-ggml", &fallback, out,
                               native_float_packs ? std::initializer_list<uint32_t>{}
                                                  : std::initializer_list<uint32_t>{8}))
      return fallback;
    const std::string want = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    for (const vc::turbo::BackendEntry* b = vc::turbo::kBackends; b->backend; ++b) {
      if (want.empty() ? b->device_kind == ctx.device_kind : want == b->backend) return b->load(ctx, out);
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND,
                             "chatterbox-turbo: backend '" + want + "' is not compiled into this build", "backend");
  }
};

}  // namespace

MM_DECLARE_PLUGINS(turbo) {
  static TurboPlugin plugin;
  registry.add(&plugin);
}
