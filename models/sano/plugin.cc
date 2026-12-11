// SanoTTS piper-lite uses the English amy voice at 22.05 kHz mono and requires MM_GPL=ON.
// The plugin selects a backend that implements vc::ModelInstance.
#include <string>

#include "backend.h"
#include "vc/registry.h"

namespace {

class SanoPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "sano"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override {
    return MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT |
           MM_CAP_SEEDED_DETERMINISM;
  }
  bool gpl() const override { return true; }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const std::string want = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    for (const vc::sano::BackendEntry* b = vc::sano::kBackends; b->backend; ++b) {
      if (want.empty() ? b->device_kind == ctx.device_kind : want == b->backend) return b->load(ctx, out);
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND, "sano: backend '" + want + "' is not compiled into this build",
                             "backend");
  }
};

}  // namespace

MM_DECLARE_PLUGINS(sano) {
  static SanoPlugin plugin;
  registry.add(&plugin);
}
