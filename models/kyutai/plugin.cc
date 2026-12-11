// Kyutai TTS 1.6B supports English and French.
// The plugin selects a backend that implements vc::ModelInstance.
#include <string>

#include "backend.h"
#include "vc/registry.h"

namespace {

class KyutaiPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "kyutai"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const std::string want = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    for (const vc::kyutai::BackendEntry* b = vc::kyutai::kBackends; b->backend; ++b) {
      if (want.empty() ? b->device_kind == ctx.device_kind : want == b->backend) return b->load(ctx, out);
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND,
                             "kyutai-tts: backend '" + want + "' is not compiled into this build", "backend");
  }
};

}  // namespace

MM_DECLARE_PLUGINS(kyutai) {
  static KyutaiPlugin plugin;
  registry.add(&plugin);
}
