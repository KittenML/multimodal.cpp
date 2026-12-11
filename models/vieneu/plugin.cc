// VieNeu-TTS v3 Turbo synthesizes Vietnamese at 48 kHz mono.
// The plugin selects a backend that implements vc::ModelInstance.
#include <string>

#include "backend.h"
#include "vc/registry.h"

namespace {

class VieneuPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "vieneu-v3-turbo"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const std::string want = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    for (const vc::vieneu::BackendEntry* b = vc::vieneu::kBackends; b->backend; ++b) {
      if (want.empty() ? b->device_kind == ctx.device_kind : want == b->backend) return b->load(ctx, out);
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND,
                             "vieneu-v3-turbo: backend '" + want + "' is not compiled into this build", "backend");
  }
};

}  // namespace

MM_DECLARE_PLUGINS(vieneu) {
  static VieneuPlugin plugin;
  registry.add(&plugin);
}
