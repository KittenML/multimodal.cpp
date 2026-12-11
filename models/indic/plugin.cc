// IndicConformer 600M multilingual supports offline recognition with a CTC or RNNT head per request across 22 languages.
// The plugin selects a backend that implements vc::ModelInstance.
#include <string>

#include "backend.h"
#include "vc/registry.h"

namespace {

class IndicPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "indic-conformer"; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return MM_CAP_ASR; }
#if defined(MM_INDIC_HAS_GGML)
  bool supports_metal() const override { return true; }  // the ggml backend (lanes.json "metal" default)
#endif
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const std::string want = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    for (const vc::indic::BackendEntry* b = vc::indic::kBackends; b->backend; ++b) {
      if (want.empty() ? b->device_kind == ctx.device_kind : want == b->backend) return b->load(ctx, out);
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND,
                             "indic-conformer: backend '" + want + "' is not compiled into this build", "backend");
  }
};

}  // namespace

MM_DECLARE_PLUGINS(indic) {
  static IndicPlugin plugin;
  registry.add(&plugin);
}
