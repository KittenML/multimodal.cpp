// Registration of "chatterbox-turbo" for builds where models/turbo/cpu/CMakeLists.txt defines mm_model_turbo (the
// turbo-cuda layout variant). With the shared models/turbo/plugin.cc this file is not compiled.
#include <string>

#include "../backend.h"
#include "vc/registry.h"

namespace {

class TurboCpuPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "chatterbox-turbo"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    return vc::turbo::load_cpu(ctx, out);
  }
};

}  // namespace

MM_DECLARE_PLUGINS(turbo) {
  static TurboCpuPlugin plugin;
  registry.add(&plugin);
}
