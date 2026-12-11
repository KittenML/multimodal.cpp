// Template plugin (copy to models/<name>/plugin.cc). Fails closed until the model is implemented.
#include "vc/model.h"
#include "vc/registry.h"

namespace {

class TemplateInstance final : public vc::ModelInstance {
 public:
  explicit TemplateInstance(vc::EventSink* sink) : sink_(sink) {}
  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS;
    out->sample_rate = 24000;
  }
  vc::Status cancel(uint64_t, int32_t) override { return vc::Status::Ok(); }

 private:
  vc::EventSink* sink_;
};

class TemplatePlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "template"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    *out = std::make_unique<TemplateInstance>(ctx.sink);
    return vc::Status::Ok();
  }
};

}  // namespace

MM_DECLARE_PLUGINS(template) {
  static TemplatePlugin plugin;
  registry.add(&plugin);
}
