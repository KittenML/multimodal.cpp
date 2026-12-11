// Whisper large-v3-turbo follows the OpenAI transcribe() semantics.
// The plugin selects a backend that implements vc::ModelInstance.
#include <string>

#include "backend.h"
#include <cstdio>

#include "vc/gguf_fallback.h"
#include "vc/registry.h"

namespace {

class WhisperPlugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "whisper-turbo"; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return MM_CAP_ASR; }
#if defined(MM_WHISPER_HAS_GGML_METAL)
  bool supports_metal() const override { return true; }
#endif
  vc::Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    std::string want = ctx.lane_entry ? ctx.lane_entry->backend : std::string();
    // The hand-tuned routes (vck-cuda, vck-hip, cpu-avx2) read F16 matrices with F32 norms and biases; a pack with F32,
    // BF16, Q8_0, Q4_K or other matrices goes through the whisper.cpp graph route (whisper-cpp-*) of the same device.
    const bool tuned = want == "vck-cuda" || want == "vck-hip" || want == "cpu-avx2";
    const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
    if (tuned && pack.size() > 5 && pack.compare(pack.size() - 5, 5, ".gguf") == 0) {
      const std::set<uint32_t> types = vc::gguf_tensor_types(pack);
      uint32_t odd = types.count(1) ? UINT32_MAX : 1;  // a pack with no F16 matrix is not one the tuned routes read
      for (const uint32_t type : types)
        if (type != 0 && type != 1 && type != 24) odd = type;  // 24 = I8, which the tuned routes also read
      if (!types.empty() && odd != UINT32_MAX) {
        for (const vc::whisper::BackendEntry* b = vc::whisper::kBackends; b->backend; ++b) {
          if (std::string(b->backend).rfind("whisper-cpp-", 0) != 0 || b->device_kind != ctx.device_kind) continue;
          std::fprintf(stderr, "{\"event\":\"route_fallback\",\"model\":\"whisper-turbo\",\"detail\":\"GGUF weights are ggml type "
                               "%u, not the F16 matrices %s reads; using the GGML graph route (%s)\"}\n",
                       odd == 1 ? types.size() ? *types.rbegin() : 0 : odd, want.c_str(), b->backend);
          want = b->backend;
          break;
        }
      }
    }
    for (const vc::whisper::BackendEntry* b = vc::whisper::kBackends; b->backend; ++b) {
      if (want.empty() ? b->device_kind == ctx.device_kind : want == b->backend) return b->load(ctx, out);
    }
    return vc::Status::Error(MM_ERR_NO_BACKEND,
                             "whisper-turbo: backend '" + want + "' is not compiled into this build", "backend");
  }
};

}  // namespace

MM_DECLARE_PLUGINS(whisper) {
  static WhisperPlugin plugin;
  registry.add(&plugin);
}
