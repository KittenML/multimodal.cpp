#pragma once

#include <kasr.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../../core/src/registry/json_lite.h"
#include "multimodal.h"

namespace vc::kitten_asr {

class Runtime {
 public:
  Runtime(const mm_model_desc& desc, std::string_view model, int32_t device_kind, bool enriched,
          const json::Value& options);

  json::Value transcribe(const std::vector<float>& pcm, int32_t rate, const std::string& language,
                         const std::string& prompt, double max_chunk_sec,
                         const std::function<bool()>& cancelled) const;

 private:
  std::unique_ptr<kasr_ctx, decltype(&kasr_free)> engine_{nullptr, kasr_free};
  bool enriched_;
};

}  // namespace vc::kitten_asr
