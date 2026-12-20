#pragma once

#include <kasr.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <utility>

#include "../../core/src/registry/json_lite.h"
#include "multimodal.h"

namespace vc::kitten_asr {

class Runtime {
 public:
  Runtime(const mm_model_desc& desc, std::string_view model, int32_t device_kind, bool enriched,
          const json::Value& options);

  json::Value transcribe(const std::vector<float>& pcm, int32_t rate, const std::string& language,
                         const std::string& prompt, double max_chunk_sec,
                         const std::function<bool()>& cancelled, int64_t stream_id = 0,
                         const std::function<void(const std::string&)>& partial = {},
                         std::vector<int32_t>* stream_draft = nullptr) const;

  // Configured before threads start. Upload preparation is separate, while
  // every SDK call and borrowed result copy stays on the original owner.
  using UploadDispatch = std::function<void(std::function<void()>)>;
  void set_upload_dispatch(UploadDispatch dispatch) { upload_dispatch_ = std::move(dispatch); }

  // Called on the original SDK-owning worker; the SDK keeps at most one stream's decoder prefix.
  void release_stream(int64_t stream_id) const;
  bool prioritize_final() const { return prioritize_final_; }
  bool preempt_snapshot() const { return preempt_snapshot_; }

 private:
  std::unique_ptr<kasr_ctx, decltype(&kasr_free)> engine_{nullptr, kasr_free};
  bool enriched_;
  bool prioritize_final_ = false;
  bool preempt_snapshot_ = false;
  int32_t upload_batch_slots_ = 1;
  UploadDispatch upload_dispatch_;
};

}  // namespace vc::kitten_asr
