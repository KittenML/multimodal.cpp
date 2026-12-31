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
#include "voice_detector.h"

namespace vc::kitten_asr {

class Runtime {
 public:
  Runtime(const mm_model_desc& desc, std::string_view model, int32_t device_kind, bool enriched,
          const json::Value& options);

  // parallel_chunks 0 takes the device's default. chunk_done gets the transcript of every chunk but the last, in order,
  // and where the chunk ends in milliseconds; the last one is returned. A recording with
  // nobody speaking returns null (no segments).
  json::Value transcribe(const std::vector<float>& pcm, int32_t rate, const std::string& language,
                         const std::string& prompt, const std::string& reference, double max_chunk_sec,
                         int32_t parallel_chunks,
                         const std::function<bool()>& cancelled, int64_t stream_id = 0,
                         const std::function<void(const std::string&)>& partial = {},
                         std::vector<int32_t>* stream_draft = nullptr,
                         const std::function<void(const json::Value&, int64_t)>& chunk_done = {}) const;

  // Called on the same worker as transcribe; the SDK keeps at most one stream's decoder prefix.
  void release_stream(int64_t stream_id) const;
  bool enriched() const { return enriched_; }
  bool prioritize_final() const { return prioritize_final_; }
  bool preempt_snapshot() const { return preempt_snapshot_; }
  int32_t parallel_chunks() const { return parallel_chunks_; }

 private:
  std::unique_ptr<kasr_ctx, decltype(&kasr_free)> engine_{nullptr, kasr_free};
  std::shared_ptr<const VoiceDetector> detector_;  // absent when the caller names no weights
  bool enriched_;
  bool prioritize_final_ = false;
  bool preempt_snapshot_ = false;
  int32_t parallel_chunks_ = 4;  // chunks of one long upload decoded together, unless the request says how many
};

}  // namespace vc::kitten_asr
