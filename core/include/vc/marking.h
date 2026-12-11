// AI-content marking.
// Marking runs after the exactness point: golden and bit-exact gates compare PCM BEFORE marking.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "vc/status.h"

namespace vc {

struct MarkContext {
  const char* model = nullptr;
  const char* request_id = nullptr;
  int32_t sample_rate = 0;
  int32_t mode = 0;  // mm_marking
};

class Marker {
 public:
  virtual ~Marker() = default;
  virtual const char* name() const = 0;
  // In-place watermark of float PCM (no-op for metadata-only markers). Called per chunk, in order.
  virtual Status mark_pcm(float* pcm, size_t samples, const MarkContext& ctx) = 0;
  // Signed provenance metadata for the response (JSON object; "" = none).
  virtual std::string metadata_json(const MarkContext& ctx) = 0;
};

// Leaves the audio unchanged and returns no metadata.
std::unique_ptr<Marker> make_null_marker();

}  // namespace vc
