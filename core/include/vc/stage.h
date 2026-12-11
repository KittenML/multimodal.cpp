// vc/stage.h: the stage contract, a superset of kt2n's LmBackend / RenderBackend (engines/tts2/src/engine/backend.h).
// A model's StagePlan is a list of stages; the conductor drives them.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vc/status.h"
#include "vc/tensor.h"
#include "vc/tile.h"

namespace vc {

enum class StageKind : uint8_t {
  Host = 0,    // CPU work per request (front end, post-processing, encoders)
  Ragged = 1,  // one launch over many rows of different lengths (encoders, decoders, vocoders)
  ArStep = 2,  // one autoregressive step over the live rows (graph per row bucket, run-ahead)
  Stream = 3,  // incremental output with halo tiling (streaming vocoders, codecs)
};

enum class Determinism : uint8_t {
  BitExactVsRef = 0,   // same bytes as the reference implementation (kitten2 oracle)
  BatchInvariant = 1,  // same bytes at any batch size (fixed reduction order)
  Tolerance = 2,       // within a registered tolerance of the reference (golden activations)
};

struct StageCaps {
  StageKind kind = StageKind::Host;
  Determinism determinism = Determinism::Tolerance;
  std::vector<int> row_buckets;     // recorded batch sizes (ArStep / Ragged); empty = not bucketed
  std::vector<int> length_buckets;  // recorded lengths (Ragged); empty = shapes in device memory
  uint64_t weight_bytes = 0;        // resident weights
  uint64_t bytes_per_row = 0;       // device bytes one live row holds (KV, state)
  uint64_t bytes_per_frame = 0;     // device bytes per output frame (Ragged / Stream workspaces)
  int32_t halo_frames = 0;          // Stream: frames of left context a chunk needs for exact output
  bool uses_graphs = false;
};

// One launch of a stage: the rows the conductor packed (row compaction) and the bucket they were padded to.
struct StepBatch {
  const RowDesc* rows_host = nullptr;  // live rows, host copy
  RowDesc* rows_device = nullptr;      // the same rows in device memory (nullptr on CPU)
  int32_t live_rows = 0;
  int32_t bucket = 0;                  // >= live_rows
  uint64_t step = 0;
  void* stream = nullptr;              // device stream to launch on
  std::vector<VcTensor> inputs;
  std::vector<VcTensor> outputs;
};

class Stage {
 public:
  virtual ~Stage() = default;
  virtual const char* name() const = 0;
  virtual StageCaps caps() const = 0;
  // Called once after load: allocate from the arena, record graphs for every bucket.
  virtual Status prepare() { return Status::Ok(); }
  // Launch (device) or run (host) one batch. Must not block on the device unless kind == Host.
  virtual Status run(StepBatch& batch) = 0;
};

// The ordered stages of one model on one lane (from the plugin's plan()).
struct StagePlan {
  std::vector<Stage*> stages;  // owned by the model instance
  std::string lane;
  std::string mode;
};

}  // namespace vc
