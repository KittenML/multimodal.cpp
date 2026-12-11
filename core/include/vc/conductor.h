// The per-device conductor.
// One thread per device runs the step loop over every work source (one per loaded conductor-driven model):
// admit (by bytes, via MemoryPlanner), rebucket + row compaction, ragged dispatch grouped by (phase, row bucket,
// length bucket) with urgency ordering, prefill lane, cancel at step boundaries, run_ahead in-flight steps,
// priority classes across models (interactive TTS > ASR > bulk).
#pragma once

#include <cstdint>
#include <memory>

#include "vc/stage.h"
#include "vc/status.h"
#include "multimodal.h"

namespace vc {

// One model's view, as the conductor sees it.
class WorkSource {
 public:
  virtual ~WorkSource() = default;
  virtual const char* name() const = 0;
  virtual int32_t priority_class() const = 0;   // mm_priority_class
  virtual int32_t ready_rows() const = 0;       // rows that can step now
  // Pack the next batch of one stage (row compaction into a bucket) and launch it. Returns the rows launched
  // (0 = nothing to do). Must not block on the device.
  virtual int32_t launch_next(uint64_t step, mm_step_info* info) = 0;
  // Collect finished device work and publish events. `wait` = block until at least one launch completes.
  virtual void collect(bool wait) = 0;
  virtual void cancel_at_boundary(uint64_t id) = 0;
};

class Conductor {
 public:
  virtual ~Conductor() = default;
  virtual Status add_source(WorkSource* src) = 0;
  virtual void remove_source(WorkSource* src) = 0;  // blocks until the source has no work in flight
  virtual void wake() = 0;                          // new work or a cancel arrived
  virtual void set_observer(mm_step_observer fn, void* user) = 0;
  virtual uint64_t steps() const = 0;
  virtual void stop() = 0;                          // finish in-flight steps, then return from the loop
};

// The CPU reference conductor: one thread, round-robin by priority class, run_ahead 1.
std::unique_ptr<Conductor> make_reference_conductor();

}  // namespace vc
