// Streaming publisher and event routing.
// It numbers events per id, routes them (per-request callback, engine sink, or the poll queue + eventfd) and keeps
// polled buffers alive until mm_events_release.
#pragma once

#include <cstdint>
#include <memory>

#include "vc/model.h"
#include "multimodal.h"

namespace vc {

class Publisher : public EventSink {
 public:
  ~Publisher() override = default;
  // Register an id before its first event (callback NULL = sink / queue).
  virtual void open(uint64_t id, mm_model_id model, uint64_t user_data, mm_event_cb cb, void* cb_user) = 0;
  // Forget an id (after its terminal event was delivered and the caller released it).
  virtual void close(uint64_t id) = 0;
  virtual bool terminal_delivered(uint64_t id) const = 0;
  virtual void set_sink(mm_event_cb fn, void* user) = 0;
  virtual int event_fd() const = 0;
  virtual int32_t poll(mm_event* out, int32_t max, int32_t timeout_ms, int32_t* n) = 0;
  virtual void release(const mm_event* events, int32_t n) = 0;
  virtual void shutdown() = 0;  // wakes blocked polls with zero events
  virtual void flush() = 0;     // waits until every queued callback has run (engine destroy ordering)
  // Called when a callback returned nonzero (the engine cancels that id).
  virtual void set_cancel_hook(void (*fn)(void* user, uint64_t id), void* user) = 0;
};

std::unique_ptr<Publisher> make_publisher();

}  // namespace vc
