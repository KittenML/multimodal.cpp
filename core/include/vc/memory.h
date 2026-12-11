// The memory planner and byte admission.
// Every request reserves its worst-case bytes before it is admitted; a reservation that does not fit fails
// synchronously with MM_ERR_OVERLOADED (HTTP 429), so overload never stalls the device loop.
#pragma once

#include <cstdint>
#include <memory>

#include "vc/status.h"

namespace vc {

struct ReserveRequest {
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
  int32_t priority_class = 0;  // mm_priority_class; the planner may keep headroom for interactive work
};

struct Reservation {
  uint64_t token = 0;          // 0 = none
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
};

class MemoryPlanner {
 public:
  virtual ~MemoryPlanner() = default;
  // Model weights and fixed workspaces (load time). Fails with MM_ERR_GPU_MEMORY_LIMIT when they do not fit.
  virtual Status reserve_static(uint64_t device_bytes, uint64_t host_bytes, Reservation* out) = 0;
  // Per-request bytes (admission). Fails with MM_ERR_OVERLOADED.
  virtual Status reserve(const ReserveRequest& req, Reservation* out) = 0;
  virtual void release(Reservation* r) = 0;  // idempotent; zeroes *r
  virtual uint64_t device_capacity() const = 0;
  virtual uint64_t device_used() const = 0;
  virtual uint64_t host_capacity() const = 0;
  virtual uint64_t host_used() const = 0;
};

// A thread-safe byte counter planner (capacities in bytes; 0 = unlimited).
std::unique_ptr<MemoryPlanner> make_byte_planner(uint64_t device_capacity, uint64_t host_capacity);

}  // namespace vc
