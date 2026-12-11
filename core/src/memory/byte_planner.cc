// Byte admission through a thread-safe counter.
#include <atomic>
#include <mutex>

#include "vc/memory.h"
#include "multimodal.h"

namespace vc {

namespace {

class BytePlanner final : public MemoryPlanner {
 public:
  BytePlanner(uint64_t dev, uint64_t host) : dev_cap_(dev), host_cap_(host) {}

  Status reserve_static(uint64_t device_bytes, uint64_t host_bytes, Reservation* out) override {
    return take(device_bytes, host_bytes, out, MM_ERR_GPU_MEMORY_LIMIT, "model does not fit the device budget");
  }
  Status reserve(const ReserveRequest& req, Reservation* out) override {
    return take(req.device_bytes, req.host_bytes, out, MM_ERR_OVERLOADED, "server is at capacity; retry later");
  }
  void release(Reservation* r) override {
    if (!r || !r->token) return;
    std::lock_guard<std::mutex> lk(mu_);
    dev_used_ -= r->device_bytes;
    host_used_ -= r->host_bytes;
    *r = Reservation{};
  }
  uint64_t device_capacity() const override { return dev_cap_; }
  uint64_t device_used() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return dev_used_;
  }
  uint64_t host_capacity() const override { return host_cap_; }
  uint64_t host_used() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return host_used_;
  }

 private:
  Status take(uint64_t dev, uint64_t host, Reservation* out, int32_t code, const char* msg) {
    if (!out) return Status::Error(MM_ERR_INVALID_ARGUMENT, "null reservation");
    std::lock_guard<std::mutex> lk(mu_);
    if ((dev_cap_ && dev_used_ + dev > dev_cap_) || (host_cap_ && host_used_ + host > host_cap_))
      return Status::Error(code, msg);
    dev_used_ += dev;
    host_used_ += host;
    out->token = ++next_token_;
    out->device_bytes = dev;
    out->host_bytes = host;
    return Status::Ok();
  }

  const uint64_t dev_cap_, host_cap_;
  mutable std::mutex mu_;
  uint64_t dev_used_ = 0, host_used_ = 0, next_token_ = 0;
};

}  // namespace

std::unique_ptr<MemoryPlanner> make_byte_planner(uint64_t device_capacity, uint64_t host_capacity) {
  return std::make_unique<BytePlanner>(device_capacity, host_capacity);
}

}  // namespace vc
