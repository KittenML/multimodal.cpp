// Double-buffered weight streaming for any GGML device backend.
// prefetch() queues the next layer's host -> device upload into a staging copy on a second backend instance of the
// same device (its own stream / queue), so it runs while the current layer computes. take() makes the compute
// stream wait for that upload and moves staging into the graph's weight slot with a device-to-device copy.
// Backends without events or a second instance fall back to synchronous uploads in take() (same bytes, no overlap).
#pragma once

#include "gpu_queue.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <memory>
#include <stdexcept>
#include <vector>

namespace vc {

class GgmlWeightStream {
 public:
  // copy: a second backend instance to reuse. HIP maps streams onto four hardware queues, and an idle extra one can push the
  // uploads onto the compute's queue, where they no longer overlap. Null makes one for the lifetime of this object, or
  // uploads synchronously when the card has no memory for it. join: see upload_async().
  GgmlWeightStream(ggml_backend_t compute, std::vector<ggml_tensor*> slot, ggml_backend_t copy = nullptr, bool join = false)
      : compute_(compute), slot_(std::move(slot)), copy_(copy), join_(join) {
    auto* device = ggml_backend_get_device(compute);
    if (!device || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) return;
    if (!copy_) {
      own_copy_.reset(ggml_backend_dev_init(device, nullptr));
      if (own_copy_ && !media::create_queue(own_copy_.get())) own_copy_.reset();
      copy_ = own_copy_.get();
    }
    uploaded_.reset(ggml_backend_event_new(device));
    consumed_.reset(ggml_backend_event_new(device));
    if (!copy_ || !uploaded_ || !consumed_) return;
    context_.reset(ggml_init({slot_.size() * ggml_tensor_overhead(), nullptr, true}));
    for (auto* tensor : slot_) staging_.push_back(ggml_dup_tensor(context_.get(), tensor));
    buffer_.reset(ggml_backend_alloc_ctx_tensors_from_buft(context_.get(), ggml_backend_get_default_buffer_type(compute)));
    if (!buffer_) staging_.clear();  // no room for a staging copy: synchronous uploads
  }

  ~GgmlWeightStream() {
    // No upload or staging copy may outlive the buffers. Do not wait for a queue without work: GGML creates a CUDA or HIP
    // queue on first use, and ends the process when a full card has no memory for it.
    if (uploading_) ggml_backend_synchronize(copy_);
    if (computing_) ggml_backend_synchronize(compute_);
  }
  GgmlWeightStream(const GgmlWeightStream&) = delete;
  GgmlWeightStream& operator=(const GgmlWeightStream&) = delete;

  bool overlapped() const { return !staging_.empty(); }

  // Gives the staging copy's memory back. take() then uploads by itself. Call it before the first prefetch().
  void drop_staging() {
    staging_.clear();
    buffer_.reset();
  }

  // sources[i] holds ggml_nbytes(slot[i]) bytes, ideally in pinned host memory (pageable memory still works, slower).
  void prefetch(std::vector<const void*> sources) {
    if (sources.size() != slot_.size()) throw std::invalid_argument("weight stream source count differs from its slot");
    pending_ = std::move(sources);
    if (!overlapped()) return;
    uploading_ = true;
    if (taken_) ggml_backend_event_wait(copy_, consumed_.get());  // staging is free once the last take() copied it
    std::vector<media::Upload> uploads;
    for (size_t i = 0; i < staging_.size(); ++i) uploads.push_back({pending_[i], staging_[i]});
    media::upload_async(copy_, uploads, join_);
    ggml_backend_event_record(uploaded_.get(), copy_);
  }

  // Ordered on the compute backend before the next graph that reads the slot.
  void take() {
    if (pending_.empty()) throw std::logic_error("weight stream take() without prefetch()");
    computing_ = true;
    if (!overlapped()) {
      ggml_backend_synchronize(compute_);  // a submitted graph may still read the slot, and tensor_set does not wait for it
      for (size_t i = 0; i < slot_.size(); ++i) ggml_backend_tensor_set(slot_[i], pending_[i], 0, ggml_nbytes(slot_[i]));
    } else {
      ggml_backend_event_wait(compute_, uploaded_.get());
      for (size_t i = 0; i < slot_.size(); ++i) ggml_backend_tensor_copy_async(compute_, compute_, staging_[i], slot_[i]);
      ggml_backend_event_record(consumed_.get(), compute_);
      taken_ = true;
    }
    pending_.clear();
  }

 private:
  struct BackendFree { void operator()(ggml_backend_t b) const { ggml_backend_free(b); } };
  struct EventFree { void operator()(ggml_backend_event_t e) const { ggml_backend_event_free(e); } };
  struct ContextFree { void operator()(ggml_context* c) const { ggml_free(c); } };
  struct BufferFree { void operator()(ggml_backend_buffer_t b) const { ggml_backend_buffer_free(b); } };

  ggml_backend_t compute_;
  std::vector<ggml_tensor*> slot_;
  ggml_backend_t copy_;
  bool join_;
  std::unique_ptr<ggml_backend, BackendFree> own_copy_;
  std::unique_ptr<ggml_backend_event, EventFree> uploaded_, consumed_;
  std::unique_ptr<ggml_context, ContextFree> context_;
  std::unique_ptr<ggml_backend_buffer, BufferFree> buffer_;
  std::vector<ggml_tensor*> staging_;
  std::vector<const void*> pending_;
  bool taken_ = false, uploading_ = false, computing_ = false;
};

}  // namespace vc
