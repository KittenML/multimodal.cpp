#pragma once

#include "gpu_scratch.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <memory>
#include <span>

namespace vc::media {

// Accelerator memory for one phase's tensors and graph scratch, kept for the next phase and the next request: under WSL the
// driver takes 0.5 to 4 s to allocate the few GB an image needs. A new phase overwrites the previous one.
class PhaseMemory {
 public:
  explicit PhaseMemory(ggml_backend_t backend) : backend_(backend), pool_(backend) {}

  // Gives every tensor of `context` its place, and the graphs their scratch. The graphs run one after another; the results
  // they pass on live in the tensors. Returns what the device has no memory for, or null.
  const char* prepare(ggml_context* context, std::span<ggml_cgraph* const> graphs) {
    ggml_backend_synchronize(backend_);  // a cancelled request may still be running in this memory
    const auto forget_places = [&] {
      for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor)) {
        tensor->buffer = nullptr;
        tensor->data = nullptr;
      }
    };
    forget_places();  // of a call that failed
    const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(context, ggml_backend_get_default_buffer_type(backend_));
    // Memory kept from another phase or a larger request may be in the way. Linux refuses memory on a full card; WSL never
    // does, and moves the model weights out instead.
    if (!place(context, bytes) || !reserve(graphs) || !pool_.fits(graphs) ||
        (available() < kFull && ggml_backend_buffer_get_size(tensors_.get()) > bytes)) {
      release();
      forget_places();
      if (!place(context, bytes)) return "tensor";
      if (!reserve(graphs)) return "graph workspace";
      if (!pool_.fits(graphs)) return "graph scratch";
    }
    for (auto* graph : graphs)
      if (!ggml_gallocr_reserve(scratch_.get(), graph) || !ggml_gallocr_alloc_graph(scratch_.get(), graph))
        return "graph workspace";
    return nullptr;
  }

  // Frees the memory. Only between phases: the results of the last one must have been read.
  void release() {
    ggml_backend_synchronize(backend_);
    tensors_.reset();
    scratch_.reset();
  }

  // Frees the memory when the device has less than `bytes` left for work outside of it.
  void make_room(size_t bytes) {
    if (available() < bytes) release();
  }

  // These graphs have run, so GGML's pool holds what they took.
  void ran(std::span<ggml_cgraph* const> graphs) { pool_.ran(graphs); }
  // The same for the text encoder's graphs: attention over a long prompt has a loose bound, so the pool is not counted on.
  void encoded(std::span<ggml_cgraph* const> graphs) { pool_.launched(graphs); }

 private:
  static constexpr size_t kFull = 256 << 20;

  size_t available() const {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_), &free, &total);
    return free;
  }

  bool place(ggml_context* context, size_t bytes) {
    if (!tensors_ || ggml_backend_buffer_get_size(tensors_.get()) < bytes) {
      tensors_.reset();
      if (available() < bytes) scratch_.reset();
      tensors_.reset(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend_), bytes));
      if (!tensors_) return false;
    }
    auto places = ggml_tallocr_new(tensors_.get());
    for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor))
      if (ggml_tallocr_alloc(&places, tensor) != GGML_STATUS_SUCCESS) return false;
    return true;
  }

  bool reserve(std::span<ggml_cgraph* const> graphs) {
    if (!scratch_) scratch_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)));
    bool reserved = bool(scratch_);
    for (auto* graph : graphs) reserved = reserved && ggml_gallocr_reserve(scratch_.get(), graph);  // grows to the largest
    return reserved;
  }

  ggml_backend_t backend_;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> tensors_{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> scratch_{nullptr, &ggml_gallocr_free};
  GpuScratch pool_;
};

}  // namespace vc::media
