#pragma once

#include "gpu_scratch.h"
#include "nvml_memory.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>

namespace vc::media {

// Accelerator memory for one phase's tensors and graph scratch, kept for the next phase and the next request: under WSL the
// driver takes 0.5 to 4 s to allocate the few GB an image needs. A new phase overwrites the previous one.
class PhaseMemory {
 public:
  explicit PhaseMemory(ggml_backend_t backend)
      : backend_(backend), nvidia_(std::string_view(ggml_backend_name(backend)).starts_with("CUDA")), pool_(backend) {}

  // Gives every tensor of `context` its place, and the graphs their scratch. The graphs run one after another; the results
  // they pass on live in the tensors. Returns what the device has no memory for, or null.
  const char* prepare(ggml_context* context, std::span<ggml_cgraph* const> graphs, bool reserve_q8_mmq = false) {
    ggml_backend_synchronize(backend_);  // a cancelled request may still be running in this memory
    const auto forget_places = [&] {
      for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor)) {
        tensor->buffer = nullptr;
        tensor->data = nullptr;
      }
    };
    forget_places();  // of an earlier call that failed: the size below leaves out tensors that have a place
    const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(context, ggml_backend_get_default_buffer_type(backend_));
    const auto fit = [&]() -> const char* {
      forget_places();  // of a call that failed
      if (!place(context, bytes)) return "tensor";
      if (!reserve(graphs)) return "graph workspace";
      if (!pool_.fits(graphs)) return "graph scratch";
      if (reserve_q8_mmq && nvidia_) {
        auto* device = ggml_backend_get_device(backend_);
        const auto reserve = reinterpret_cast<bool (*)(ggml_backend_t, const ggml_cgraph*)>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_cuda_reserve_q8_mmq"));
        if (reserve)
          for (auto* graph : graphs)
            if (!reserve(backend_, graph)) return "quantized matmul scratch";
      }
      return nullptr;
    };
    // Memory kept from another phase or a larger request may be in the way. Linux refuses memory on a full card; WSL never
    // does, and moves the model weights out instead.
    const char* missing = fit();
    if (missing || (available() < kFull && ggml_backend_buffer_get_size(tensors_.get()) > bytes)) {
      release();
      missing = fit();
    }
    if (give_back && (missing || available() < kFull) && give_back()) missing = fit();
    if (missing) return missing;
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

  // Frees device memory that its owner can do without, for a phase that finds too little. Returns whether there was any.
  std::function<bool()> give_back;

  // Free device memory, other programs counted.
  size_t available() const {
    size_t free = 0, total = 0;
    ggml_backend_dev_props properties;
    auto* device = ggml_backend_get_device(backend_);
    ggml_backend_dev_memory(device, &free, &total);
    ggml_backend_dev_get_props(device, &properties);
    return nvidia_ ? std::min(free, nvml_free_memory(properties.device_id)) : free;
  }

  // Whether the memory of a phase is still held.
  bool held() const { return tensors_ != nullptr; }

  // What release() would give back: the tensors and the graph scratch.
  size_t kept_bytes() const {
    return (tensors_ ? ggml_backend_buffer_get_size(tensors_.get()) : 0) +
           (scratch_ ? ggml_gallocr_get_buffer_size(scratch_.get(), 0) : 0);
  }

  // Keeps at least `bytes` until a later phase or release() takes them, for a caller that skips the phase that would have
  // left them. Best effort: nothing is kept when the device has no room.
  void hold(size_t bytes) {
    if (bytes <= kept_bytes()) return;
    ggml_backend_synchronize(backend_);
    tensors_.reset();
    if (available() >= bytes)
      tensors_.reset(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend_), bytes));
  }

  // These graphs have run, so GGML's pool holds what they took.
  void ran(std::span<ggml_cgraph* const> graphs) { pool_.ran(graphs); }
  // The same for the text encoder's graphs: attention over a long prompt has a loose bound, so the pool is not counted on.
  void encoded(std::span<ggml_cgraph* const> graphs) { pool_.launched(graphs); }

 private:
  static constexpr size_t kFull = 256 << 20;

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
  bool nvidia_;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> tensors_{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> scratch_{nullptr, &ggml_gallocr_free};
  GpuScratch pool_;
};

// The lock on what the request that has its turn shares with a thread that works ahead for a later one and gives way.
class Turn {
 public:
  using Lock = std::unique_lock<std::recursive_mutex>;

  Lock own() const {
    wanted_ = true;
    Lock lock(mutex_);
    wanted_ = false;
    wanted_.notify_all();
    return lock;
  }

  Lock ahead() const {
    for (;;) {
      wanted_.wait(true);
      Lock lock(mutex_);
      if (!wanted_) return lock;
    }
  }

  // Whether the thread ahead has to give way.
  bool wanted() const { return wanted_; }
  // Whether another thread holds the lock.
  bool busy() const { return !Lock(mutex_, std::try_to_lock).owns_lock(); }

 private:
  // Recursive: a phase that runs under own() may find too little memory, and PhaseMemory::give_back then takes it again.
  mutable std::recursive_mutex mutex_;
  mutable std::atomic<bool> wanted_{false};
};

}  // namespace vc::media
