#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace vc::media {

inline bool is_cuda(ggml_backend_dev_t device) {
  auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
  return registry && std::strcmp(ggml_backend_reg_name(registry), "CUDA") == 0;
}

// ggml's HIP backend. Like CUDA, it takes copies to the GPU from several threads at once.
inline bool is_rocm(ggml_backend_dev_t device) {
  auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
  return registry && std::strcmp(ggml_backend_reg_name(registry), "ROCm") == 0;
}

// An AMD card with up to 24 GB: the Radeon paths that were measured on such cards only. Larger ones keep the paths they had.
inline bool is_small_rocm(ggml_backend_dev_t device) {
  if (!is_rocm(device)) return false;
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(device, &free, &total);
  return total <= size_t(25) << 30;  // a 24 GB card reports 24516 MiB
}

// Page-locked host memory for weights that are streamed to a GPU, made in the fast order: ordinary memory first,
// filled by as many threads as the caller likes, then locked in one call. The driver's own allocator (ggml's host buffer
// type) took 4 to 8 s for 6.5 GB under WSL2, this under 1 s. The copy speed to the GPU is the same. On an AMD GPU it took
// 3.0 s, this 0.4 s.
class RegisteredMemory {
 public:
  // Gives every tensor of `context` its place. Null when the device or system cannot do this; no tensor is changed then.
  // rocm: on an AMD card with up to 24 GB too, for loaders that were measured there.
  static std::unique_ptr<RegisteredMemory> create(ggml_context* context, ggml_backend_dev_t device, bool rocm = false) {
#if defined(__linux__)
    if (!is_cuda(device) && !(rocm && is_small_rocm(device))) return nullptr;
    auto* registry = ggml_backend_dev_backend_reg(device);
    setenv("GGML_CUDA_REGISTER_HOST", "1", 0);  // ggml registers host memory only with this set
    std::unique_ptr<RegisteredMemory> result(new RegisteredMemory(context));
    result->register_ = reinterpret_cast<Register>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_register_host_buffer"));
    result->unregister_ = reinterpret_cast<Unregister>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_unregister_host_buffer"));
    if (!result->register_ || !result->unregister_) return nullptr;

    const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
    for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor))
      if (!tensor->view_src) result->bytes_ += GGML_PAD(ggml_nbytes(tensor), alignment);
    void* mapped = mmap(nullptr, result->bytes_ + kHugePage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) return nullptr;
    result->mapped_ = mapped;
    result->data_ = reinterpret_cast<void*>(GGML_PAD(reinterpret_cast<uintptr_t>(mapped), kHugePage));
    madvise(result->data_, result->bytes_, MADV_HUGEPAGE);
    // Ask for one page first, so a system without registration is known before the weights are read.
    std::memset(result->data_, 0, 1);
    if (!result->register_(result->data_, 4096)) return nullptr;
    result->unregister_(result->data_);

    result->buffer_.reset(ggml_backend_cpu_buffer_from_ptr(result->data_, result->bytes_));
    if (!result->buffer_) return nullptr;
    auto places = ggml_tallocr_new(result->buffer_.get());
    for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor))
      if ((tensor->view_src ? ggml_backend_view_init(tensor) : ggml_tallocr_alloc(&places, tensor)) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("streamed weight layout failed");
    ggml_backend_buffer_set_usage(result->buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return result;
#else
    (void)context, (void)device, (void)rocm;
    return nullptr;
#endif
  }

  // Call once the tensors hold their data. False: the driver refused; destroy this object and use another buffer.
  bool lock() { return locked_ = register_(data_, bytes_); }

  ~RegisteredMemory() {
#if defined(__linux__)
    if (locked_) {
      unregister_(data_);
    } else if (buffer_) {  // the caller places the tensors again
      for (auto* tensor = ggml_get_first_tensor(context_); tensor; tensor = ggml_get_next_tensor(context_, tensor))
        tensor->data = nullptr, tensor->buffer = nullptr;
    }
    buffer_.reset();
    if (mapped_) munmap(mapped_, bytes_ + kHugePage);
#endif
  }
  RegisteredMemory(const RegisteredMemory&) = delete;
  RegisteredMemory& operator=(const RegisteredMemory&) = delete;

 private:
  using Register = bool (*)(void*, size_t);
  using Unregister = void (*)(void*);
  static constexpr size_t kHugePage = size_t(2) << 20;
  explicit RegisteredMemory(ggml_context* context) : context_(context) {}

  ggml_context* context_;
  Register register_ = nullptr;
  Unregister unregister_ = nullptr;
  void* mapped_ = nullptr;
  void* data_ = nullptr;
  size_t bytes_ = 0;
  bool locked_ = false;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, &ggml_backend_buffer_free};
};

}  // namespace vc::media
