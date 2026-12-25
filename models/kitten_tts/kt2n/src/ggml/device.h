// The ggml device the engine runs on where there is no CUDA or HIP: the CPU of any platform, or Metal.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace kt2n::gg {

struct ContextFree { void operator()(ggml_context* c) const { ggml_free(c); } };
struct BufferFree { void operator()(ggml_backend_buffer* b) const { ggml_backend_buffer_free(b); } };
struct BackendFree { void operator()(ggml_backend* b) const { ggml_backend_free(b); } };
struct AllocatorFree { void operator()(ggml_gallocr* a) const { ggml_gallocr_free(a); } };
using Context = std::unique_ptr<ggml_context, ContextFree>;
using Buffer = std::unique_ptr<ggml_backend_buffer, BufferFree>;
using Backend = std::unique_ptr<ggml_backend, BackendFree>;
using Allocator = std::unique_ptr<ggml_gallocr, AllocatorFree>;

struct OutOfMemory : std::runtime_error { using std::runtime_error::runtime_error; };

class Device {
 public:
  // name: "cpu" or "metal". threads: CPU threads, 0 = half of the logical CPUs. Throws std::runtime_error.
  Device(const std::string& name, int threads);
  ggml_backend* backend() const { return backend_.get(); }
  bool cpu() const { return cpu_; }
  int threads() const { return threads_; }
  // Where a matrix of this type and shape runs fastest: ggml's repacked CPU layout when it has one for them, else the plain buffer.
  ggml_backend_buffer_type* weight_buffer_type(ggml_type type, int64_t columns = 256, int64_t rows = 96) const;
  // Whether a product with this weight should read overlapping windows of activations in place. ggml's repacked layouts for
  // quantised types expect rows one after another, and its plain CPU kernels are faster on a copy.
  bool windows_in_place(const ggml_tensor* weight) const;
  // Throws OutOfMemory.
  Buffer allocate(ggml_context* tensors, ggml_backend_buffer_type* type = nullptr) const;
  void compute(ggml_cgraph* graph) const;

 private:
  Backend backend_;
  bool cpu_ = true;
  int threads_ = 0;
};

// A graph that is rebuilt for every call in memory that is allocated once and grows to the largest call.
class GraphRunner {
 public:
  GraphRunner(const Device& device, size_t max_nodes);
  ggml_context* begin();  // an empty context for the next graph
  ggml_cgraph* graph() const { return graph_; }
  void allocate();        // after the last node: gives every tensor its memory, so inputs can be set
  void compute() { device_.compute(graph_); }
  size_t scratch_bytes() const;

 private:
  const Device& device_;
  size_t nodes_;
  std::unique_ptr<char[]> arena_;
  size_t arena_bytes_;
  Context context_;
  ggml_cgraph* graph_ = nullptr;
  Allocator allocator_;
};

}  // namespace kt2n::gg
