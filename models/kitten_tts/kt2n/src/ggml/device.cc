#include "../../../../../core/platform/include/vc/platform/usable_cpus.h"
#include "device.h"

#include <ggml-cpu.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace kt2n::gg {
namespace {

void load_backends() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (ggml_backend_dev_count() == 0) ggml_backend_load_all();
  });
}

}  // namespace

Device::Device(const std::string& name, int threads) {
  load_backends();
  cpu_ = name != "metal";
  auto* device = ggml_backend_dev_by_type(cpu_ ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU);
  if (!device) throw std::runtime_error("no ggml " + name + " device");
  backend_.reset(ggml_backend_dev_init(device, nullptr));
  if (!backend_) throw std::runtime_error("cannot start the ggml " + name + " device");
  threads_ = threads > 0 ? threads : vc::platform::within_cpu_limit(std::max(1, int(std::thread::hardware_concurrency()) / 2));
  if (cpu_) {
    // Looked up at run time: release CPU builds load the backend as a module (GGML_BACKEND_DL).
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
    if (!set_threads) throw std::runtime_error("incompatible ggml CPU backend");
    set_threads(backend_.get(), threads_);
  }
}

ggml_backend_buffer_type* Device::weight_buffer_type(ggml_type type, int64_t columns, int64_t rows) const {
  auto* device = ggml_backend_get_device(backend_.get());
  const auto find = [reg = ggml_backend_dev_backend_reg(device)](const char* name) {
    return ggml_backend_reg_get_proc_address(reg, name);
  };
  std::vector<ggml_backend_buffer_type_t> layouts;
  if (const auto listed = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(find("ggml_backend_dev_get_extra_bufts")); cpu_ && listed)
    for (auto* t = listed(device); t && *t; ++t) layouts.push_back(*t);
  // tools/ggml_cpu_repack.patch keeps this one off the list, so that only this engine uses it.
  if (const auto panels = reinterpret_cast<ggml_backend_buffer_type_t (*)()>(find("ggml_backend_cpu_f32_panels_buffer_type")); cpu_ && panels)
    layouts.push_back(panels());
  for (auto* layout : layouts) {
    if (!layout) continue;
    // Whether a layout has a kernel for the type on this CPU shows in the products it accepts.
    const Context probe(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    const Buffer buffer(ggml_backend_buft_alloc_buffer(layout, 0));
    ggml_tensor* weights = ggml_new_tensor_2d(probe.get(), type, columns, rows);
    weights->buffer = buffer.get();
    if (buffer && ggml_backend_dev_supports_op(
                      device, ggml_mul_mat(probe.get(), weights, ggml_new_tensor_2d(probe.get(), GGML_TYPE_F32, columns, 1))))
      return layout;
  }
  return ggml_backend_get_default_buffer_type(backend_.get());
}

bool Device::windows_in_place(const ggml_tensor* weight) const {
  return !cpu_ || (weight->type == GGML_TYPE_F32 &&
                   ggml_backend_buffer_get_type(weight->buffer) != ggml_backend_get_default_buffer_type(backend_.get()));
}

Buffer Device::allocate(ggml_context* tensors, ggml_backend_buffer_type* type) const {
  Buffer buffer(ggml_backend_alloc_ctx_tensors_from_buft(
      tensors, type ? type : ggml_backend_get_default_buffer_type(backend_.get())));
  if (!buffer) throw OutOfMemory("not enough memory for the model");
  return buffer;
}

void Device::compute(ggml_cgraph* graph) const {
  if (ggml_backend_graph_compute(backend_.get(), graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("the ggml graph failed");
}

GraphRunner::GraphRunner(const Device& device, size_t max_nodes)
    : device_(device),
      nodes_(max_nodes),
      arena_bytes_(ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false)),
      allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(device.backend()))) {
  arena_.reset(new char[arena_bytes_]);
}

ggml_context* GraphRunner::begin() {
  context_.reset();
  context_.reset(ggml_init({arena_bytes_, arena_.get(), true}));
  graph_ = ggml_new_graph_custom(context_.get(), nodes_, false);
  return context_.get();
}

void GraphRunner::allocate() {
  if (!ggml_gallocr_alloc_graph(allocator_.get(), graph_)) {
    // A failed reserve keeps the graph's shape without a buffer, and the next call would use it: start over.
    allocator_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(device_.backend())));
    throw std::runtime_error("not enough memory for the ggml graph");
  }
}

size_t GraphRunner::scratch_bytes() const { return ggml_gallocr_get_buffer_size(allocator_.get(), 0); }

}  // namespace kt2n::gg
