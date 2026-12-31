#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mm_pokka {

using ContextPtr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using BufferPtr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

class GraphRun {
 public:
  struct Input {
    ggml_tensor* tensor;
    const void* data;
    std::size_t bytes;
  };

  explicit GraphRun(ggml_backend_t backend)
      : backend_(backend),
        context_(ggml_init({kNodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true}), ggml_free),
        allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {
    if (!context_ || !allocator_) throw std::runtime_error("cannot allocate the Pokka Mini graph context");
    execution_ = ggml_new_graph_custom(context_.get(), kNodes, false);
  }

  ggml_context* get() const { return context_.get(); }
  ggml_cgraph* execution() const { return execution_; }

  ggml_tensor* input(int64_t width, int64_t frames, ggml_type type = GGML_TYPE_F32) {
    auto* value = ggml_new_tensor_2d(context_.get(), type, width, frames);
    ggml_set_input(value);
    return value;
  }

  void compute(std::initializer_list<ggml_tensor*> outputs, std::initializer_list<Input> inputs) {
    plan(outputs);
    run(inputs);
  }

  // A planned graph keeps its buffers and can run again with new inputs; the CUDA backend then replays it
  // as one captured CUDA graph, which spends almost nothing on launching its kernels.
  void plan(std::initializer_list<ggml_tensor*> outputs) {
    for (auto* output : outputs) {
      ggml_set_output(output);
      ggml_build_forward_expand(execution_, output);
    }
    keep_float32_products();
    if (!ggml_gallocr_alloc_graph(allocator_.get(), execution_)) {
      throw std::runtime_error("cannot allocate the Pokka Mini graph buffers");
    }
  }

  void run(std::initializer_list<Input> inputs) {
    for (const auto& [tensor, data, bytes] : inputs) {
      if (bytes != ggml_nbytes(tensor)) throw std::runtime_error("Pokka graph input size mismatch");
      ggml_backend_tensor_set(tensor, data, 0, bytes);
    }
    const auto result = ggml_backend_graph_compute(backend_, execution_);
    if (result != GGML_STATUS_SUCCESS) throw std::runtime_error("Pokka Mini ggml status " + std::to_string(result));
  }

 private:
  // Metal multiplies two float32 operands in half precision unless the node asks for float32, which moves the
  // Vocos spectrum of the f32 pack away from the CPU's.
  void keep_float32_products() {
    auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_));
    if (std::string_view(ggml_backend_reg_name(registry)) != "MTL") return;
    for (int i = 0; i < ggml_graph_n_nodes(execution_); ++i) {
      auto* node = ggml_graph_node(execution_, i);
      if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32)
        ggml_prec_set_src(node, GGML_PREC_F32, 1);
    }
  }

  static constexpr std::size_t kNodes = 1024;
  ggml_backend_t backend_;
  ContextPtr context_;
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator_;
  ggml_cgraph* execution_ = nullptr;
};

template <class T>
GraphRun::Input make_input(ggml_tensor* value, const std::vector<T>& data) {
  return {value, data.data(), data.size() * sizeof(T)};
}

inline std::vector<float> floats(const ggml_tensor* output) {
  if (output->type != GGML_TYPE_F32 || !ggml_is_contiguous(output)) {
    throw std::runtime_error("Pokka graph expected contiguous float32 output");
  }
  std::vector<float> data(ggml_nelements(output));
  ggml_backend_tensor_get(output, data.data(), 0, ggml_nbytes(output));
  return data;
}

}  // namespace mm_pokka
