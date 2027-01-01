// The weights that the graph reads. A GPU gets a copy of them, a CPU reads the mapped pack unless they are widened.
#pragma once

#include "pack.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <string>
#include <vector>

namespace mm_qwen3_aligner {

struct ContextDeleter {
  void operator()(ggml_context* c) const { ggml_free(c); }
};

struct Linear {
  ggml_tensor *w, *b;  // b: the bias, or null
};

class Weights {
 public:
  Weights(const Pack& pack, ggml_backend_t backend, bool widen);  // both have to outlive this; widen: BF16 matrices become F32
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  ggml_tensor* vector(const std::string& name, int64_t n0, int64_t n1 = 1) { return add(pack_.find(name, false, n0, n1)); }
  ggml_tensor* matrix(const std::string& name, int64_t in, int64_t out) { return add(pack_.find(name, true, in, out)); }
  ggml_tensor* kernel(const std::string& name, int64_t in, int64_t out);  // of a convolution: F32 where the device takes no BF16 ones
  Linear linear(const std::string& name, int64_t in, int64_t out, bool bias = true) {
    return {matrix(name + ".weight", in, out), bias ? vector(name + ".bias", out) : nullptr};
  }
  // Loads what was asked for.
  void load();

 private:
  struct Upload {
    ggml_tensor *to, *from;
  };
  ggml_tensor* add(ggml_tensor* from, bool widen = false);
  bool on_cpu() const { return ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU; }
  void widen(const Upload& upload, const uint8_t* bytes);

  const Pack& pack_;
  ggml_backend_t backend_;
  bool widen_;
  ggml_context* context_;
  ggml_backend_buffer_t buffer_ = nullptr, stage_ = nullptr;  // stage_: BF16 weights on their way to F32 ones
  std::vector<Upload> uploads_;
};

}  // namespace mm_qwen3_aligner
