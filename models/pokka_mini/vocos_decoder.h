#pragma once

#include "graph_run.h"
#include "vocos_graph.h"
#include "vocos_istft.h"

#include <span>
#include <vector>

namespace mm_pokka {

class VocosDecoder {
 public:
  VocosDecoder(ggml_backend_t backend, ggml_context* weights);
  std::vector<float> push(std::span<const float> latents, std::vector<float>* spectral_trace = nullptr);
  std::vector<float> finish(std::vector<float>* spectral_trace = nullptr);

 private:
  void wave(const ggml_tensor* spectrum, std::vector<float>& output, std::vector<float>* spectral_trace);

  ggml_backend_t backend_;
  ggml_context* weights_;
  ContextPtr context_;
  VocosStream state_;
  BufferPtr buffer_{nullptr, ggml_backend_buffer_free};
  VocosIstft istft_;
  bool finished_ = false;
};

}  // namespace mm_pokka
