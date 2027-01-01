#pragma once

#include "graph_run.h"
#include "vocos_graph.h"
#include "vocos_istft.h"

#include <functional>
#include <span>
#include <vector>

namespace mm_pokka {

class VocosDecoder {
 public:
  // Spectral rows for more latents, or for the end of the stream: the CPU engine's or the CUDA kernels' Vocos.
  using Stream = std::function<std::vector<float>(std::span<const float>, bool flush)>;

  // A given stream must be at its start; without one the decoder runs ggml graphs.
  VocosDecoder(ggml_backend_t backend, ggml_context* weights, Stream own = {});
  std::vector<float> push(std::span<const float> latents, std::vector<float>* spectral_trace = nullptr);
  std::vector<float> finish(std::vector<float>* spectral_trace = nullptr);

 private:
  void wave(std::span<const float> rows, std::vector<float>& output, std::vector<float>* spectral_trace);
  void wave(const ggml_tensor* spectrum, std::vector<float>& output, std::vector<float>* spectral_trace);

  ggml_backend_t backend_;
  ggml_context* weights_;
  Stream own_;
  ContextPtr context_;
  VocosStream state_;
  BufferPtr buffer_{nullptr, ggml_backend_buffer_free};
  VocosIstft istft_;
  bool finished_ = false;
};

}  // namespace mm_pokka
