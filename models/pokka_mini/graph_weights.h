#pragma once

#include <ggml.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_pokka::detail {

inline ggml_tensor* weight(ggml_context* weights, const std::string& name) {
  auto* value = ggml_get_tensor(weights, name.c_str());
  if (!value || value->type != GGML_TYPE_F32) {
    throw std::runtime_error("Pokka Mini needs the float32 tensor " + name);
  }
  return value;
}

inline ggml_tensor* tensor(ggml_context* weights, const std::string& name, int64_t ne0, int64_t ne1 = 1,
                           int64_t ne2 = 1) {
  auto* value = weight(weights, name);
  if (value->ne[0] != ne0 || value->ne[1] != ne1 || value->ne[2] != ne2 || value->ne[3] != 1) {
    throw std::runtime_error("Pokka Mini tensor has an unexpected shape: " + name);
  }
  return value;
}

inline ggml_tensor* projection_weights(ggml_context* weights, const std::string& name, int64_t in = 0, int64_t out = 0) {
  auto* value = ggml_get_tensor(weights, name.c_str());
  if (!value || (value->type != GGML_TYPE_F32 && value->type != GGML_TYPE_F16 && value->type != GGML_TYPE_Q8_0)
      || (in && value->ne[0] != in) || (out && value->ne[1] != out) || value->ne[2] != 1 || value->ne[3] != 1) {
    throw std::runtime_error("Pokka Mini projection has an unexpected shape or type: " + name);
  }
  return value;
}

inline ggml_tensor* project(ggml_context* graph, ggml_tensor* weight, ggml_tensor* input) {
  auto* result = ggml_mul_mat(graph, weight, input);
  ggml_prec_set_acc(result, GGML_PREC_F32);
  return result;
}

inline ggml_tensor* linear(ggml_context* graph, ggml_context* weights, ggml_tensor* x, const std::string& name,
                            int64_t width) {
  auto* w = projection_weights(weights, name + ".weight", x->ne[0], width);
  auto* bias = tensor(weights, name + ".bias", width);
  return ggml_add(graph, project(graph, w, x), bias);
}

inline ggml_tensor* norm(ggml_context* graph, ggml_context* weights, ggml_tensor* x, const std::string& name) {
  auto* scale = tensor(weights, name + ".weight", x->ne[0]);
  auto* bias = tensor(weights, name + ".bias", x->ne[0]);
  return ggml_add(graph, ggml_mul(graph, ggml_norm(graph, x, 1.0e-6f), scale), bias);
}

}  // namespace mm_pokka::detail
