#include "vocos_graph.h"

#include "graph_weights.h"
#include "vocos_istft.h"

#include <ggml.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_pokka {
namespace {

using detail::linear;
using detail::norm;
using detail::project;
using detail::tensor;

constexpr int64_t kLatentWidth = 32;
constexpr int64_t kWidth = 640;
constexpr int64_t kIntermediateWidth = 3 * kWidth;
constexpr int64_t kUpsample = 8;
constexpr int kPreKernelSize = 3;
constexpr int kPreRightPadding = 1;
constexpr int kDepthwiseKernelSize = 7;
constexpr std::array kRightPadding{1, 1, 1, 1, 1, 1, 0, 0, 0, 0};

ggml_tensor* pre_convolve(ggml_context* graph, ggml_context* weights, ggml_tensor* padded) {
  auto* kernel = tensor(weights, "vocos.pre_conv.conv.weight", kPreKernelSize, kLatentWidth, kWidth);
  auto* bias = tensor(weights, "vocos.pre_conv.conv.bias", kWidth);
  auto* time_major = ggml_cont(graph, ggml_transpose(graph, padded));
  auto* columns = ggml_im2col(graph, kernel, time_major, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
  auto* matrix = ggml_reshape_2d(graph, kernel, kPreKernelSize * kLatentWidth, kWidth);
  return ggml_add(graph, project(graph, matrix, columns), bias);
}

ggml_tensor* depthwise(ggml_context* graph, ggml_context* weights, ggml_tensor* padded, ggml_tensor* residual,
                       const std::string& name) {
  auto* kernel = tensor(weights, name + ".weight", kDepthwiseKernelSize, 1, kWidth);
  auto* bias = tensor(weights, name + ".bias", kWidth);
  auto* taps = ggml_cont(graph, ggml_transpose(graph, ggml_reshape_2d(graph, kernel, kDepthwiseKernelSize, kWidth)));
  auto* acc = ggml_repeat(graph, bias, residual);
  for (int tap = 0; tap < kDepthwiseKernelSize; ++tap) {
    auto* w = ggml_view_1d(graph, taps, kWidth, tap * taps->nb[1]);
    auto* window = ggml_view_2d(graph, padded, kWidth, residual->ne[1], padded->nb[1], tap * padded->nb[1]);
    acc = ggml_add(graph, acc, ggml_mul(graph, window, w));
  }
  return acc;
}

ggml_tensor* pre_features(ggml_context* graph, ggml_context* weights, ggml_tensor* padded) {
  auto* features = norm(graph, weights, pre_convolve(graph, weights, padded), "vocos.pre_norm");
  features = linear(graph, weights, features, "vocos.up_proj", kWidth * kUpsample);
  features = ggml_reshape_2d(graph, features, kWidth, features->ne[1] * kUpsample);
  return norm(graph, weights, features, "vocos.up_norm");
}

ggml_tensor* convnext(ggml_context* graph, ggml_context* weights, ggml_tensor* padded, ggml_tensor* residual,
                      std::size_t layer) {
  const auto name = "vocos.blocks." + std::to_string(layer);
  auto* block = depthwise(graph, weights, padded, residual, name + ".dwconv.conv");
  block = norm(graph, weights, block, name + ".norm");
  block = ggml_gelu_erf(graph, linear(graph, weights, block, name + ".pwconv1", kIntermediateWidth));
  block = linear(graph, weights, block, name + ".pwconv2", kWidth);
  auto* gamma = tensor(weights, name + ".gamma", kWidth);
  return ggml_add(graph, residual, ggml_mul(graph, block, gamma));
}

ggml_tensor* spectrum(ggml_context* graph, ggml_context* weights, ggml_tensor* h) {
  return linear(graph, weights, norm(graph, weights, h, "vocos.final_norm"), "vocos.head", VocosIstft::kRowSize);
}

void check_latents(const ggml_tensor* latents) {
  if (!latents || latents->type != GGML_TYPE_F32 || latents->ne[0] != kLatentWidth || latents->ne[1] < 1
      || latents->ne[2] != 1 || latents->ne[3] != 1) {
    throw std::invalid_argument("Pokka Vocos latents must have shape [32, frames] with float32 values");
  }
}

ggml_tensor* frame_view(ggml_context* graph, ggml_tensor* input, int64_t first, int64_t length) {
  return ggml_view_2d(graph, input, input->ne[0], length, input->nb[1], first * input->nb[1]);
}

ggml_tensor* stage_window(ggml_context* graph, ggml_cgraph* execution, ggml_tensor* input, ggml_tensor* cache,
                          int64_t& available, int right, bool flush) {
  if (!input && !flush) return nullptr;
  const auto held = available;
  auto* history = frame_view(graph, cache, 0, held);
  auto* window = input ? ggml_concat(graph, history, input, 1) : history;
  if (flush) {
    if (right) window = ggml_pad_ext(graph, window, 0, 0, 0, right, 0, 0, 0, 0);
  } else {
    available = std::min<int64_t>(cache->ne[1], window->ne[1]);
    auto* tail = frame_view(graph, window, window->ne[1] - available, available);
    ggml_build_forward_expand(execution, ggml_cpy(graph, tail, frame_view(graph, cache, 0, available)));
  }
  return window->ne[1] > cache->ne[1] ? window : nullptr;
}

}  // namespace

ggml_tensor* build_vocos_graph(ggml_context* graph, ggml_context* weights, ggml_tensor* latents) {
  check_latents(latents);
  auto* h = pre_features(graph, weights, ggml_pad_ext(graph, latents, 0, 0, 1, kPreRightPadding, 0, 0, 0, 0));

  for (std::size_t i = 0; i < kRightPadding.size(); ++i) {
    const auto right = kRightPadding[i];
    auto* padded = ggml_pad_ext(graph, h, 0, 0, kDepthwiseKernelSize - 1 - right, right, 0, 0, 0, 0);
    h = convnext(graph, weights, padded, h, i);
  }
  return spectrum(graph, weights, h);
}

VocosStream make_vocos_stream(ggml_context* cache_context) {
  VocosStream state;
  state.cache[0] = ggml_new_tensor_2d(cache_context, GGML_TYPE_F32, kLatentWidth, kPreKernelSize - 1);
  state.available[0] = kPreKernelSize - 1 - kPreRightPadding;
  for (std::size_t i = 0; i < kRightPadding.size(); ++i) {
    state.cache[i + 1] = ggml_new_tensor_2d(cache_context, GGML_TYPE_F32, kWidth, kDepthwiseKernelSize - 1);
    state.available[i + 1] = kDepthwiseKernelSize - 1 - kRightPadding[i];
  }
  return state;
}

VocosStreamStep build_vocos_stream_step(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights,
                                       const VocosStream& state, ggml_tensor* latents, bool flush) {
  if (latents) check_latents(latents);
  auto available = state.available;
  auto* window = stage_window(graph, execution, latents, state.cache[0], available[0], kPreRightPadding, flush);
  auto* h = window ? pre_features(graph, weights, window) : nullptr;
  for (std::size_t i = 0; i < kRightPadding.size(); ++i) {
    const auto right = kRightPadding[i];
    window = stage_window(graph, execution, h, state.cache[i + 1], available[i + 1], right, flush);
    if (!window) {
      h = nullptr;
      if (!flush) break;
      continue;
    }
    auto* residual = frame_view(graph, window, kDepthwiseKernelSize - 1 - right, window->ne[1] - kDepthwiseKernelSize + 1);
    h = convnext(graph, weights, window, residual, i);
  }
  return {h ? spectrum(graph, weights, h) : nullptr, available};
}

}  // namespace mm_pokka
