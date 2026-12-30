#include "vocos_graph.h"

#include "graph_weights.h"
#include "vocos_istft.h"

#include <ggml.h>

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
constexpr int kDepthwiseKernelSize = 7;
constexpr std::array kRightPadding{1, 1, 1, 1, 1, 1, 0, 0, 0, 0};

ggml_tensor* pre_convolve(ggml_context* graph, ggml_context* weights, ggml_tensor* latents) {
  auto* kernel = tensor(weights, "vocos.pre_conv.conv.weight", kPreKernelSize, kLatentWidth, kWidth);
  auto* bias = tensor(weights, "vocos.pre_conv.conv.bias", kWidth);
  auto* padded = ggml_pad_ext(graph, latents, 0, 0, 1, 1, 0, 0, 0, 0);
  auto* time_major = ggml_cont(graph, ggml_transpose(graph, padded));
  auto* columns = ggml_im2col(graph, kernel, time_major, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
  auto* matrix = ggml_reshape_2d(graph, kernel, kPreKernelSize * kLatentWidth, kWidth);
  return ggml_add(graph, project(graph, matrix, columns), bias);
}

ggml_tensor* depthwise(ggml_context* graph, ggml_context* weights, ggml_tensor* x, const std::string& name,
                       int right) {
  const int left = kDepthwiseKernelSize - 1 - right;
  auto* kernel = tensor(weights, name + ".weight", kDepthwiseKernelSize, 1, kWidth);
  auto* bias = tensor(weights, name + ".bias", kWidth);
  auto* taps = ggml_cont(graph, ggml_transpose(graph, ggml_reshape_2d(graph, kernel, kDepthwiseKernelSize, kWidth)));
  auto* padded = ggml_pad_ext(graph, x, 0, 0, left, right, 0, 0, 0, 0);
  auto* acc = ggml_repeat(graph, bias, x);
  for (int tap = 0; tap < kDepthwiseKernelSize; ++tap) {
    auto* w = ggml_view_1d(graph, taps, kWidth, tap * taps->nb[1]);
    auto* window = ggml_view_2d(graph, padded, kWidth, x->ne[1], padded->nb[1], tap * padded->nb[1]);
    acc = ggml_add(graph, acc, ggml_mul(graph, window, w));
  }
  return acc;
}

}  // namespace

ggml_tensor* build_vocos_graph(ggml_context* graph, ggml_context* weights, ggml_tensor* latents) {
  if (!latents || latents->type != GGML_TYPE_F32 || latents->ne[0] != kLatentWidth || latents->ne[1] < 1
      || latents->ne[2] != 1 || latents->ne[3] != 1) {
    throw std::invalid_argument("Pokka Vocos latents must have shape [32, frames] with float32 values");
  }

  auto* h = norm(graph, weights, pre_convolve(graph, weights, latents), "vocos.pre_norm");
  h = linear(graph, weights, h, "vocos.up_proj", kWidth * kUpsample);
  h = ggml_reshape_2d(graph, h, kWidth, latents->ne[1] * kUpsample);
  h = norm(graph, weights, h, "vocos.up_norm");

  for (std::size_t i = 0; i < kRightPadding.size(); ++i) {
    const auto name = "vocos.blocks." + std::to_string(i);
    auto* block = depthwise(graph, weights, h, name + ".dwconv.conv", kRightPadding[i]);
    block = norm(graph, weights, block, name + ".norm");
    block = ggml_gelu_erf(graph, linear(graph, weights, block, name + ".pwconv1", kIntermediateWidth));
    block = linear(graph, weights, block, name + ".pwconv2", kWidth);
    auto* gamma = tensor(weights, name + ".gamma", kWidth);
    h = ggml_add(graph, h, ggml_mul(graph, block, gamma));
  }
  return linear(graph, weights, norm(graph, weights, h, "vocos.final_norm"), "vocos.head", VocosIstft::kRowSize);
}

}  // namespace mm_pokka
