#include "gpu_step.h"

#include "graph_weights.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace mm_pokka {
namespace {

gpu::Matrix matrix(ggml_context* weights, const std::string& name, int in, int out) {
  const auto* w = detail::projection_weights(weights, name, in, out);
  return {static_cast<const char*>(w->data), w->nb[1], in, out,
          w->type == GGML_TYPE_F32 ? gpu::kF32 : w->type == GGML_TYPE_F16 ? gpu::kF16 : gpu::kQ8};
}

const float* values(ggml_context* weights, const std::string& name, int n0, int n1 = 1) {
  return static_cast<const float*>(detail::tensor(weights, name, n0, n1)->data);
}

gpu::Linear biased(ggml_context* weights, const std::string& name, int in, int out) {
  return {matrix(weights, name + ".weight", in, out), values(weights, name + ".bias", out)};
}

std::vector<gpu::Region> regions(ggml_context* weights) {
  std::vector<gpu::Region> out;
  std::vector<ggml_backend_buffer_t> seen;
  for (auto* t = ggml_get_first_tensor(weights); t; t = ggml_get_next_tensor(weights, t)) {
    if (!t->buffer || std::find(seen.begin(), seen.end(), t->buffer) != seen.end()) continue;
    seen.push_back(t->buffer);
    out.push_back({ggml_backend_buffer_get_base(t->buffer), ggml_backend_buffer_get_size(t->buffer)});
  }
  return out;
}

}  // namespace

std::unique_ptr<gpu::Step> make_gpu_step(ggml_context* weights, const ggml_tensor* time, int device) {
  constexpr int width = 640, head = 64, ffn = 1920, flow = 768, latent = 32;
  gpu::StepWeights w;
  w.regions = regions(weights);
  w.input = matrix(weights, "lm.input_linear.weight", latent, width);
  w.eos = matrix(weights, "lm.out_eos.weight", width, 1);
  w.eos_bias = values(weights, "lm.out_eos.bias", 1);
  w.out_norm = values(weights, "lm.out_norm.weight", width);
  w.time = static_cast<const float*>(time->data);
  w.regions.push_back({ggml_backend_buffer_get_base(time->buffer), ggml_backend_buffer_get_size(time->buffer)});
  for (int i = 0; i < 12; ++i) {
    const auto name = "lm.block." + std::to_string(i);
    const auto attention = name + ".self_attn";
    auto& b = w.blocks[i];
    b.qgkv = matrix(weights, attention + ".in_proj.weight", width, 2 * (width + 2 * head));
    b.out = matrix(weights, attention + ".out_proj.weight", width, width);
    b.up = matrix(weights, name + ".linear1.weight", width, 2 * ffn);
    b.up.out = ffn;  // the kernel reads the gate rows behind the first half
    b.down = matrix(weights, name + ".linear2.weight", ffn, width);
    b.norm1 = values(weights, name + ".norm1.weight", width);
    b.norm1_post = values(weights, name + ".norm1_post.weight", width);
    b.norm2 = values(weights, name + ".norm2.weight", width);
    b.norm2_post = values(weights, name + ".norm2_post.weight", width);
    b.q_norm = values(weights, attention + ".q_norm.weight", head);
    b.k_norm = values(weights, attention + ".k_norm.weight", head);
    if (i) {
      float logit[2];
      ggml_backend_tensor_get(detail::tensor(weights, attention + ".v_res_logit", 1, 2), logit, 0, sizeof(logit));
      for (int h = 0; h < 2; ++h) w.mix[2 * i + h] = 1.0f / (1.0f + std::exp(-logit[h]));
    }
  }
  w.flow_input = biased(weights, "flow.input_proj", latent, flow);
  w.flow_cond = biased(weights, "flow.cond_embed", width, flow);
  for (int i = 0; i < 6; ++i) {
    const auto name = "flow.res_blocks." + std::to_string(i);
    w.flow[i] = {biased(weights, name + ".adaLN_modulation.1", flow, 3 * flow), biased(weights, name + ".mlp.0", flow, flow),
                 biased(weights, name + ".mlp.2", flow, flow), values(weights, name + ".in_ln.weight", flow),
                 values(weights, name + ".in_ln.bias", flow)};
  }
  w.final_mods = biased(weights, "flow.final_layer.adaLN_modulation.1", flow, 2 * flow);
  w.final_linear = biased(weights, "flow.final_layer.linear", flow, latent);
  return std::make_unique<gpu::Step>(device, w);
}

std::unique_ptr<gpu::Vocoder> make_gpu_vocoder(ggml_context* weights, int device) {
  constexpr int width = 640, latent = 32, spectrum = 962;
  gpu::VocosWeights w;
  w.regions = regions(weights);
  const auto* kernel = detail::tensor(weights, "vocos.pre_conv.conv.weight", 3, latent, width);
  w.pre = {{static_cast<const char*>(kernel->data), 3 * latent * sizeof(float), 3 * latent, width, gpu::kF32},
           values(weights, "vocos.pre_conv.conv.bias", width)};
  w.up = biased(weights, "vocos.up_proj", width, width * 8);
  w.head = biased(weights, "vocos.head", width, spectrum);
  w.pre_norm = values(weights, "vocos.pre_norm.weight", width);
  w.pre_norm_bias = values(weights, "vocos.pre_norm.bias", width);
  w.up_norm = values(weights, "vocos.up_norm.weight", width);
  w.up_norm_bias = values(weights, "vocos.up_norm.bias", width);
  w.final_norm = values(weights, "vocos.final_norm.weight", width);
  w.final_norm_bias = values(weights, "vocos.final_norm.bias", width);
  bool readable = w.up.w.type != gpu::kQ8 && w.head.w.type != gpu::kQ8;
  for (int i = 0; i < 10; ++i) {
    const auto name = "vocos.blocks." + std::to_string(i);
    auto& b = w.blocks[i];
    b.kernel = static_cast<const float*>(detail::tensor(weights, name + ".dwconv.conv.weight", 7, 1, width)->data);
    b.bias = values(weights, name + ".dwconv.conv.bias", width);
    b.gamma = values(weights, name + ".gamma", width);
    b.norm = values(weights, name + ".norm.weight", width);
    b.norm_bias = values(weights, name + ".norm.bias", width);
    b.up = biased(weights, name + ".pwconv1", width, 3 * width);
    b.down = biased(weights, name + ".pwconv2", 3 * width, width);
    readable = readable && b.up.w.type != gpu::kQ8 && b.down.w.type != gpu::kQ8;
  }
  return readable ? std::make_unique<gpu::Vocoder>(device, w) : nullptr;
}

}  // namespace mm_pokka
