// ZONOS3's speaker encoder, MECT-B2 with attentive statistics pooling: 80-bin Kaldi fbank (the WeSpeaker front end)
// -> 14 blocks of grouped convolutions, depthwise time convolution, attention and a 4-expert mixture -> 192 values.
// Mirrors zonos3/models/third_party/antspeaker (backbones/mect.py, poolings.py ASTP). Layout [channels, time, mels].
#include <algorithm>
#include <stdexcept>

#include "model.h"
#include "../wespeaker/fbank.h"

namespace mm_zonos3 {
namespace {

constexpr int kFeatures = 2560;  // channels x mel bands, the same after every block
constexpr int kQueryBlock = 512;

struct Mect {
  const Pack& pack;
  ggml_context* c;

  ggml_tensor* at(const std::string& name) const { return pack.at(name); }
  ggml_tensor* linear(ggml_tensor* x, const std::string& name) const {
    ggml_tensor* y = ggml_mul_mat(c, at(name + ".weight"), x);
    ggml_tensor* bias = pack.find(name + ".bias");
    return bias ? ggml_add(c, y, bias) : y;
  }
  ggml_tensor* batch_norm(ggml_tensor* x, const std::string& name) const {
    return ggml_add(c, ggml_mul(c, x, at(name + ".scale")), at(name + ".shift"));
  }
  ggml_tensor* layer_norm(ggml_tensor* x, const std::string& name) const {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), at(name + ".weight")), at(name + ".bias"));
  }
  // every st-th frame and sf-th band
  ggml_tensor* strided(ggml_tensor* x, int64_t offset, int64_t t, int64_t f, int st, int sf) const {
    return ggml_cont(c, ggml_view_3d(c, x, x->ne[0], t, f, x->nb[1] * st, x->nb[2] * sf, static_cast<size_t>(offset)));
  }
  ggml_tensor* pointwise(ggml_tensor* x, const std::string& name, int st = 1, int sf = 1) const {
    const int64_t t = (x->ne[1] - 1) / st + 1, f = (x->ne[2] - 1) / sf + 1;
    if (st > 1 || sf > 1) x = strided(x, 0, t, f, st, sf);
    ggml_tensor* flat = ggml_reshape_2d(c, x, x->ne[0], t * f);
    ggml_tensor* y = linear(flat, name);
    return ggml_reshape_3d(c, y, y->ne[0], t, f);
  }
  // 3x3 grouped convolution with padding 1 of x [channels, time, mels].
  ggml_tensor* grouped(ggml_tensor* x, const std::string& name, int st, int sf) const {
    ggml_tensor* w = at(name + ".weight");  // [9 * in per group, out per group, groups]
    const int64_t groups = w->ne[2], per = w->ne[0] / 9, out = w->ne[1], channels = per * groups;
    ggml_tensor* image = ggml_permute(c, x, 2, 0, 1, 3);  // [time, mels, channels]; nothing is moved
    if (per == 1 && out == 1 && x->ne[1] > 1) {
      // Depthwise: ggml's direct kernel on the channel-fastest layout, with the taps channel-fastest too, as the CPU,
      // CUDA and Vulkan kernels read them (models/indic/ggml/src/indic_ggml.cpp). One frame is not such a layout.
      ggml_tensor* taps = ggml_reshape_4d(c, w, 3, 3, 1, groups);
      taps = ggml_permute(c, ggml_cont(c, ggml_permute(c, taps, 2, 3, 1, 0)), 3, 2, 0, 1);
      ggml_tensor* y = ggml_conv_2d_dw_direct(c, taps, image, st, sf, 1, 1, 1, 1);
      return ggml_permute(c, y, 1, 2, 0, 3);  // [channels, time, mels]
    }
    // Otherwise im2col writes the nine inputs of every output side by side (all channels of one group, then the next)
    // and one batched product per group does the rest.
    ggml_tensor* kernel = ggml_new_tensor_3d(c, GGML_TYPE_F32, 3, 3, channels);  // only its shape is read
    ggml_tensor* patches = ggml_im2col(c, kernel, ggml_cont(c, image), st, sf, 1, 1, 1, 1, true, GGML_TYPE_F32);
    const int64_t t = patches->ne[1], f = patches->ne[2];  // patches: [9 channels, time, mels]
    patches = ggml_reshape_3d(c, patches, 9 * per, groups, t * f);
    patches = ggml_cont(c, ggml_permute(c, patches, 0, 2, 1, 3));  // [9 per, pixels, groups]
    // a patch is ordered by input channel, then position; the weights by position, then channel
    if (per > 1) {
      ggml_tensor* by_channel = ggml_permute(c, ggml_reshape_4d(c, w, per, 9, out, groups), 1, 0, 2, 3);
      w = ggml_reshape_3d(c, ggml_cont(c, by_channel), 9 * per, out, groups);
    }
    ggml_tensor* y = ggml_mul_mat(c, w, patches);  // [out, pixels, groups]
    y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
    return ggml_reshape_3d(c, y, out * groups, t, f);
  }
  ggml_tensor* unit(ggml_tensor* x, const std::string& p, int st, int sf) const {
    ggml_tensor* h = ggml_relu(c, batch_norm(pointwise(grouped(x, p + "conv1", st, sf), p + "conv_pw1"), p + "bn1"));
    h = ggml_relu(c, batch_norm(pointwise(grouped(h, p + "conv2", 1, 1), p + "conv_pw2"), p + "bn2"));
    ggml_tensor* skip = pack.find(p + "sc.0.weight") ? batch_norm(pointwise(x, p + "sc.0", st, sf), p + "sc.1") : x;
    return ggml_add(c, h, skip);
  }
  // [C, T, F] -> [C F, T], bands outside channels
  ggml_tensor* flatten(ggml_tensor* x) const {
    ggml_tensor* y = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
    return ggml_reshape_2d(c, y, x->ne[0] * x->ne[2], x->ne[1]);
  }
  ggml_tensor* attention(ggml_tensor* h, const std::string& p) const {
    const int64_t t = h->ne[1];
    const auto heads = [&](ggml_tensor* z) {  // [64, t] -> [16, t, 4]
      return ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, z, 16, 4, t), 0, 2, 1, 3));
    };
    ggml_tensor* q = heads(ggml_scale(c, linear(h, p + "q_proj"), 0.25f));
    ggml_tensor* k = heads(linear(h, p + "k_proj"));
    ggml_tensor* v = ggml_cont(c, ggml_permute(c, heads(linear(h, p + "v_proj")), 1, 0, 2, 3));
    ggml_tensor* out = nullptr;
    for (int64_t first = 0; first < t; first += kQueryBlock) {
      const int64_t n = std::min<int64_t>(kQueryBlock, t - first);
      ggml_tensor* part = ggml_view_3d(c, q, 16, n, 4, q->nb[1], q->nb[2], static_cast<size_t>(first) * q->nb[1]);
      ggml_tensor* y = ggml_mul_mat(c, v, ggml_soft_max(c, ggml_mul_mat(c, k, part)));  // [16, n, 4]
      y = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3)), 64, n);
      out = out ? ggml_concat(c, out, y, 1) : y;
    }
    return linear(out, p + "out_proj");
  }
  ggml_tensor* new_gelu(ggml_tensor* x) const {
    ggml_tensor* cube = ggml_mul(c, ggml_mul(c, x, x), x);
    ggml_tensor* inner = ggml_scale(c, ggml_add(c, x, ggml_scale(c, cube, 0.044715f)), 0.7978845608028654f);
    return ggml_scale(c, ggml_add(c, ggml_mul(c, x, ggml_tanh(c, inner)), x), 0.5f);
  }
  ggml_tensor* feed_forward(ggml_tensor* h, const std::string& p) const {
    const int64_t t = h->ne[1];
    ggml_tensor* gate = ggml_soft_max(c, linear(h, p + "moe.gate"));  // [4, t]
    ggml_tensor* experts = ggml_reshape_3d(c, new_gelu(linear(h, p + "moe.experts")), 64, 4, t);
    ggml_tensor* weighted = ggml_mul(c, experts, ggml_reshape_3d(c, gate, 1, 4, t));
    ggml_tensor* sum = ggml_sum_rows(c, ggml_cont(c, ggml_permute(c, weighted, 1, 0, 2, 3)));  // [1, 64, t]
    return linear(new_gelu(ggml_reshape_2d(c, sum, 64, t)), p + "output_dense");
  }
  // depthwise convolution of 113 taps along time, then BatchNorm, GELU and a 1x1 convolution
  ggml_tensor* position(ggml_tensor* h, const std::string& p) const {
    const int64_t t = h->ne[1];
    ggml_tensor* rows = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, h)), t, 1, 64);
    ggml_tensor* filters = at(p + "0.weight");  // [113, 1, 64]
    ggml_tensor* columns = ggml_im2col(c, filters, rows, 1, 0, 56, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor* y = ggml_reshape_2d(c, ggml_mul_mat(c, columns, filters), t, 64);
    y = ggml_add(c, ggml_cont(c, ggml_transpose(c, y)), at(p + "0.bias"));
    return linear(ggml_gelu_erf(c, batch_norm(y, p + "1")), p + "3");
  }
  ggml_tensor* block(ggml_tensor* x, const std::string& p, int units, int st, int sf, bool reduce) const {
    const int64_t time = x->ne[1];
    ggml_tensor* y = x;
    for (int u = 0; u < units; ++u)
      y = unit(y, p + "cnn." + std::to_string(u) + ".", u == 0 ? st : 1, u == 0 ? sf : 1);
    if (reduce) y = batch_norm(pointwise(y, p + "reduce.0"), p + "reduce.1");
    ggml_tensor* x2 = flatten(y);
    ggml_tensor* h = layer_norm(linear(x2, p + "rproj.0"), p + "rproj.1");
    h = ggml_add(c, h, position(h, p + "pos."));
    h = layer_norm(ggml_add(c, h, attention(h, p + "tf.att.")), p + "tf.layer_norm");
    h = layer_norm(ggml_add(c, h, feed_forward(h, p + "tf.ff.")), p + "tf.final_layer_norm");
    ggml_tensor* out = ggml_add(c, linear(h, p + "eproj"), x2);
    if (st > 1) {  // nearest upsampling back to the block's input length
      const int64_t t = out->ne[1];
      ggml_tensor* wide = ggml_new_tensor_3d(c, GGML_TYPE_F32, kFeatures, st, t);
      out = ggml_reshape_2d(c, ggml_repeat(c, ggml_reshape_3d(c, out, kFeatures, 1, t), wide), kFeatures, st * t);
      out = ggml_cont(c, ggml_view_2d(c, out, kFeatures, time, out->nb[1], 0));
    }
    out = ggml_add(c, out, flatten(x));
    ggml_tensor* shaped = ggml_reshape_3d(c, out, y->ne[0], y->ne[2], time);
    return ggml_cont(c, ggml_permute(c, shaped, 0, 2, 1, 3));
  }
};

}  // namespace

std::vector<float> speaker_embedding(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm16k) {
  const size_t cut = std::min(pcm16k.size(), static_cast<size_t>(60 * mm_wespeaker::kSampleRate));
  const std::vector<float> features = mm_wespeaker::fbank({pcm16k.begin(), pcm16k.begin() + static_cast<ptrdiff_t>(cut)});
  const int64_t frames = static_cast<int64_t>(features.size()) / mm_wespeaker::kMels;
  if (frames < 1) throw std::invalid_argument("the reference audio is shorter than 25 ms");
  std::vector<float> mels(features.size());  // [1, time, mels]
  for (int64_t t = 0; t < frames; ++t)
    for (int m = 0; m < mm_wespeaker::kMels; ++m)
      mels[static_cast<size_t>(m * frames + t)] = features[static_cast<size_t>(t * mm_wespeaker::kMels + m)];

  Graph graph(backend);
  Mect m{pack, graph.begin()};
  ggml_context* c = m.c;
  ggml_tensor* x = graph.input(GGML_TYPE_F32, {1, frames, mm_wespeaker::kMels}, mels.data());
  x = ggml_add(c, m.grouped(x, "head.0", 1, 1), ggml_reshape_3d(c, pack.at("head.0.bias"), 32, 1, 1));
  x = m.batch_norm(x, "head.1");

  struct Stage {
    int blocks, later_units;
    bool reduce, first;
  };
  constexpr Stage stages[4] = {{2, 3, true, true}, {4, 3, true, false}, {5, 3, true, false}, {3, 2, false, false}};
  ggml_tensor* fused = nullptr;
  for (int s = 0; s < 4; ++s) {
    for (int b = 0; b < stages[s].blocks; ++b) {
      const bool down = b == 0 && !stages[s].first;  // the stage halves the bands in its first block
      const int st = b == 0 || stages[s].first ? 1 : 2;
      x = m.block(x, "b" + std::to_string(s + 1) + "." + std::to_string(b) + ".", b == 0 ? 3 : stages[s].later_units, st,
                  down ? 2 : 1, stages[s].reduce);
    }
    ggml_tensor* weights = pack.at("fuse");  // [2560, 4]
    ggml_tensor* term = ggml_mul(c, m.flatten(x), ggml_view_1d(c, weights, kFeatures, static_cast<size_t>(s) * weights->nb[1]));
    fused = fused ? ggml_add(c, fused, term) : term;
  }
  ggml_tensor* logits = m.linear(ggml_tanh(c, m.linear(fused, "encoding_layers.linear1")), "encoding_layers.linear2");
  ggml_tensor* attention = ggml_soft_max(c, ggml_cont(c, ggml_transpose(c, logits)));  // [frames, 2560]
  ggml_tensor* values = ggml_cont(c, ggml_transpose(c, fused));
  ggml_tensor* mean = ggml_sum_rows(c, ggml_mul(c, values, attention));
  ggml_tensor* square = ggml_sum_rows(c, ggml_mul(c, ggml_sqr(c, values), attention));
  ggml_tensor* spread = ggml_sqrt(c, ggml_clamp(c, ggml_sub(c, square, ggml_sqr(c, mean)), 1e-7f, 3e38f));
  ggml_tensor* pooled = ggml_concat(c, ggml_reshape_1d(c, mean, kFeatures), ggml_reshape_1d(c, spread, kFeatures), 0);
  std::vector<float> embedding;
  graph.output(ggml_mul_mat(c, pack.at("linear.weight"), m.batch_norm(pooled, "bn")), &embedding);
  graph.run();
  return embedding;
}

}  // namespace mm_zonos3
