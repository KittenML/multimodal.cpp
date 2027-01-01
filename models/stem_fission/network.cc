// Tensor layouts below are ggml's: ne0 first. "[d, len, batch]" is d values per token, len tokens per sequence.
#include "network.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>

#include "dsp.h"
#include "ggml-alloc.h"
#include "request.h"

namespace vc::stem_fission {
namespace {

constexpr int kFft = 2048, kHop = 441, kBins = kFft / 2 + 1;
constexpr int kEncRate = 24000, kStep = 960, kPatches = 8, kPooled = 1024, kLayers = 25;
constexpr int kDim = 384, kHeadsSep = 6, kHeadDim = 64, kBands = 128, kSpectral = 128, kSpectralHeads = 4;
constexpr int kEncDim = 1024, kEncHeads = 16, kEncDepth = 24;
constexpr int kStrides[9] = {1, 1, 2, 4, 8, 8, 4, 2, 1};  // the adapters: the input, then the eight axial layers

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A graph with its inputs' values, built once per feature length and reused.
struct Graph {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
  ggml_cgraph* gf = nullptr;
  std::map<std::string, ggml_tensor*> in;
  std::vector<ggml_tensor*> out;
  std::map<std::string, std::vector<float>> constant;  // uploaded after every allocation
};

class Builder {
 public:
  Builder(const Component& weights, Graph& graph) : w_(&weights), g_(graph) {
    constexpr size_t kNodes = 32768;
    g_.ctx.reset(ggml_init({ggml_tensor_overhead() * 2 * kNodes + ggml_graph_overhead_custom(kNodes, false), nullptr, true}));
    if (!g_.ctx) throw std::runtime_error("out of memory");
    ctx = g_.ctx.get();
    g_.gf = ggml_new_graph_custom(ctx, kNodes, false);
  }
  ggml_context* ctx;
  void use(const Component& weights) { w_ = &weights; }  // the names that follow are this file's

  ggml_tensor* weight(const std::string& name) const {
    ggml_tensor* t = w_->get(name.c_str());
    if (!t) throw std::runtime_error("no tensor " + name);
    return t;
  }
  ggml_tensor* input(const std::string& name, ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
    ggml_tensor* t = ggml_new_tensor_4d(ctx, type, a, b, c, d);
    ggml_set_input(t);
    g_.in[name] = t;
    return t;
  }
  void output(ggml_tensor* t) {
    ggml_set_output(t);
    g_.out.push_back(t);
    ggml_build_forward_expand(g_.gf, t);
  }

  ggml_tensor* cont(ggml_tensor* t) { return ggml_cont(ctx, t); }
  ggml_tensor* permute(ggml_tensor* t, int a0, int a1, int a2, int a3) {
    return cont(ggml_permute(ctx, t, a0, a1, a2, a3));
  }
  ggml_tensor* reshape(ggml_tensor* t, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
    return ggml_reshape_4d(ctx, t, a, b, c, d);
  }
  ggml_tensor* linear(const std::string& name, ggml_tensor* x, bool bias = true) {
    ggml_tensor* y = ggml_mul_mat(ctx, weight(name + ".weight"), x);
    return bias ? ggml_add(ctx, y, weight(name + ".bias")) : y;
  }
  ggml_tensor* layer_norm(const std::string& name, ggml_tensor* x) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), weight(name + ".weight")), weight(name + ".bias"));
  }
  ggml_tensor* rms_norm(const std::string& name, ggml_tensor* x, float eps = 1e-24f) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight(name + ".weight"));
  }
  ggml_tensor* silu_gate(ggml_tensor* value, ggml_tensor* gate) { return ggml_mul(ctx, value, ggml_silu(ctx, gate)); }
  // Half `part` (0 or 1) of the first dimension.
  ggml_tensor* half(ggml_tensor* x, int part) {
    const int64_t n = x->ne[0] / 2;
    return cont(ggml_view_4d(ctx, x, n, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], part * n * x->nb[0]));
  }

  // q, k and v [d, len, heads, batch]; returns [d, heads, lq, batch], so that joining the heads is a reshape.
  ggml_tensor* attend(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v) {
    return ggml_flash_attn_ext(ctx, q, k, v, nullptr, float(1.0 / std::sqrt(double(q->ne[0]))), 0.0f, 0.0f);
  }

  // The same with a learned bias [lk, lq, heads], which flash attention cannot add here (CUDA has no kernel for a mask
  // per head with batched queries); q is broadcast over the batch. The batch is taken kFrames at a time, because the
  // scores of a whole chunk are 1.7 GB.
  ggml_tensor* biased_attend(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* bias) {
    constexpr int64_t kFrames = 128;
    const float scale = float(1.0 / std::sqrt(double(q->ne[0])));
    const auto slice = [&](ggml_tensor* t, int64_t first, int64_t n) {
      return ggml_view_4d(ctx, t, t->ne[0], t->ne[1], t->ne[2], n, t->nb[1], t->nb[2], t->nb[3], first * t->nb[3]);
    };
    ggml_tensor* joined = nullptr;
    for (int64_t first = 0; first < k->ne[3]; first += kFrames) {
      const int64_t n = std::min(kFrames, k->ne[3] - first);
      ggml_tensor* one_q = cont(slice(q, first, n));
      ggml_tensor* scores = ggml_mul_mat(ctx, cont(slice(k, first, n)), one_q);  // [lk, lq, heads, n]
      ggml_tensor* p = ggml_soft_max(ctx, ggml_add(ctx, ggml_scale(ctx, scores, scale), bias));
      ggml_tensor* out = ggml_mul_mat(ctx, permute(cont(slice(v, first, n)), 1, 0, 2, 3), p);  // [d, lq, heads, n]
      out = permute(out, 0, 2, 1, 3);
      joined = joined ? ggml_concat(ctx, joined, out, 3) : out;
    }
    return joined;
  }

  // ggml_rope_ext takes [d, heads, len, batch]: the positions run along the third dimension.
  ggml_tensor* rope(ggml_tensor* x) {
    const int64_t len = x->ne[2];
    const std::string key = "positions" + std::to_string(len);
    if (!g_.in.count(key)) {
      input(key, GGML_TYPE_I32, len);
      std::vector<float>& values = g_.constant[key];
      values.resize(len);
      for (int64_t i = 0; i < len; ++i) values[i] = float(i);
    }
    return ggml_rope_ext(ctx, x, g_.in.at(key), nullptr, int(x->ne[0]), GGML_ROPE_TYPE_NORMAL, int(len), 10000.0f, 1.0f,
                         0.0f, 1.0f, 32.0f, 1.0f);
  }

  // [d, heads, len, batch] to [heads * d, len, batch]
  ggml_tensor* join_heads(ggml_tensor* x) { return reshape(x, x->ne[0] * x->ne[1], x->ne[2], x->ne[3]); }
  // [heads * d * parts, len, batch] to the part's [d, len, heads, batch]. With `rotary`, each pair of adjacent channels
  // is rotated by position * 10000^(-2i/d).
  ggml_tensor* split_heads(ggml_tensor* x, int part, int heads, int d, bool rotary = false) {
    ggml_tensor* y = cont(ggml_view_3d(ctx, x, int64_t(heads) * d, x->ne[1], x->ne[2], x->nb[1], x->nb[2],
                                       size_t(part) * heads * d * x->nb[0]));
    y = reshape(y, d, heads, x->ne[1], x->ne[2]);
    if (rotary) y = rope(y);
    return permute(y, 0, 2, 1, 3);
  }

  // Convolution of [W, H, C, N] with weights [KW, KH, IC, OC], "same" padding, plus the bias.
  ggml_tensor* conv3x3(const std::string& name, ggml_tensor* x) {
    ggml_tensor* y = ggml_conv_2d_direct(ctx, weight(name + ".weight"), x, 1, 1, 1, 1, 1, 1);
    return ggml_add(ctx, y, reshape(weight(name + ".bias"), 1, 1, y->ne[2]));
  }
  // Depthwise convolution along the sequence: x [C, len, batch] to [C, len', batch].
  ggml_tensor* depthwise(const std::string& name, ggml_tensor* x, int stride, int pad) {
    ggml_tensor* kernel = weight(name + ".weight");  // [K, 1, C]
    const int64_t channels = x->ne[0], batch = x->ne[2];
    ggml_tensor* in = permute(x, 2, 0, 3, 1);  // [len, 1, C, batch]
    ggml_tensor* y = ggml_conv_2d_dw_direct(ctx, reshape(kernel, kernel->ne[0], 1, 1, channels), in, stride, 1, pad, 0, 1, 1);
    y = ggml_add(ctx, y, reshape(weight(name + ".bias"), 1, 1, channels));
    const int64_t len = y->ne[0];
    return reshape(permute(reshape(y, len, channels, batch), 1, 0, 2, 3), channels, len, batch);
  }

 private:
  const Component* w_;
  Graph& g_;
};

// ---------------------------------------------------------------------------------------------------- audio encoder
// patches [64, tokens] (tokens = steps * 8, step major), cos and sin [64, tokens], pairs [64, 64].
// Returns the 25 pooled layers [1024, steps].
std::vector<ggml_tensor*> build_encoder(Builder& b, int64_t steps) {
  ggml_context* ctx = b.ctx;
  const int64_t tokens = steps * kPatches;
  ggml_tensor* patches = b.input("patches", GGML_TYPE_F32, 64, tokens);
  ggml_tensor* cos = b.input("cos", GGML_TYPE_F32, kHeadDim, tokens);
  ggml_tensor* sin = b.input("sin", GGML_TYPE_F32, kHeadDim, tokens);
  ggml_tensor* pairs = b.input("pairs", GGML_TYPE_F32, kHeadDim, kHeadDim);

  ggml_tensor* x = ggml_mul_mat(ctx, b.reshape(b.weight("patch_embedding.weight"), 64, kEncDim), patches);
  x = b.layer_norm("patch_norm", ggml_add(ctx, x, b.weight("patch_embedding.bias")));
  std::vector<ggml_tensor*> layers;
  const auto pool = [&](ggml_tensor* t) {  // averages each run of 8 channels, then joins the 8 patches of a step
    ggml_tensor* runs = b.reshape(t, kEncDim / 128, int64_t(128) * tokens);
    layers.push_back(b.reshape(ggml_mean(ctx, runs), kPooled, steps));
  };
  pool(x);
  // Rotating a pair (x[2i], x[2i+1]) is done as halves: `pairs` moves the even channels first, the same for q and k,
  // which leaves their dot products unchanged.
  const auto rotate = [&](ggml_tensor* q) {  // [64, tokens, heads]
    ggml_tensor* y = ggml_mul_mat(ctx, pairs, q);
    ggml_tensor* swapped = ggml_concat(ctx, b.half(y, 1), b.half(y, 0), 0);
    return ggml_add(ctx, ggml_mul(ctx, y, b.reshape(cos, kHeadDim, tokens)),
                    ggml_mul(ctx, swapped, b.reshape(sin, kHeadDim, tokens)));
  };
  for (int i = 0; i < kEncDepth; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    ggml_tensor* qkv = b.linear(p + "qkv", b.layer_norm(p + "attention_norm", x));  // [3072, tokens]
    ggml_tensor* q = rotate(b.split_heads(qkv, 0, kEncHeads, kHeadDim));
    ggml_tensor* k = rotate(b.split_heads(qkv, 1, kEncHeads, kHeadDim));
    ggml_tensor* v = b.split_heads(qkv, 2, kEncHeads, kHeadDim);
    ggml_tensor* attended = b.join_heads(b.attend(q, k, v));
    x = ggml_add(ctx, x, b.linear(p + "attention_out", attended));
    ggml_tensor* h = b.linear(p + "feed_forward_in", b.layer_norm(p + "feed_forward_norm", x));  // [8192, tokens]
    ggml_tensor* gated = b.silu_gate(b.half(h, 1), b.half(h, 0));
    x = ggml_add(ctx, x, b.linear(p + "feed_forward_out", gated));
    pool(i + 1 < kEncDepth ? x : b.layer_norm("norm", x));
  }
  return layers;
}

// The pooled layers, linearly interpolated from encoder steps to separator frames and layer normalised:
// [1024, 25, frames]. `left`, `right` and `weight` say which two steps a frame lies between.
ggml_tensor* interpolate(Builder& b, std::vector<ggml_tensor*> layers, int64_t steps, int64_t frames) {
  ggml_context* ctx = b.ctx;
  for (ggml_tensor*& layer : layers) layer = b.reshape(layer, kPooled, 1, steps);
  while (layers.size() > 1) {  // joined as a balanced tree: a chain would copy quadratically
    std::vector<ggml_tensor*> next;
    for (size_t i = 0; i + 1 < layers.size(); i += 2) next.push_back(ggml_concat(ctx, layers[i], layers[i + 1], 1));
    if (layers.size() % 2) next.push_back(layers.back());
    layers.swap(next);
  }
  ggml_tensor* rows = b.reshape(layers[0], int64_t(kPooled) * kLayers, steps);
  ggml_tensor* left = ggml_get_rows(ctx, rows, b.input("left", GGML_TYPE_I32, frames));
  ggml_tensor* right = ggml_get_rows(ctx, rows, b.input("right", GGML_TYPE_I32, frames));
  ggml_tensor* weight = b.input("weight", GGML_TYPE_F32, 1, frames);
  ggml_tensor* between = ggml_add(ctx, left, ggml_mul(ctx, ggml_sub(ctx, right, left), weight));
  return ggml_norm(ctx, b.reshape(between, kPooled, kLayers, frames), 1e-5f);
}

// ---------------------------------------------------------------------------------------------------- separator
// x [384, len, batch]
ggml_tensor* transformer_block(Builder& b, const std::string& p, ggml_tensor* x, bool conv) {
  ggml_context* ctx = b.ctx;
  ggml_tensor* a = b.rms_norm(p + "attention.norm", x);
  ggml_tensor* qkv = b.linear(p + "attention.qkv", a, false);  // [1152, len, batch]
  ggml_tensor* q = b.split_heads(qkv, 0, kHeadsSep, kHeadDim, true);
  ggml_tensor* k = b.split_heads(qkv, 1, kHeadsSep, kHeadDim, true);
  ggml_tensor* v = b.split_heads(qkv, 2, kHeadsSep, kHeadDim);
  ggml_tensor* attended = b.attend(q, k, v);  // [64, 6, len, batch]
  ggml_tensor* gain = b.reshape(b.weight(p + "attention.value_gain"), 1, kHeadsSep);
  attended = ggml_add(ctx, attended, ggml_mul(ctx, b.permute(v, 0, 2, 1, 3), gain));
  ggml_tensor* gate = ggml_sigmoid(ctx, b.linear(p + "attention.gate", a));  // [6, len, batch]
  attended = ggml_mul(ctx, attended, b.reshape(gate, 1, kHeadsSep, gate->ne[1], gate->ne[2]));
  x = ggml_add(ctx, x, b.linear(p + "attention.out", b.join_heads(attended), false));
  if (conv) {
    ggml_tensor* h = b.linear(p + "conv.proj_in", b.rms_norm(p + "conv.norm_in", x));  // [768, len, batch]
    h = ggml_mul(ctx, b.half(h, 0), ggml_sigmoid(ctx, b.half(h, 1)));
    h = b.depthwise(p + "conv.conv", h, 1, 4);
    h = ggml_silu(ctx, b.rms_norm(p + "conv.norm_out", h));
    x = ggml_add(ctx, x, b.linear(p + "conv.proj_out", h));
  }
  ggml_tensor* h = b.linear(p + "feed_forward.1", b.rms_norm(p + "feed_forward.0", x));
  x = ggml_add(ctx, x, b.linear(p + "feed_forward.3", ggml_gelu_erf(ctx, h)));
  return b.rms_norm(p + "norm", x);
}

// x [128, keys, frames] to [128, queries, frames], with learned queries and a bias per (head, query, key).
ggml_tensor* spectral_attention(Builder& b, const std::string& p, ggml_tensor* x) {
  ggml_context* ctx = b.ctx;
  const int64_t keys = x->ne[1], frames = x->ne[2], d = kSpectral / kSpectralHeads;
  ggml_tensor* kv = b.linear(p + "key_value", b.rms_norm(p + "norm", x, 1e-6f), false);  // [256, keys, frames]
  kv = b.reshape(kv, 2 * d, kSpectralHeads, keys, frames);
  ggml_tensor* k = b.permute(b.half(kv, 0), 0, 2, 1, 3);  // [32, keys, 4, frames]
  ggml_tensor* v = b.permute(b.half(kv, 1), 0, 2, 1, 3);
  ggml_tensor* queries = b.weight(p + "queries");  // [32, queries, 4]
  const int64_t n = queries->ne[1];
  ggml_tensor* q = ggml_repeat_4d(ctx, queries, d, n, kSpectralHeads, frames);
  ggml_tensor* y = b.join_heads(b.biased_attend(q, k, v, b.weight(p + "bias")));  // [128, queries, frames]
  y = b.linear(p + "out", y, false);
  ggml_tensor* h = b.linear(p + "feed_forward_in", b.rms_norm(p + "feed_forward_norm", y, 1e-6f));  // [512, ...]
  ggml_tensor* gated = b.silu_gate(b.half(h, 0), b.half(h, 1));
  return ggml_add(ctx, y, b.linear(p + "feed_forward_out", gated));
}

// features [1024, 25, frames'] to [384, frames'].
ggml_tensor* adapter(Builder& b, const std::string& p, ggml_tensor* features) {
  ggml_context* ctx = b.ctx;
  const int64_t frames = features->ne[2];
  ggml_tensor* x = ggml_mul(ctx, features, b.reshape(b.weight(p + "layer_weight"), kPooled, kLayers, 1));
  x = ggml_sum_rows(ctx, b.permute(x, 1, 0, 2, 3));  // [1, 1024, frames']
  x = ggml_add(ctx, b.reshape(x, kPooled, frames), b.weight(p + "layer_bias"));
  x = b.linear(p + "proj_out", ggml_gelu_erf(ctx, b.linear(p + "proj_in", x)));
  return b.reshape(b.depthwise(p + "conv", b.reshape(x, kDim, frames, 1), 1, 1), kDim, frames);
}

// Adds [384, frames'] to every band of the first frames' of x [384, 128, frames].
ggml_tensor* add_residual(Builder& b, ggml_tensor* x, ggml_tensor* residual) {
  ggml_tensor* r = b.reshape(residual, kDim, 1, residual->ne[1]);
  if (r->ne[2] < x->ne[2]) r = ggml_pad(b.ctx, r, 0, 0, int(x->ne[2] - r->ne[2]), 0);
  return ggml_add(b.ctx, x, r);
}

// spectrum [1025, frames, 4] (re and im of each channel) and the encoder's features [1024, 25, frames'].
// Output: masks [1025, frames, 16].
void build_separator(Builder& b, int64_t frames, ggml_tensor* all) {
  ggml_context* ctx = b.ctx;
  ggml_tensor* spectrum = b.input("spectrum", GGML_TYPE_F32, kBins, frames, 4);
  std::map<int, ggml_tensor*> features{{1, all}};
  for (const int s : {2, 4, 8}) {  // every s-th frame
    ggml_tensor* every = ggml_view_2d(ctx, all, int64_t(kPooled) * kLayers, (all->ne[2] + s - 1) / s,
                                      size_t(s) * all->nb[2], 0);
    features[s] = b.reshape(b.cont(every), kPooled, kLayers, (all->ne[2] + s - 1) / s);
  }
  std::vector<ggml_tensor*> residual;
  for (int i = 0; i < 9; ++i)
    residual.push_back(adapter(b, "adapters." + std::to_string(i) + ".", features.at(kStrides[i])));

  ggml_tensor* x = b.conv3x3("encoder.conv_in", spectrum);        // [freqs, frames, 128]
  x = b.rms_norm("encoder.norm_in", b.permute(x, 1, 2, 0, 3), 1e-6f);  // [128, freqs, frames]
  x = spectral_attention(b, "encoder.attention.", x);              // [128, bands, frames]
  x = b.conv3x3("encoder.conv_out", b.permute(x, 2, 0, 1, 3));    // [bands, frames, 384]
  x = b.rms_norm("encoder.norm_out", b.permute(x, 1, 2, 0, 3), 1e-6f);  // [384, bands, frames]
  x = add_residual(b, x, residual[0]);

  std::vector<ggml_tensor*> skips;
  int stride = 1;
  for (int i = 0; i < 8; ++i) {
    const int next = kStrides[i + 1];
    if (next > stride) {
      skips.push_back(x);
      const std::string p = "downsample." + std::to_string(skips.size() - 1) + ".";
      ggml_tensor* t = b.permute(x, 0, 2, 1, 3);  // [384, frames, bands]
      t = b.depthwise(p + "conv", t, 2, 2);
      t = ggml_silu(ctx, b.rms_norm(p + "norm", b.linear(p + "proj", t)));
      x = b.permute(t, 0, 2, 1, 3);
    } else if (next < stride) {
      ggml_tensor* skip = skips.back();
      skips.pop_back();
      const std::string p = "upsample." + std::to_string(skips.size()) + ".";
      const int64_t n = x->ne[2], flat = int64_t(kDim) * kBands;
      // following = x shifted one frame later, the last one repeated; even frames are x, odd ones the midpoints.
      ggml_tensor* last = b.cont(ggml_view_3d(ctx, x, kDim, kBands, 1, x->nb[1], x->nb[2], size_t(n - 1) * x->nb[2]));
      ggml_tensor* following = last;
      if (n > 1) {
        ggml_tensor* rest = b.cont(ggml_view_3d(ctx, x, kDim, kBands, n - 1, x->nb[1], x->nb[2], x->nb[2]));
        following = ggml_concat(ctx, rest, last, 2);
      }
      ggml_tensor* mid = ggml_scale(ctx, ggml_add(ctx, x, following), 0.5f);
      ggml_tensor* both = ggml_concat(ctx, b.reshape(x, flat, 1, n), b.reshape(mid, flat, 1, n), 1);
      ggml_tensor* up = b.reshape(both, kDim, kBands, 2 * n);
      up = b.cont(ggml_view_3d(ctx, up, kDim, kBands, skip->ne[2], up->nb[1], up->nb[2], 0));
      x = ggml_add(ctx, up, b.linear(p + "proj", skip));
    }
    stride = next;
    const std::string p = "layers." + std::to_string(i) + ".";
    ggml_tensor* t = transformer_block(b, p + "time.", b.permute(x, 0, 2, 1, 3), true);  // [384, frames, bands]
    x = transformer_block(b, p + "band.", b.permute(t, 0, 2, 1, 3), false);              // [384, bands, frames]
    x = add_residual(b, x, residual[i + 1]);
  }

  x = b.conv3x3("decoder.conv_in", b.permute(x, 2, 0, 1, 3));  // [bands, frames, 128]
  x = spectral_attention(b, "decoder.attention.", b.permute(x, 1, 2, 0, 3));  // [128, freqs, frames]
  b.output(b.conv3x3("decoder.conv_out", b.permute(x, 2, 0, 1, 3)));          // [freqs, frames, 16]
}

}  // namespace

struct Network::Impl {
  const Weights& weights;
  ggml_backend_t backend;
  std::map<std::pair<int64_t, int64_t>, Graph> graphs;  // by encoder steps and feature frames

  // One working buffer for every chunk length, as large as the longest needs.
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};

  // Allocates the graph's tensors and fills the constant inputs.
  void allocate(Graph& g) {
    if (!alloc) alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), g.gf))
      throw std::runtime_error("the device has no room for the network's working memory");
    for (const auto& [name, values] : g.constant) {
      ggml_tensor* t = g.in.at(name);
      if (t->type == GGML_TYPE_I32) {
        const std::vector<int32_t> ints(values.begin(), values.end());
        ggml_backend_tensor_set(t, ints.data(), 0, ggml_nbytes(t));
      } else {
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
      }
    }
  }
  static void set(Graph& g, const std::string& name, const std::vector<float>& values) {
    ggml_tensor* t = g.in.at(name);
    if (size_t(ggml_nelements(t)) != values.size()) throw std::logic_error("input size of " + name);
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
  }
  static std::vector<float> get(const ggml_tensor* t) {
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    return values;
  }
  void compute(Graph& g) {
    if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS) throw std::runtime_error("the graph failed");
  }

  // The masks [16][frames][1025] from the log-mel of one mono 24 kHz signal and the chunk's spectrum.
  std::vector<float> run(const std::vector<float>& mel, const std::vector<float>& spectrum, int64_t frames,
                         int64_t feature_frames) {
    const int64_t steps = int64_t(mel.size()) / 128 / 4, tokens = steps * kPatches;
    Graph& g = graphs[{steps, feature_frames}];
    if (!g.gf) {
      Builder b(weights.encoder, g);
      std::vector<ggml_tensor*> layers = build_encoder(b, steps);
      b.use(weights.separator);
      build_separator(b, frames, interpolate(b, std::move(layers), steps, feature_frames));
    }
    allocate(g);
    std::vector<float> patches(64 * tokens), cos(64 * tokens), sin(64 * tokens), pairs(64 * 64);
    for (int64_t s = 0; s < steps; ++s)
      for (int p = 0; p < kPatches; ++p)
        for (int i = 0; i < 4; ++i)
          std::copy_n(&mel[(s * 4 + i) * 128 + p * 16], 16, &patches[(s * kPatches + p) * 64 + i * 16]);
    // Half of each head's pairs encodes the step, half the patch, at 1 to 112 turns over the grid.
    double frequency[16];
    for (int i = 0; i < 16; ++i) frequency[i] = std::numbers::pi * std::exp2(std::log2(112.0) * i / 15);
    for (int64_t s = 0; s < steps; ++s) {
      const double ts = steps > 1 ? -1.0 + 2.0 * double(s) / double(steps - 1) : -1.0;
      for (int p = 0; p < kPatches; ++p) {
        const double tp = -1.0 + 2.0 * p / (kPatches - 1);
        const int64_t at = (s * kPatches + p) * 64;
        for (int i = 0; i < 32; ++i) {
          const double angle = i < 16 ? ts * frequency[i] : tp * frequency[i - 16];
          cos[at + i] = cos[at + 32 + i] = float(std::cos(angle));
          sin[at + i] = float(-std::sin(angle));
          sin[at + 32 + i] = float(std::sin(angle));
        }
      }
    }
    for (int i = 0; i < 32; ++i) {  // pairs[input + 64 * output] moves channel 2i to i and 2i+1 to 32+i
      pairs[size_t(i) * 64 + 2 * i] = 1;
      pairs[size_t(32 + i) * 64 + 2 * i + 1] = 1;
    }
    std::vector<int32_t> left(feature_frames), right(feature_frames);
    std::vector<float> between(feature_frames);
    for (int64_t f = 0; f < feature_frames; ++f) {
      const double seconds = double(f) * kHop / kSampleRate;
      const double position = std::clamp((seconds * kEncRate - (kStep - 1) / 2.0) / kStep, 0.0, double(steps - 1));
      left[f] = int32_t(position);
      right[f] = int32_t(std::min<int64_t>(left[f] + 1, steps - 1));
      between[f] = float(position - left[f]);
    }
    set(g, "patches", patches);
    set(g, "cos", cos);
    set(g, "sin", sin);
    set(g, "pairs", pairs);
    ggml_backend_tensor_set(g.in.at("left"), left.data(), 0, left.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g.in.at("right"), right.data(), 0, right.size() * sizeof(int32_t));
    set(g, "weight", between);
    set(g, "spectrum", spectrum);
    compute(g);
    return get(g.out.front());
  }
};

Network::Network(const Weights& weights, ggml_backend_t backend) : impl_(new Impl{weights, backend, {}}) {}
Network::~Network() = default;

std::vector<float> Network::separate(const std::vector<float>& chunk) {
  const size_t samples = chunk.size() / kChannels;
  if (samples == 0 || samples > kChunk || chunk.size() != samples * kChannels)
    throw std::invalid_argument("a chunk is planar stereo of at most 8 seconds");
  double t = now_ms();
  const auto lap = [&](double& total) {
    const double n = now_ms();
    total += n - t;
    t = n;
  };
  // The encoder's front: the mean of the channels at 24 kHz, at least one step of it.
  std::vector<float> mono(samples);
  for (size_t i = 0; i < samples; ++i) mono[i] = 0.5f * (chunk[i] + chunk[samples + i]);
  mono = resample(mono, kSampleRate, kEncRate, kEncoderSinc);
  if (mono.size() < size_t(kStep)) mono.resize(kStep);
  const std::vector<float> mel = log_mel(mono);
  // The separator's input: the chunk extended to 8 seconds.
  const std::vector<float> padded = pad_chunk(chunk);
  std::vector<std::complex<float>> spectra[kChannels];
  parallel_for(kChannels, [&](size_t c) { spectra[c] = stft(&padded[c * kChunk], kChunk, kFft, kHop, true); });
  const int64_t frames = int64_t(spectra[0].size() / kBins);
  std::vector<float> spectrum(size_t(kBins) * frames * 4);
  for (int c = 0; c < kChannels; ++c)
    for (size_t i = 0; i < spectra[c].size(); ++i) {
      spectrum[(2 * c) * spectra[c].size() + i] = spectra[c][i].real();
      spectrum[(2 * c + 1) * spectra[c].size() + i] = spectra[c][i].imag();
    }
  lap(times.front_ms);

  const int64_t feature_frames = int64_t((samples + kHop - 1) / kHop);  // the separator's frames within the audio
  const std::vector<float> masks = impl_->run(mel, spectrum, frames, feature_frames);
  lap(times.network_ms);

  // Each stem's complex mask times the mixture's spectrum, per channel, then the inverse STFT.
  const size_t cells = size_t(frames) * kBins;
  std::vector<float> out(kHeads * kChannels * samples);
  parallel_for(kHeads * kChannels, [&](size_t at) {
    const size_t o = at / kChannels, c = at % kChannels;
    const float *real = &masks[(o * 2 + c) * cells], *imag = &masks[(8 + o * 2 + c) * cells];
    std::vector<std::complex<float>> masked(cells);
    for (size_t i = 0; i < cells; ++i) {
      const float a = spectra[c][i].real(), b = spectra[c][i].imag();
      masked[i] = {real[i] * a - imag[i] * b, real[i] * b + imag[i] * a};
    }
    const std::vector<float> wave = istft(masked.data(), size_t(frames), kFft, kHop, kChunk);
    std::copy_n(wave.begin(), samples, &out[at * samples]);
  });
  lap(times.inverse_ms);
  return out;
}

}  // namespace vc::stem_fission
