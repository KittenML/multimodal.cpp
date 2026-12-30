// VoxCPM2's causal audio VAE: the 16 kHz encoder (reference audio -> latents) and the 48 kHz decoder. Layout is
// [channels, time, streams]; each convolution is one matrix multiply (tools/convert_voxcpm2_gguf.py) or, when
// depthwise, seven weighted shifts. The decoder keeps the input tail of every convolution per slot, so decoding patch
// by patch gives the samples of one pass over the whole clip.
#include <algorithm>
#include <stdexcept>

#include "model.h"

namespace mm_voxcpm2 {
namespace {

constexpr int kEncoderStride[4] = {2, 5, 8, 8};
constexpr int kDecoderBlocks = 6, kDilation[3] = {1, 3, 9};
constexpr int kDecoderChannels = 2048;  // the first block's input; each block halves it
constexpr int kMaxZeros = 2048 * 64;    // the longest zero history an encoder convolution starts from

}  // namespace

struct Vae::Impl {
  struct History {
    ggml_tensor* t;  // [channels, taps, slots]
  };

  const Pack& pack;
  ggml_backend_t backend;
  State state;
  ggml_tensor* zeros;
  std::vector<History> histories;
  Graph graph;

  Impl(const Pack& pack, ggml_backend_t backend, int slots)
      : pack(pack), backend(backend), state(backend), graph(backend) {
    zeros = state.add(GGML_TYPE_F32, kMaxZeros);
    const auto history = [&](int channels, int taps) {
      histories.push_back({state.add(GGML_TYPE_F32, channels, taps, slots)});
    };
    history(kLatent, 6);
    for (int b = 0; b < kDecoderBlocks; ++b) {
      const int in = kDecoderChannels >> b, out = in / 2;
      history(in, 1);
      for (int dilation : kDilation) history(out, 6 * dilation);
    }
    history(kDecoderChannels >> kDecoderBlocks, 6);
    state.allocate();
  }

  ggml_tensor* at(const std::string& name) const { return pack.at(name); }

  ggml_tensor* snake(ggml_context* c, const std::string& name, ggml_tensor* x) const {
    ggml_tensor* s = ggml_sin(c, ggml_mul(c, x, at(name + ".alpha")));
    return ggml_add(c, x, ggml_mul(c, ggml_sqr(c, s), at(name + ".inv")));
  }

  // x [channels, time, streams] shifted back by `taps - 1 - k` steps of `dilation`, for tap k of a padded input.
  static ggml_tensor* tap(ggml_context* c, ggml_tensor* padded, int64_t time, int k, int dilation) {
    return ggml_view_3d(c, padded, padded->ne[0], time, padded->ne[2], padded->nb[1], padded->nb[2],
                        static_cast<size_t>(k * dilation) * padded->nb[1]);
  }

  // Depthwise dilated kernel of 7 over an input padded with 6 * dilation steps.
  ggml_tensor* depthwise(ggml_context* c, const std::string& name, ggml_tensor* padded, int dilation) const {
    ggml_tensor* w = at(name);  // [channels, 7]
    const int64_t time = padded->ne[1] - 6 * dilation;
    ggml_tensor* sum = nullptr;
    for (int k = 0; k < 7; ++k) {
      ggml_tensor* weight = ggml_view_2d(c, w, w->ne[0], 1, w->nb[1], k * w->nb[1]);
      ggml_tensor* term = ggml_mul(c, tap(c, padded, time, k, dilation), weight);
      sum = sum ? ggml_add(c, sum, term) : term;
    }
    return sum;
  }

  // A dense kernel over an input padded with taps - 1 steps: the taps side by side, then one matrix.
  ggml_tensor* dense(ggml_context* c, const std::string& name, ggml_tensor* padded, int taps) const {
    const int64_t time = padded->ne[1] - (taps - 1);
    ggml_tensor* joined = tap(c, padded, time, 0, 1);
    for (int k = 1; k < taps; ++k) joined = ggml_concat(c, joined, tap(c, padded, time, k, 1), 0);
    return ggml_mul_mat(c, at(name), joined);
  }

  // [zeros, x] along time, for the encoder.
  ggml_tensor* pad(ggml_context* c, ggml_tensor* x, int steps) const {
    ggml_tensor* z = ggml_view_2d(c, zeros, x->ne[0], steps, x->ne[0] * sizeof(float), 0);
    return ggml_concat(c, ggml_reshape_3d(c, z, x->ne[0], steps, 1), x, 1);
  }

  // [history, x] along time, and keeps the new tail as the history of slots [first, first + streams).
  ggml_tensor* carry(ggml_context* c, size_t index, ggml_tensor* x, int first) {
    ggml_tensor* state_tensor = histories[index].t;
    const int64_t taps = state_tensor->ne[1];
    ggml_tensor* old = ggml_view_3d(c, state_tensor, x->ne[0], taps, x->ne[2], state_tensor->nb[1],
                                    state_tensor->nb[2], static_cast<size_t>(first) * state_tensor->nb[2]);
    ggml_tensor* joined = ggml_concat(c, old, x, 1);
    ggml_tensor* tail = ggml_view_3d(c, joined, x->ne[0], taps, x->ne[2], joined->nb[1], joined->nb[2],
                                     static_cast<size_t>(x->ne[1]) * joined->nb[1]);
    graph.keep(ggml_cpy(c, tail, old));
    return joined;
  }

  ggml_tensor* unit(ggml_context* c, const std::string& p, ggml_tensor* x, ggml_tensor* padded_input) const {
    ggml_tensor* a = ggml_add(c, depthwise(c, p + ".dw", padded_input, static_cast<int>((padded_input->ne[1] - x->ne[1]) / 6)),
                              at(p + ".dw_bias"));
    a = snake(c, p + ".s2", a);
    a = ggml_add(c, ggml_mul_mat(c, at(p + ".pw"), a), at(p + ".pw_bias"));
    return ggml_add(c, x, a);
  }
};

Vae::Vae(const Pack& pack, ggml_backend_t backend, int slots) : impl_(std::make_unique<Impl>(pack, backend, slots)) {}
Vae::~Vae() = default;

std::vector<float> Vae::encode(const std::vector<float>& pcm) {
  if (pcm.empty() || pcm.size() % kEncodePatchSamples) throw std::invalid_argument("VoxCPM2: unaligned audio");
  Impl& v = *impl_;
  ggml_context* c = v.graph.begin();
  const auto samples = static_cast<int64_t>(pcm.size());
  ggml_tensor* x = v.graph.input(GGML_TYPE_F32, {1, samples, 1}, pcm.data());
  x = ggml_add(c, v.dense(c, "enc.in", v.pad(c, x, 6), 7), v.at("enc.in_bias"));
  for (int b = 0; b < 4; ++b) {
    const std::string block = "enc." + std::to_string(b);
    for (int u = 0; u < 3; ++u) {
      const std::string p = block + "." + std::to_string(u);
      x = v.unit(c, p, x, v.pad(c, v.snake(c, p + ".s1", x), 6 * kDilation[u]));
    }
    x = v.snake(c, block + ".s", x);
    const int s = kEncoderStride[b];
    const int64_t channels = x->ne[0], steps = x->ne[1] / s;
    ggml_tensor* padded = v.pad(c, x, s);
    ggml_tensor* blocks = ggml_reshape_2d(c, padded, channels * s, steps + 1);
    ggml_tensor* previous = ggml_view_2d(c, blocks, channels * s, steps, blocks->nb[1], 0);
    ggml_tensor* current = ggml_view_2d(c, blocks, channels * s, steps, blocks->nb[1], blocks->nb[1]);
    x = ggml_mul_mat(c, v.at(block + ".down"), ggml_concat(c, previous, current, 0));
    x = ggml_reshape_3d(c, ggml_add(c, x, v.at(block + ".down_bias")), 2 * channels, steps, 1);
  }
  x = ggml_add(c, v.dense(c, "enc.mu", v.pad(c, x, 2), 3), v.at("enc.mu_bias"));
  std::vector<float> out;
  v.graph.output(x, &out);
  v.graph.run();
  return out;
}

void Vae::decode(int first, int streams, int count, const std::vector<float>& patches, std::vector<float>& audio) {
  Impl& v = *impl_;
  if (patches.size() != static_cast<size_t>(streams) * count * kPatchValues)
    throw std::invalid_argument("VoxCPM2: wrong latent size");
  ggml_context* c = v.graph.begin();
  ggml_tensor* x = v.graph.input(GGML_TYPE_F32, {kLatent, static_cast<int64_t>(kPatch) * count, streams}, patches.data());
  size_t history = 0;
  x = ggml_add(c, v.depthwise(c, "dec.in_dw", v.carry(c, history++, x, first), 1), v.at("dec.in_dw_bias"));
  x = ggml_add(c, ggml_mul_mat(c, v.at("dec.in_pw"), x), v.at("dec.in_pw_bias"));
  for (int b = 0; b < kDecoderBlocks; ++b) {
    const std::string block = "dec." + std::to_string(b);
    x = ggml_add(c, ggml_mul(c, x, v.at(block + ".scale")), v.at(block + ".shift"));
    x = v.snake(c, block + ".s", x);
    ggml_tensor* padded = v.carry(c, history++, x, first);
    const int64_t in = x->ne[0], time = x->ne[1], n = x->ne[2];
    ggml_tensor* previous = ggml_view_3d(c, padded, in, time, n, padded->nb[1], padded->nb[2], 0);
    ggml_tensor* current = ggml_view_3d(c, padded, in, time, n, padded->nb[1], padded->nb[2], padded->nb[1]);
    ggml_tensor* up = v.at(block + ".up");  // [2 * in, stride * out]
    x = ggml_mul_mat(c, up, ggml_concat(c, previous, current, 0));
    const int64_t out = in / 2, stride = up->ne[1] / out;
    x = ggml_add(c, ggml_reshape_3d(c, x, out, time * stride, n), v.at(block + ".up_bias"));
    for (int u = 0; u < 3; ++u) {
      const std::string p = block + "." + std::to_string(u);
      x = v.unit(c, p, x, v.carry(c, history++, v.snake(c, p + ".s1", x), first));
    }
  }
  x = v.snake(c, "dec.out.s", x);
  x = v.dense(c, "dec.out", v.carry(c, history++, x, first), 7);
  x = ggml_tanh(c, ggml_add(c, x, v.at("dec.out_bias")));
  v.graph.output(x, &audio);
  v.graph.run();
}

void Vae::reset(int slot) {
  for (const auto& h : impl_->histories)
    ggml_backend_tensor_memset(h.t, 0, static_cast<size_t>(slot) * h.t->nb[2], h.t->nb[2]);
}

void Vae::move(int from, int to) {
  ggml_context* c = impl_->graph.begin();
  for (const auto& h : impl_->histories) {
    ggml_tensor* a = ggml_view_2d(c, h.t, h.t->ne[0], h.t->ne[1], h.t->nb[1], from * h.t->nb[2]);
    ggml_tensor* b = ggml_view_2d(c, h.t, h.t->ne[0], h.t->ne[1], h.t->nb[1], to * h.t->nb[2]);
    ggml_backend_tensor_copy(a, b);
  }
}

}  // namespace mm_voxcpm2
