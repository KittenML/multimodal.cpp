// The Zapformer of GigaAM v4 and Multilingual v2: stacks of layers around one residual stream, the middle ones at half the
// frame rate. In a layer the values pass a feed-forward module, attention, whose queries and keys come from the layer's
// input, a convolution and a second feed-forward module.
#include "frontend.h"
#include "graphs.h"
#include "vc/ggml_finish.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

namespace mm_gigaam {
namespace {

constexpr float kEps = 1e-6f;

struct Layer {
  struct FeedForward {
    Linear up, down;
  } ffn[2];
  ggml_tensor *attn_norm, *norm;
  Linear qk, vg, attn_out;
  Linear gate, depth, conv_out;
  ggml_tensor* mean;
  Linear film{};
};

struct Stack {
  ggml_tensor *in, *out;
  std::vector<float> scale, mix;  // of the values that enter the layers; of those and every layer's in what leaves
  std::vector<Layer> layers;
};

// The frames of one stack, and what they see of each other.
struct Rate {
  int64_t frames, batch;
  Builder::Mask mask{};  // if some recordings are shorter
  // If the frames come in chunks, of those that a stream has kept, `left` of them, and of the new ones:
  int64_t chunk = 0, left = 0;
  ggml_tensor* scores = nullptr;  // which each new one attends to: [left + frames, frames, 1, batch]
  ggml_tensor* mean = nullptr;    // and by what factor they count in its mean: [left + frames, frames, batch]
  ggml_tensor* taps = nullptr;    // which a chunk's convolution reads, `left + frames` meaning zeros: [taps, batch]
};

// What the streams keep of one layer: of each kind a row for every place.
struct Cache {
  ggml_tensor *keys, *values, *series;
};

class Zapformer final : public Net {
 public:
  Zapformer(Weights& w, const ZapformerShape& s, std::vector<Head> heads)
      : weights_(w), s_(s), heads_(std::move(heads)), type_(w.type("embed.out.weight", kBands * s.channels[2], s.width())) {
    const auto [c1, c2, c3] = s.channels;
    const auto convolution = [&](const std::string& name, int in, int out) {
      return Linear{w.kernel("embed." + name + ".weight", 3, 3, in, out), w.vector("embed." + name + ".bias", out)};
    };
    conv_[0] = convolution("conv1", 1, c1);
    conv_[1] = convolution("conv2", c1, c2);
    conv_[2] = convolution("conv3", c2, c3);
    next_depth_ = convolution("depth", 1, c3);
    embed_ = w.linear("embed.out", kBands * c3, s.width());
    next_up_ = w.linear("embed.up", c3, 3 * c3, type_);
    next_down_ = w.linear("embed.down", 3 * c3, c3, type_);
    int index = 0;
    for (size_t i = 0; i < s.stacks.size(); ++i) {
      const auto& t = s.stacks[i];
      const std::string a = "stacks." + std::to_string(i) + ".";
      const int wide = s.width() * t.factor;
      Stack stack{w.matrix(a + "in.weight", wide, t.width), w.matrix(a + "out.weight", t.width, wide), w.values(a + "scale", 1),
                  w.values(a + "mix", t.layers + 1), {}};
      for (int j = 0; j < t.layers; ++j) {
        const std::string b = a + "layers." + std::to_string(j) + ".";
        Layer l{};
        for (int k = 0; k < (t.kernel ? 2 : 1); ++k) {
          const std::string f = b + "ffn" + std::to_string(k + 1) + ".";
          l.ffn[k] = {w.linear(f + "up", t.width, t.expansion * t.width), w.linear(f + "down", t.expansion * t.width, t.width)};
        }
        l.attn_norm = w.vector(b + "attn.norm", t.width);
        l.qk = w.linear(b + "attn.qk", t.width, 2 * t.heads * t.head);
        l.vg = w.linear(b + "attn.vg", t.width, 3 * t.heads * t.head);
        l.attn_out = w.linear(b + "attn.out", t.heads * t.head, t.width);
        if (t.kernel) {
          l.gate = w.linear(b + "conv.gate", t.width, 2 * t.width);
          l.depth = {w.kernel(b + "conv.depth.weight", t.width, t.kernel), w.vector(b + "conv.depth.bias", t.width)};
          l.mean = w.vector(b + "conv.mean", t.width);
          l.conv_out = w.linear(b + "conv.out", t.width, t.width);
        }
        l.norm = w.vector(b + "norm", t.width);
        if (s.film && ++index % s.film == 0) l.film = w.linear(b + "film", kLanguage, 2 * t.width, type_);
        stack.layers.push_back(l);
      }
      stacks_.push_back(std::move(stack));
    }
    out_scale_ = w.values("norm.scale", 1)[0];
    out_eps_ = w.values("norm.eps", 1)[0];
    if (s.film) {
      fuse_up_ = w.linear("language.up", s.width() + kLanguage, kLanguageHidden, type_);
      fuse_down_ = w.linear("language.down", kLanguageHidden, s.width(), type_);
    }
    for (const Head& head : heads_) ends_.push_back(w.linear(head.name, s.width(), head.outputs, type_));
    for (const auto& t : s.stacks) factor_ = std::max(factor_, t.factor);
  }

  ~Zapformer() override {
    if (cache_buffer_) ggml_backend_buffer_free(cache_buffer_);
    ggml_free(cache_context_);
  }

  int padded(int mel_frames, int chunk) const override {
    const int unit = 4 * std::max(factor_, chunk);
    return (mel_frames + unit - 1) / unit * unit;
  }

  std::vector<ggml_tensor*> build(ggml_context* c, ggml_cgraph* graph, const Layout& layout) override {
    const Builder b{c, type_ == GGML_TYPE_F32, weights_.cuda(), weights_.blas()};
    const int64_t batch = layout.batch, frames = layout.mel_frames / 4, left = layout.places ? kLeft : 0;
    graph_ = graph;
    earlier_ = layout.places ? kEarlier : 0;
    places_in_batch_ = layout.places ? b.input(ggml_new_tensor_1d(c, GGML_TYPE_I32, batch)) : nullptr;
    language_ = s_.film ? b.input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kLanguage, batch)) : nullptr;
    valid_ = layout.masked ? b.input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, frames * batch)) : nullptr;
    ggml_tensor* x = front(b, batch, layout.mel_frames, layout.masked);  // [width, frames * batch]
    positions_ = b.input(ggml_new_tensor_1d(c, GGML_TYPE_I32, left + frames));
    rates_.clear();
    for (size_t i = 0; i < stacks_.size(); ++i) {
      const auto& t = s_.stacks[i];
      Rate r{frames / t.factor, batch};
      if (layout.chunk) {
        r.chunk = layout.chunk / t.factor;
        r.left = left / t.factor;
        r.mask.valid = b.input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, r.frames * batch));
        r.scores = b.input(ggml_new_tensor_4d(c, b.mask_type(), r.left + r.frames, r.frames, 1, batch));
        r.mean = b.input(ggml_new_tensor_3d(c, GGML_TYPE_F32, r.left + r.frames, r.frames, batch));
        r.taps = b.input(ggml_new_tensor_2d(c, GGML_TYPE_I32, r.frames / r.chunk * (r.chunk + t.kernel / 2 * 2), batch));
      } else if (layout.masked) {
        r.mask = b.mask(r.frames, batch);
      }
      if (layout.masked && t.factor > 1) x = ggml_mul(c, x, valid_);
      x = stack(b, i, ggml_reshape_2d(c, x, s_.width() * t.factor, r.frames * batch), r);
      x = ggml_reshape_2d(c, x, s_.width(), frames * batch);
      rates_.push_back(r);
    }
    x = ggml_scale_inplace(c, ggml_rms_norm(c, x, out_eps_ * out_eps_), out_scale_);
    if (language_) {
      auto* spread = ggml_repeat_4d(c, ggml_reshape_3d(c, language_, kLanguage, 1, batch), kLanguage, frames, batch, 1);
      auto* y = ggml_concat(c, x, ggml_reshape_2d(c, spread, kLanguage, frames * batch), 0);
      x = ggml_add_inplace(c, b.linear(fuse_down_, ggml_relu_inplace(c, b.linear(fuse_up_, y))), x);
    }
    std::vector<ggml_tensor*> outputs;
    for (size_t i = 0; i < heads_.size(); ++i) {
      outputs.push_back(b.finish(heads_[i], ends_[i], x));
      ggml_build_forward_expand(graph, outputs.back());
    }
    b.exact(graph);
    return outputs;
  }

  void set(std::span<const Features> batch) override {
    const size_t row = static_cast<size_t>(mel_->ne[1]) * kMels;
    std::vector<float> mel(row * batch.size(), 0.f);
    for (size_t b = 0; b < batch.size(); ++b) {
      const int before = earlier(batch[b]);
      std::copy_n(batch[b].mel - before * kMels, static_cast<size_t>(before + batch[b].frames) * kMels,
                  mel.data() + row * b + (kBefore + earlier_ - before) * kMels);
    }
    ggml_backend_tensor_set(mel_, mel.data(), 0, mel.size() * sizeof(float));
    std::vector<int32_t> positions(positions_->ne[0]);
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));
    if (places_in_batch_) {
      for (size_t b = 0; b < batch.size(); ++b) {
        const int32_t place = batch[b].stream->place;
        ggml_backend_tensor_set(places_in_batch_, &place, b * sizeof(place), sizeof(place));
      }
    }
    if (language_) {
      for (size_t b = 0; b < batch.size(); ++b) {
        ggml_backend_tensor_set(language_, batch[b].language, b * language_->nb[1], language_->nb[1]);
      }
    }
    if (!valid_) return;
    for (int i = 0; i < 3; ++i) set_valid(front_valid_[i], batch, 1 << i, earlier_);
    set_valid(valid_, batch, 4, 0);
    for (size_t i = 0; i < rates_.size(); ++i) {
      const auto& t = s_.stacks[i];
      if (rates_[i].chunk) set(rates_[i], t, batch);
      else Builder::set(rates_[i].mask, batch, 4 * t.factor);
    }
  }

  int acquire() override {
    if (free_.empty()) grow(std::max(4, 2 * places_));
    const int place = free_.back();
    // Another recording's frames: the masks hide them, but not a value that is not a number.
    for (const Cache& cache : caches_) {
      for (ggml_tensor* t : {cache.keys, cache.values, cache.series}) {
        if (t) ggml_backend_tensor_memset(t, 0, place * t->nb[1], t->nb[1]);
      }
    }
    free_.pop_back();
    return place;
  }
  void release(int place) override { free_.push_back(place); }
  int places() const override { return places_; }

 private:
  static constexpr int kBands = 15;   // of 64 mels, after two convolutions of stride two without padding
  static constexpr int kBefore = 2;  // frames of zeros that the first convolution sees before a recording

  ggml_tensor* activation(ggml_context* c, ggml_tensor* x, bool first = false) const {
    if (s_.silu) return ggml_silu_inplace(c, x);
    const auto [a, b, d, e] = first ? std::array{0.639521598815918f, -2.087040662765503f, -0.021007252857089043f, 0.2303316444158554f}
                                    : std::array{0.683202862739563f, -0.31602001190185547f, -0.012898006476461887f, 0.133248575988922f};
    return ggml_add_inplace(c, ggml_silu_inplace(c, ggml_scale_bias(c, x, a, b)), ggml_scale_bias(c, x, d, e));
  }

  // The mel frames from before a part of a recording that are there.
  int earlier(const Features& part) const {
    return part.stream ? static_cast<int>(std::min<int64_t>(earlier_, 4 * part.stream->position)) : 0;
  }

  // 1 for the frames that a recording has, at a rate of one for `stride` mel frames, where `ahead` mel frames precede it.
  void set_valid(ggml_tensor* to, std::span<const Features> batch, int stride, int ahead) const {
    if (!to->buffer) return;
    std::vector<float> valid(to->ne[1]);
    const size_t frames = valid.size() / batch.size();
    for (size_t b = 0; b < batch.size(); ++b) {
      const auto row = valid.begin() + static_cast<std::ptrdiff_t>(b * frames);
      const int first = ahead ? (ahead - earlier(batch[b])) / stride : 0;
      std::fill(row + first, row + (ahead + batch[b].frames + stride - 1) / stride, 1.f);
    }
    ggml_backend_tensor_set(to, valid.data(), 0, valid.size() * sizeof(float));
  }

  // Frames in chunks: each sees its whole chunk and kLeft encoder frames before itself.
  void set(const Rate& r, const ZapformerShape::Stack& t, std::span<const Features> batch) const {
    set_valid(r.mask.valid, batch, 4 * t.factor, 0);
    const int64_t keys = r.left + r.frames, reach = kLeft / t.factor, side = t.kernel / 2, taps = r.taps->ne[0];
    std::vector<float> scores(keys * r.frames * r.batch, -std::numeric_limits<float>::infinity()), mean(scores.size(), 0.f);
    std::vector<int32_t> rows(taps * r.batch, static_cast<int32_t>(keys));
    for (int64_t b = 0; b < r.batch; ++b) {
      const auto* stream = batch[b].stream;
      const int64_t before = stream ? std::min<int64_t>(stream->position / t.factor, r.left) : 0;
      const int64_t valid = (batch[b].frames + 4 * t.factor - 1) / (4 * t.factor);
      for (int64_t f = 0; f < r.frames; ++f) {
        const bool padding = f >= valid;  // nobody reads it, but a softmax over nothing would not be a number
        const int64_t first = padding ? f : std::max(f - reach, -before);
        const int64_t end = padding ? f + 1 : std::min((f / r.chunk + 1) * r.chunk, valid);
        const int64_t at = (b * r.frames + f) * keys + r.left + first;
        std::fill_n(scores.begin() + at, end - first, 0.f);
        std::fill_n(mean.begin() + at, end - first, 1.f / static_cast<float>(end - first));
      }
      for (int64_t from = 0, to = b * taps; from < r.frames; from += r.chunk) {
        for (int64_t f = from - side; f < from + r.chunk + side; ++f, ++to) {
          if (f >= -before && f < from + r.chunk) rows[to] = static_cast<int32_t>(r.left + f);
        }
      }
    }
    Builder::set_scores_mask(r.scores, scores);
    if (!t.kernel) return;
    ggml_backend_tensor_set(r.mean, mean.data(), 0, mean.size() * sizeof(float));
    ggml_backend_tensor_set(r.taps, rows.data(), 0, rows.size() * sizeof(int32_t));
  }

  // Makes room for this many streams, and moves what there are to it.
  void grow(int places) {
    size_t layers = 0;
    for (const auto& t : s_.stacks) layers += t.layers;
    auto* context = ggml_init({ggml_tensor_overhead() * 6 * layers, nullptr, true});
    if (!context) throw std::bad_alloc();
    std::vector<Cache> caches;
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> moves;
    const auto rows = [&](ggml_tensor* Cache::*kind, int64_t n) {
      auto* made = ggml_new_tensor_2d(context, GGML_TYPE_F32, n, places);
      if (places_) moves.emplace_back(caches_[caches.size()].*kind, ggml_view_2d(context, made, n, places_, made->nb[1], 0));
      return made;
    };
    for (const auto& t : s_.stacks) {
      const int64_t left = kLeft / t.factor, inner = static_cast<int64_t>(t.heads) * t.head;
      for (int i = 0; i < t.layers; ++i) {
        caches.push_back({rows(&Cache::keys, left * inner), rows(&Cache::values, left * inner),
                          t.kernel ? rows(&Cache::series, left * t.width) : nullptr});
      }
    }
    auto* buffer = ggml_backend_alloc_ctx_tensors(context, weights_.backend());
    if (buffer) {
      ggml_backend_buffer_clear(buffer, 0);  // a value that is not a number would show through a mask
      for (const auto& [from, to] : moves) ggml_backend_tensor_copy(from, to);
    }
    if (!buffer || !vc::ggml_finish(weights_.backend())) {  // the recordings that are open keep the old memory
      ggml_backend_buffer_free(buffer);
      ggml_free(context);
      throw std::bad_alloc();
    }
    if (cache_buffer_) ggml_backend_buffer_free(cache_buffer_);
    ggml_free(cache_context_);
    cache_buffer_ = buffer;
    cache_context_ = context;
    caches_ = std::move(caches);
    for (int place = places - 1; place >= places_; --place) free_.push_back(place);
    places_ = places;
  }

  // x: [n, frames * batch]. Puts the rows that the streams have kept before the new ones, and keeps the last ones of all.
  ggml_tensor* recall(ggml_context* c, ggml_tensor* x, ggml_tensor* kept, const Rate& r) const {
    const int64_t n = x->ne[0];
    x = ggml_reshape_3d(c, x, n, r.frames, r.batch);
    if (!places_in_batch_) return x;
    x = ggml_concat(c, ggml_reshape_3d(c, ggml_get_rows(c, kept, places_in_batch_), n, r.left, r.batch), x, 1);
    auto* last = ggml_cont(c, ggml_view_3d(c, x, n, r.left, r.batch, x->nb[1], x->nb[2], r.frames * x->nb[1]));
    ggml_build_forward_expand(graph_, ggml_set_rows(c, kept, ggml_reshape_2d(c, last, n * r.left, r.batch), places_in_batch_));
    return x;
  }

  ggml_tensor* convolution(const Builder& b, ggml_tensor* w, ggml_tensor* x, int stride, int pad_bands, int pad_frames) const {
    if (!b.f32 || b.cuda) {  // ggml's own ones round x to F16
      // The second leaves the products to the BLAS library, see Weights::blas().
      auto* y = (weights_.blas() ? ggml_conv_2d_direct : ggml_conv_2d)(b.c, w, x, stride, stride, pad_bands, pad_frames, 1, 1);
      // But not where this asks tools/ggml_cuda_conv2d_f32.patch for F32, which the packages for CUDA have.
      if (b.f32) y->op_params[7] = GGML_PREC_F32;
      return y;
    }
    auto* taps = ggml_im2col(b.c, w, x, stride, stride, pad_bands, pad_frames, 1, 1, true, GGML_TYPE_F32);  // [taps, bands, frames, batch]
    auto* y = ggml_mul_mat(b.c, ggml_reshape_2d(b.c, taps, taps->ne[0], ggml_nrows(taps)), ggml_reshape_2d(b.c, w, taps->ne[0], w->ne[3]));
    y = ggml_reshape_4d(b.c, y, taps->ne[1], taps->ne[2], taps->ne[3], w->ne[3]);
    return ggml_cont(b.c, ggml_permute(b.c, y, 0, 1, 3, 2));
  }

  // Three convolutions, the last two of stride two, and a block of a depthwise and two pointwise ones.
  ggml_tensor* front(const Builder& b, int64_t batch, int64_t mel_frames, bool masked) {
    ggml_context* c = b.c;
    const int64_t rows = earlier_ + mel_frames;
    mel_ = b.input(ggml_new_tensor_4d(c, GGML_TYPE_F32, kMels, kBefore + rows, 1, batch));
    const auto biased = [&](ggml_tensor* x, const Linear& l) {
      return ggml_add_inplace(c, x, ggml_reshape_3d(c, l.b, 1, 1, l.b->ne[0]));
    };
    ggml_tensor* x = mel_;  // [bands, frames, channels, batch]
    for (int i = 0; i < 3; ++i) {
      const int stride = i ? 2 : 1;
      x = activation(c, biased(convolution(b, conv_[i].w, x, stride, i ? 0 : 1, i ? 1 : 0), conv_[i]));
      if (!masked) continue;
      front_valid_[i] = b.input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, (rows >> i) * batch));
      x = ggml_mul_inplace(c, x, ggml_reshape_4d(c, front_valid_[i], 1, rows >> i, 1, batch));
    }
    const int64_t channels = x->ne[2], skipped = earlier_ / 4, frames = mel_frames / 4;
    auto* y = ggml_conv_2d_dw_direct(c, next_depth_.w, ggml_pad_ext(c, x, 1, 1, kBefore, 0, 0, 0, 0, 0), 1, 1, 0, 0, 1, 1);
    y = ggml_cont(c, ggml_permute(c, biased(y, next_depth_), 1, 2, 0, 3));  // [channels, bands, frames, batch]
    y = ggml_reshape_2d(c, y, channels, kBands * (skipped + frames) * batch);
    y = b.linear(next_down_, activation(c, b.linear(next_up_, y), true));
    y = ggml_permute(c, ggml_reshape_4d(c, y, channels, kBands, skipped + frames, batch), 1, 0, 2, 3);  // [bands, channels, ...]
    x = ggml_add(c, ggml_cont(c, y), ggml_permute(c, x, 0, 2, 1, 3));
    if (skipped) x = ggml_cont(c, ggml_view_4d(c, x, kBands, channels, frames, batch, x->nb[1], x->nb[2], x->nb[3], skipped * x->nb[2]));
    x = b.linear(embed_, ggml_reshape_2d(c, x, kBands * channels, frames * batch));
    return masked ? ggml_mul_inplace(c, x, valid_) : x;
  }

  // x: [width * factor, frames * batch], frames being the stack's own.
  ggml_tensor* stack(const Builder& b, size_t index, ggml_tensor* x, const Rate& r) const {
    ggml_context* c = b.c;
    const Stack& stack = stacks_[index];
    const auto& t = s_.stacks[index];
    const int64_t width = t.width, total = r.frames * r.batch, inner = static_cast<int64_t>(t.heads) * t.head;
    size_t layer = 0;  // of all stacks'
    for (size_t i = 0; i < index; ++i) layer += stacks_[i].layers.size();
    const auto matmul = [&](ggml_tensor* w, ggml_tensor* v) { return b.linear({w, nullptr}, v); };
    ggml_tensor* v = matmul(stack.in, x);
    ggml_tensor* mix = ggml_scale(c, v, stack.mix[0]);
    v = ggml_scale(c, v, stack.scale[0]);
    for (size_t i = 0; i < stack.layers.size(); ++i, ++layer) {
      const Layer& l = stack.layers[i];
      const Cache cache = places_in_batch_ ? caches_[layer] : Cache{};
      const auto feed_forward = [&](const Layer::FeedForward& f, ggml_tensor* from) {
        return ggml_add_inplace(c, b.linear(f.down, activation(c, b.linear(f.up, from))), from);
      };
      const auto norm = [&](ggml_tensor* from, ggml_tensor* gain) { return ggml_mul_inplace(c, ggml_rms_norm(c, from, kEps), gain); };
      const auto part = [&](ggml_tensor* from, int64_t at) {
        return ggml_view_2d(c, from, inner, total, from->nb[1], at * inner * sizeof(float));
      };
      const auto turn = [&](ggml_tensor* from, int64_t first) {  // [head, any, frames, batch], the first frame's position
        return ggml_rope_ext_inplace(c, from, ggml_view_1d(c, positions_, from->ne[2], first * sizeof(int32_t)), nullptr, t.head,
                                     GGML_ROPE_TYPE_NEOX, 0, kZapformerRope, 1, 0, 1, 0, 0);
      };
      ggml_tensor* y = feed_forward(l.ffn[0], v);

      auto* qk = b.linear(l.qk, norm(v, l.attn_norm));
      auto* vg = b.linear(l.vg, y);  // values, and what opens the ways in and out
      const auto gate = [&](int64_t at) { return ggml_sigmoid_inplace(c, ggml_cont(c, part(vg, at))); };
      ggml_tensor *values = ggml_mul_inplace(c, gate(1), part(vg, 0)), *a;
      if (r.chunk) {
        const auto by_head = [&](ggml_tensor* from) { return ggml_reshape_4d(c, from, t.head, t.heads, from->ne[1], r.batch); };
        auto* q = ggml_reshape_3d(c, ggml_cont(c, part(qk, 0)), inner, r.frames, r.batch);
        auto* k = recall(c, ggml_cont(c, part(qk, 1)), cache.keys, r);
        a = b.attention(turn(by_head(q), r.left), turn(by_head(k), 0), by_head(recall(c, values, cache.values, r)), r.scores);
      } else {
        qk = turn(ggml_reshape_4d(c, qk, t.head, 2 * t.heads, r.frames, r.batch), 0);
        a = b.attention(qk, values, r.mask.valid ? &r.mask : nullptr, t.head, t.heads, r.frames, r.batch);
      }
      y = ggml_add_inplace(c, b.linear(l.attn_out, ggml_mul_inplace(c, a, gate(2))), y);

      if (t.kernel) y = ggml_add_inplace(c, convolution(b, l, t, y, r, cache.series), y);
      if (t.kernel) y = feed_forward(l.ffn[1], y);
      // The layer's output moves a quarter of the way from its input.
      v = norm(ggml_add_inplace(c, ggml_scale_inplace(c, y, 0.25f), ggml_scale(c, v, 0.75f)), l.norm);
      if (l.film.w) {
        auto* f = b.linear(l.film, language_);  // [2 * width, batch]
        const auto half = [&](int64_t at) { return ggml_view_3d(c, f, width, 1, r.batch, f->nb[1], f->nb[1], at * width * sizeof(float)); };
        auto* by_recording = ggml_reshape_3d(c, v, width, r.frames, r.batch);
        v = ggml_mul(c, by_recording, ggml_scale_bias(c, ggml_cont(c, half(0)), 1.f, 1.f));
        v = ggml_reshape_2d(c, ggml_add_inplace(c, v, half(1)), width, total);
      }
      mix = ggml_add_inplace(c, mix, ggml_scale(c, v, stack.mix[i + 1]));
    }
    return ggml_add_inplace(c, matmul(stack.out, mix), x);
  }

  // Gated pointwise, depthwise over time plus the mean of the frames that are seen, pointwise.
  ggml_tensor* convolution(const Builder& b, const Layer& l, const ZapformerShape::Stack& t, ggml_tensor* x, const Rate& r,
                           ggml_tensor* kept) const {
    ggml_context* c = b.c;
    const int64_t width = t.width, total = r.frames * r.batch;
    auto* gated = b.linear(l.gate, x);
    const auto part = [&](int64_t at) { return ggml_view_2d(c, gated, width, total, gated->nb[1], at * width * sizeof(float)); };
    ggml_tensor* values = r.mask.valid ? ggml_mul(c, part(0), r.mask.valid) : ggml_cont(c, part(0));
    auto* kernel = ggml_permute(c, ggml_reshape_4d(c, l.depth.w, 1, width, t.kernel, 1), 2, 3, 0, 1);
    // rows: [width, a chunk's or a recording's frames, all of them]; returns [width, total]
    const auto depthwise = [&](ggml_tensor* rows, int64_t frames, int64_t count, int padding) {
      auto* series = ggml_permute(c, ggml_reshape_4d(c, rows, width, frames, 1, count), 2, 0, 1, 3);
      auto* y = ggml_conv_2d_dw_direct(c, kernel, series, 1, 1, padding, 0, 1, 1);
      return ggml_add_inplace(c, ggml_reshape_2d(c, ggml_permute(c, y, 1, 2, 0, 3), width, total), l.depth.b);
    };
    const auto by_channel = [&](ggml_tensor* rows) { return ggml_cont(c, ggml_permute(c, rows, 1, 0, 2, 3)); };
    ggml_tensor *y, *mean;
    if (r.chunk) {
      auto* all = recall(c, values, kept, r);
      const int64_t taps = r.chunk + t.kernel / 2 * 2;
      y = depthwise(ggml_get_rows(c, ggml_pad(c, all, 0, 1, 0, 0), r.taps), taps, r.taps->ne[0] / taps * r.batch, 0);
      mean = ggml_mul(c, ggml_mul_mat(c, by_channel(all), r.mean), l.mean);
    } else {
      y = depthwise(values, r.frames, r.batch, t.kernel / 2);
      auto* rows = by_channel(ggml_reshape_3d(c, values, width, r.frames, r.batch));
      if (r.mask.valid) {
        auto* valid = ggml_reshape_3d(c, r.mask.valid, r.frames, 1, r.batch);
        mean = ggml_div(c, ggml_sum_rows(c, rows), ggml_sum_rows(c, valid));  // the values past a recording's end are 0
      } else {
        mean = ggml_mean(c, rows);
      }
      mean = ggml_mul(c, ggml_reshape_3d(c, mean, width, 1, r.batch), l.mean);
    }
    y = ggml_add_inplace(c, ggml_reshape_3d(c, y, width, r.frames, r.batch), mean);
    y = ggml_mul_inplace(c, ggml_reshape_2d(c, y, width, total), ggml_sigmoid_inplace(c, ggml_cont(c, part(1))));
    return b.linear(l.conv_out, activation(c, y));
  }

  const Weights& weights_;  // which outlive this
  const ZapformerShape s_;
  const std::vector<Head> heads_;
  const ggml_type type_;  // that the products compute in
  int factor_ = 1;  // the largest one
  Linear conv_[3], next_depth_, next_up_, next_down_, embed_;
  std::vector<Stack> stacks_;
  float out_scale_, out_eps_;
  Linear fuse_up_{}, fuse_down_{};
  std::vector<Linear> ends_;

  // Of the graph built last.
  ggml_cgraph* graph_ = nullptr;
  int earlier_ = 0;  // mel frames in front of the batch's own
  ggml_tensor *mel_ = nullptr, *positions_ = nullptr, *language_ = nullptr, *places_in_batch_ = nullptr;
  ggml_tensor *front_valid_[3]{}, *valid_ = nullptr;  // after each convolution, and of the encoder's frames
  std::vector<Rate> rates_;                           // of the stacks

  int places_ = 0;
  std::vector<int> free_;
  std::vector<Cache> caches_;  // of all layers
  ggml_context* cache_context_ = nullptr;
  ggml_backend_buffer_t cache_buffer_ = nullptr;
};

}  // namespace

std::unique_ptr<Net> zapformer(Weights& weights, const ZapformerShape& shape, std::vector<Head> heads) {
  return std::make_unique<Zapformer>(weights, shape, std::move(heads));
}

}  // namespace mm_gigaam
