// The Conformer of GigaAM v3 and of the publisher's speech detector, on the CPU.
#include "cpu_encoder.h"
#include "frontend.h"

#include <cmath>

namespace mm_gigaam {
namespace {

class CpuConformer final : public CpuEncoder {
 public:
  CpuConformer(const Pack& pack, const std::string& prefix, const Shape& shape, std::vector<Head> heads, int longest,
               const Kernels& kernels, Team& team);
  void run(const Features& recording, void* const* out) override;

 private:
  struct Norm {
    const float *gain, *bias;
  };
  struct Layer {
    Norm ffn_norm[2];
    FeedForward ffn[2];
    Norm attn_norm, conv_norm, depth_norm, norm;
    Matrix qk, v, attn_out, gate, conv_out;
    const float *depth, *depth_bias;
  };
  void attention(Team::Session& session, const Layer& layer, int frames);
  void convolution(Team::Session& session, const Layer& layer, int frames);

  const Shape shape_;
  Matrix subsample_[2];
  std::vector<Layer> layers_;
  // Memory for the longest recording, of which the system only hands out what gets used.
  // Rows of shape.width values. The features, in state_, and half_ are done with before the others begin.
  Buffer state_, rows_;
  float *half_, *normed_, *mixed_;  // in rows_
  Buffer turns_;                                         // cosines and sines of the rotary embedding
};

CpuConformer::CpuConformer(const Pack& pack, const std::string& prefix, const Shape& shape, std::vector<Head> heads, int longest,
                           const Kernels& kernels, Team& team)
    : CpuEncoder(std::move(heads), kernels, team), shape_(shape) {
  Loader loader(*this, pack);
  const int width = shape.width;
  const auto norm = [&](const std::string& name) {
    return Norm{loader.vector(name + ".weight", width), loader.vector(name + ".bias", width)};
  };
  loader.linear(prefix + "subsample.0", kMels * shape.subsample_kernel, width, &subsample_[0]);
  loader.linear(prefix + "subsample.1", width * shape.subsample_kernel, width, &subsample_[1]);
  layers_.resize(shape.layers);
  for (int i = 0; i < shape.layers; ++i) {
    const std::string p = prefix + "layers." + std::to_string(i) + ".";
    Layer& l = layers_[i];
    for (int j = 0; j < 2; ++j) {
      const std::string f = p + "ffn" + std::to_string(j + 1) + ".";
      l.ffn_norm[j] = norm(f + "norm");
      loader.linear(f + "up", width, shape.expansion * width, &l.ffn[j].up);
      loader.linear(f + "down", shape.expansion * width, width, &l.ffn[j].down);
    }
    l.attn_norm = norm(p + "attn.norm");
    loader.linear(p + "attn.qk", width, 2 * width, &l.qk);
    loader.linear(p + "attn.v", width, width, &l.v);
    loader.linear(p + "attn.out", width, width, &l.attn_out);
    l.conv_norm = norm(p + "conv.norm");
    loader.linear(p + "conv.gate", width, 2 * width, &l.gate);
    l.depth = loader.keep(pack.floats(p + "conv.depth.weight", width, shape.kernel), static_cast<size_t>(shape.kernel) * width);
    l.depth_bias = loader.vector(p + "conv.depth.bias", width);
    l.depth_norm = norm(p + "conv.depth_norm");
    loader.linear(p + "conv.out", width, width, &l.conv_out);
    l.norm = norm(p + "norm");
  }
  for (size_t h = 0; h < heads_.size(); ++h) loader.linear(prefix + heads_[h].name, width, heads_[h].outputs, &ends_[h]);
  loader.load();

  const size_t frames = encoder_frames(longest), most = share_most(shape.heads) * shape.head();
  state_ = buffer(std::max(frames * width, static_cast<size_t>(longest + shape.subsample_kernel) * kMels));
  rows_ = buffer((2 * frames + shape.subsample_kernel) * width);
  half_ = normed_ = rows_.get();
  mixed_ = normed_ + frames * width;
  // A thread's part of a feed-forward module's hidden layer, of the queries, keys and values, or of the convolution's input.
  const size_t wide = padded_width(static_cast<int>(frames)), columns = static_cast<size_t>(share_most(width / 32)) * 32;
  const size_t need = std::max({product_scratch(shape.subsample_kernel * width), multiply_add_scratch(width, width), feed_forward_scratch(width, shape.expansion * width),
                                (2 * wide + kChunk) * most + std::max(product_scratch(width), kPanel * wide),
                                (frames + shape.kernel + 2 * kChunk) * columns + product_scratch(width)});
  for (int t = 0; t < team.size(); ++t) {
    parts_.push_back(buffer(kBlock * static_cast<size_t>(width)));
    scratch_.push_back(buffer(need));
  }
  const int half_head = shape.head() / 2;
  turns_ = buffer(frames * shape.head());
  for (int i = 0; i < half_head; ++i) {
    const double step = std::pow(static_cast<double>(shape.rope_base), -static_cast<double>(i) / half_head);
    for (size_t t = 0; t < frames; ++t) {
      turns_[t * 2 * half_head + i] = static_cast<float>(std::cos(static_cast<double>(t) * step));
      turns_[(t * 2 + 1) * half_head + i] = static_cast<float>(std::sin(static_cast<double>(t) * step));
    }
  }
}

// Of normed_, which it turns, into the state.
void CpuConformer::attention(Team::Session& session, const Layer& l, int frames) {
  const size_t width = shape_.width;
  const int head = shape_.head(), panels = head / kPanel;
  const size_t one = 2 * static_cast<size_t>(padded_width(frames)) * head;
  // A thread's scratch: the keys and values of its heads, laid out, then a chunk's rows on their way there, or its queries.
  const auto by_heads = [&](const auto& step) {
    session.run([&](int t) {
      const auto [first, count] = share(shape_.heads, t);
      float *laid = scratch_[t].get(), *chunk = laid + count * one;
      if (count > 0) step(first, count, laid, chunk, chunk + kChunk * static_cast<size_t>(count) * head);
    });
  };
  // Keys or values of the thread's heads: the panels of w from the first of them on.
  const auto lay_out = [&](const Matrix& w, bool keys, int first, int count, float* laid, float* chunk, float* own) {
    const size_t mine = static_cast<size_t>(count) * head;
    in_chunks(frames, [&](size_t from, int rows) {
      kernels_.product(w, {((keys ? shape_.heads : 0) + first) * panels, count * panels, 0, shape_.width}, normed_ + from * width, width,
                       rows, chunk, mine, true, Activation::kNone, own);
      for (int h = 0; h < count; ++h) {
        const float* x = chunk + h * head;
        kernels_.lay_out(keys ? x : nullptr, keys ? nullptr : x, mine, static_cast<int>(from), rows, frames, head,
                         1.f / std::sqrt(static_cast<float>(head)), laid + h * one);
      }
    });
  };
  by_heads([&](int first, int count, float* laid, float* chunk, float* own) { lay_out(l.v, false, first, count, laid, chunk, own); });
  session.run([&](int t) {  // the keys and queries are of turned rows, the values are not
    const auto [first, rows] = share(frames, t);
    float* x = normed_ + first * width;
    kernels_.rotate(x, width, rows, shape_.heads, head, turns_.get() + static_cast<size_t>(first) * head, x, width);
  });
  by_heads([&](int first, int count, float* laid, float* chunk, float* own) {
    lay_out(l.qk, true, first, count, laid, chunk, own);
    const size_t mine = static_cast<size_t>(count) * head;
    in_chunks(frames, [&](size_t from, int rows) {
      kernels_.product(l.qk, {first * panels, count * panels, 0, shape_.width}, normed_ + from * width, width, rows, chunk, mine, true,
                       Activation::kNone, own);
      for (int h = 0; h < count; ++h) {
        kernels_.attend(chunk + h * head, mine, rows, laid + h * one, frames, nullptr, head, mixed_ + from * width + (first + h) * head,
                        width, own);
      }
    });
  });
  multiply_add(session, l.attn_out, mixed_, width, frames, state_.get(), width);
}

void CpuConformer::convolution(Team::Session& session, const Layer& l, int frames) {
  const size_t width = shape_.width;
  const int side = shape_.kernel / 2, half = shape_.width / kPanel;
  session.run([&](int t) {
    const auto [first, count] = share(half / 2, t);
    if (count == 0) return;
    const int columns = 32 * count;
    const size_t offset = static_cast<size_t>(first) * 32;
    float* gated = scratch_[t].get();
    float *a = gated + static_cast<size_t>(frames + 2 * side) * columns, *b = a + kChunk * columns, *own = b + kChunk * columns;
    std::fill_n(gated, side * columns, 0.f);  // the convolution reads zeros past either end
    std::fill_n(gated + static_cast<size_t>(frames + side) * columns, side * columns, 0.f);
    in_chunks(frames, [&](size_t from, int rows) {
      const float* x = normed_ + from * width;
      kernels_.product(l.gate, {2 * first, 2 * count, 0, shape_.width}, x, width, rows, a, columns, true, Activation::kNone, own);
      kernels_.product(l.gate, {half + 2 * first, 2 * count, 0, shape_.width}, x, width, rows, b, columns, true, Activation::kNone, own);
      kernels_.gate(a, columns, b, columns, rows, columns, gated + (side + from) * columns, columns, Activation::kNone);
    });
    kernels_.depthwise(gated, columns, frames, columns, shape_.kernel, l.depth + offset, width, l.depth_bias + offset,
                       mixed_ + offset, width);
  });
  session.run([&](int t) {
    const auto [first, rows] = share(frames, t);
    kernels_.norm(mixed_ + first * width, width, rows, shape_.width, l.depth_norm.gain, l.depth_norm.bias,
                  normed_ + first * width, width, Activation::kSilu);
  });
  multiply_add(session, l.conv_out, normed_, width, frames, state_.get(), width);
}

void CpuConformer::run(const Features& recording, void* const* out) {
  const size_t width = shape_.width;
  const int mel_frames = recording.frames;
  const int side = shape_.subsample_kernel / 2, half = (mel_frames + 1) / 2, frames = encoder_frames(mel_frames);
  // The strided convolutions read zeros past either end.
  float* mel = state_.get();
  std::fill_n(mel, side * kMels, 0.f);
  std::copy_n(recording.mel, static_cast<size_t>(mel_frames) * kMels, mel + side * kMels);
  std::fill_n(mel + static_cast<size_t>(side + mel_frames) * kMels, side * kMels, 0.f);
  std::fill_n(half_, side * width, 0.f);
  std::fill_n(half_ + (side + half) * width, side * width, 0.f);

  Team::Session session(team_);
  // The state's frames, normalised for the next module, into normed_; `last`: of the layer before, for the state itself.
  const auto prepare = [&](const Norm& next, const Norm* last = nullptr) {
    session.run([&](int t) {
      const auto [first, rows] = share(frames, t);
      float *x = state_.get() + first * width, *y = normed_ + first * width;
      if (last) kernels_.norm(x, width, rows, shape_.width, last->gain, last->bias, x, width, Activation::kNone);
      kernels_.norm(x, width, rows, shape_.width, next.gain, next.bias, y, width, Activation::kNone);
    });
  };
  // Adds half of the module's output to the state. The others add theirs too.
  const auto feed = [&](const FeedForward& ffn) {
    feed_forward(session, ffn, normed_, state_.get(), frames, Activation::kSilu, 0.5f);
  };

  multiply(session, subsample_[0], mel, 2 * kMels, half, half_ + side * width, width, Activation::kRelu);
  multiply(session, subsample_[1], half_, 2 * width, frames, state_.get(), width, Activation::kRelu);
  for (int i = 0; i < shape_.layers; ++i) {
    const Layer& l = layers_[i];
    prepare(l.ffn_norm[0], i ? &layers_[i - 1].norm : nullptr);
    feed(l.ffn[0]);
    prepare(l.attn_norm);
    attention(session, l, frames);
    prepare(l.conv_norm);
    convolution(session, l, frames);
    prepare(l.ffn_norm[1]);
    feed(l.ffn[1]);
  }
  const Norm& last = layers_.back().norm;
  session.run([&](int t) {
    const auto [first, rows] = share(frames, t);
    float* x = state_.get() + first * width;
    kernels_.norm(x, width, rows, shape_.width, last.gain, last.bias, x, width, Activation::kNone);
  });
  finish(session, state_.get(), shape_.width, frames, normed_, out);
}

}  // namespace

std::unique_ptr<CpuEncoder> cpu_conformer(const Pack& pack, const std::string& prefix, const Shape& shape, std::vector<Head> heads,
                                          int longest, const Kernels& kernels, Team& team) {
  return std::make_unique<CpuConformer>(pack, prefix, shape, std::move(heads), longest, kernels, team);
}

}  // namespace mm_gigaam
