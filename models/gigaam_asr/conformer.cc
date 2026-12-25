// The Conformer of GigaAM v3 and of the publisher's speech detector.
#include "frontend.h"
#include "graphs.h"

#include <algorithm>
#include <cmath>

namespace mm_gigaam {
namespace {

constexpr float kEps = 1e-5f;

struct Layer {
  struct FeedForward {
    Linear norm, up, down;
  };
  FeedForward ffn[2];
  Linear attn_norm, qk, v, attn_out;
  Linear conv_norm, gate, depth, depth_norm, conv_out;
  Linear norm;
};

class Conformer final : public Net {
 public:
  Conformer(Weights& weights, const std::string& prefix, const Shape& s, std::vector<Head> heads)
      : weights_(weights), s_(s), heads_(std::move(heads)),
        type_(weights.type(prefix + "subsample.1.weight", s.width * s.subsample_kernel, s.width)) {
    const auto norm = [&](const std::string& name) {
      return Linear{weights.vector(name + ".weight", s.width), weights.vector(name + ".bias", s.width)};
    };
    subsample_[0] = weights.linear(prefix + "subsample.0", kMels * s.subsample_kernel, s.width);
    subsample_[1] = weights.linear(prefix + "subsample.1", s.width * s.subsample_kernel, s.width);
    for (int i = 0; i < s.layers; ++i) {
      const std::string p = prefix + "layers." + std::to_string(i) + ".";
      Layer l{};
      for (int j = 0; j < 2; ++j) {
        const std::string f = p + "ffn" + std::to_string(j + 1) + ".";
        l.ffn[j] = {norm(f + "norm"), weights.linear(f + "up", s.width, s.expansion * s.width),
                    weights.linear(f + "down", s.expansion * s.width, s.width)};
      }
      l.attn_norm = norm(p + "attn.norm");
      l.qk = weights.linear(p + "attn.qk", s.width, 2 * s.width);
      l.v = weights.linear(p + "attn.v", s.width, s.width);
      l.attn_out = weights.linear(p + "attn.out", s.width, s.width);
      l.conv_norm = norm(p + "conv.norm");
      l.gate = weights.linear(p + "conv.gate", s.width, 2 * s.width);
      l.depth = {weights.kernel(p + "conv.depth.weight", s.width, s.kernel), weights.vector(p + "conv.depth.bias", s.width)};
      l.depth_norm = norm(p + "conv.depth_norm");
      l.conv_out = weights.linear(p + "conv.out", s.width, s.width);
      l.norm = norm(p + "norm");
      layers_.push_back(l);
    }
    for (const Head& head : heads_) {
      ends_.push_back(weights.linear(prefix + head.name, s.width, head.outputs, type_));
    }
  }

  int padded(int mel_frames, int) const override { return std::max(mel_frames, 5); }  // ggml's convolution wants two frames

  std::vector<ggml_tensor*> build(ggml_context* c, ggml_cgraph* graph, const Layout& layout) override {
    const int64_t batch = layout.batch, mel_frames = layout.mel_frames;
    const bool masked = layout.masked;
    const Builder b{c, type_ == GGML_TYPE_F32, weights_.cuda(), weights_.blas()};
    const Shape& s = s_;
    const int64_t width = s.width, heads = s.heads, head = s.head();
    const int64_t half = (mel_frames + 1) / 2, frames = encoder_frames(mel_frames), total = frames * batch;
    const int side = s.subsample_kernel / 2;  // zero frames on either side of a convolution
    const auto norm = [&](const Linear& n, ggml_tensor* x) {
      return ggml_add_inplace(c, ggml_mul_inplace(c, ggml_norm(c, x, kEps), n.w), n.b);
    };
    // A convolution of stride two: every output reads `kernel` frames side by side.
    const auto subsample = [&](const Linear& l, ggml_tensor* x, int64_t out) {
      const int64_t in = x->ne[0], kernel = s.subsample_kernel;
      auto* windows = ggml_cont(c, ggml_view_3d(c, x, in * kernel, out, batch, 2 * x->nb[1], x->nb[2], 0));
      return ggml_relu_inplace(c, b.linear(l, ggml_reshape_2d(c, windows, in * kernel, out * batch)));
    };

    mel_ = b.input(ggml_new_tensor_3d(c, GGML_TYPE_F32, kMels, mel_frames + 2 * side, batch));
    positions_ = b.input(ggml_new_tensor_1d(c, GGML_TYPE_I32, frames));
    ggml_tensor* x = subsample(subsample_[0], mel_, half);
    halves_ = mask_ = {};
    if (masked) {  // frames past the end of a shorter recording are zero, as the convolution's own padding is
      halves_ = b.mask(half, batch);
      mask_ = b.mask(frames, batch);
      x = ggml_mul_inplace(c, x, halves_.valid);
    }
    x = ggml_pad_ext(c, ggml_reshape_3d(c, x, width, half, batch), 0, 0, side, side, 0, 0, 0, 0);
    x = subsample(subsample_[1], x, frames);

    for (const Layer& l : layers_) {
      const auto feed_forward = [&](const Layer::FeedForward& f) {
        auto* y = b.linear(f.down, ggml_silu_inplace(c, b.linear(f.up, norm(f.norm, x))));
        return ggml_add_inplace(c, x, ggml_scale_inplace(c, y, 0.5f));
      };
      x = feed_forward(l.ffn[0]);

      // Attention. The rotation comes before the projections, over the heads' slices of the normalised input.
      auto* y = norm(l.attn_norm, x);
      auto* turned = ggml_rope_ext(c, ggml_reshape_4d(c, y, head, heads, frames, batch), positions_, nullptr,
                                   static_cast<int>(head), GGML_ROPE_TYPE_NEOX, 0, s.rope_base, 1, 0, 1, 0, 0);
      auto* qk = b.linear(l.qk, ggml_reshape_2d(c, turned, width, total));
      y = b.attention(qk, b.linear(l.v, y), masked ? &mask_ : nullptr, head, heads, frames, batch);
      x = ggml_add_inplace(c, x, b.linear(l.attn_out, y));

      // Convolution: gated pointwise, depthwise over time, pointwise.
      auto* gated = b.linear(l.gate, norm(l.conv_norm, x));
      const auto part = [&](int64_t offset) {
        return ggml_cont(c, ggml_view_2d(c, gated, width, total, gated->nb[1], offset * sizeof(float)));
      };
      y = ggml_mul_inplace(c, part(0), ggml_sigmoid_inplace(c, part(width)));
      if (masked) y = ggml_mul_inplace(c, y, mask_.valid);
      auto* series = ggml_permute(c, ggml_reshape_4d(c, y, width, frames, 1, batch), 2, 0, 1, 3);
      auto* kernel = ggml_permute(c, ggml_reshape_4d(c, l.depth.w, 1, width, s.kernel, 1), 2, 3, 0, 1);
      y = ggml_conv_2d_dw_direct(c, kernel, series, 1, 1, s.kernel / 2, 0, 1, 1);
      y = ggml_reshape_2d(c, ggml_permute(c, y, 1, 2, 0, 3), width, total);
      y = ggml_add_inplace(c, y, l.depth.b);
      x = ggml_add_inplace(c, x, b.linear(l.conv_out, ggml_silu_inplace(c, norm(l.depth_norm, y))));

      x = norm(l.norm, feed_forward(l.ffn[1]));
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
      std::copy_n(batch[b].mel, static_cast<size_t>(batch[b].frames) * kMels, mel.data() + row * b + s_.subsample_kernel / 2 * kMels);
    }
    ggml_backend_tensor_set(mel_, mel.data(), 0, mel.size() * sizeof(float));
    std::vector<int32_t> positions(positions_->ne[0]);
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));
    if (halves_.valid) {
      Builder::set(halves_, batch, 2);
      Builder::set(mask_, batch, 4);
    }
  }

 private:
  const Weights& weights_;
  const Shape s_;
  const std::vector<Head> heads_;
  const ggml_type type_;  // that the products compute in
  Linear subsample_[2];
  std::vector<Layer> layers_;
  std::vector<Linear> ends_;
  ggml_tensor *mel_ = nullptr, *positions_ = nullptr;
  Builder::Mask halves_, mask_;
};

}  // namespace

std::unique_ptr<Net> conformer(Weights& weights, const std::string& prefix, const Shape& shape, std::vector<Head> heads) {
  return std::make_unique<Conformer>(weights, prefix, shape, std::move(heads));
}

}  // namespace mm_gigaam
