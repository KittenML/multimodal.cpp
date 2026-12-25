// The Zapformer of GigaAM v4 and Multilingual v2 on the CPU.
#include "cpu_encoder.h"
#include "frontend.h"

#include <cmath>

namespace mm_gigaam {

namespace {

constexpr float kEps = 1e-6f;
constexpr int kBands[] = {kMels, 31, 15};  // after each convolution
constexpr int kFrontBlock = 32;            // encoder frames that go through the convolutions at once

class CpuZapformer final : public CpuEncoder {
 public:
  CpuZapformer(const Pack& pack, const ZapformerShape& shape, std::vector<Head> heads, int longest, const Kernels& kernels, Team& team);
  void run(const Features& recording, void* const* out) override;

 private:
  struct Layer {
    FeedForward ffn[2];
    const float *attn_norm, *norm;
    Matrix qk, vg, attn_out;
    Matrix gate, conv_out;
    const float *depth, *depth_bias, *mean;
    Matrix film;
  };
  struct Stack {
    Matrix in, out;
    float scale;             // of the values that enter the layers
    std::vector<float> mix;  // of those and of every layer's in what leaves the stack
    std::vector<Layer> layers;
    Buffer turns;  // cosines and sines of the rotary embedding
  };
  // The rows of one stack: `before` are the stream's, and `rows` new. chunk: rows that see each other, or 0.
  struct Rows {
    int before, rows, chunk, left;
    // The first one of all that new row t sees, and the one after its last.
    Seen seen(int t) const {
      if (!chunk) return {0, before + rows};
      return {std::max(0, before + t - left), before + std::min((t / chunk + 1) * chunk, rows)};
    }
  };
  void front(const Features& recording, int first, int count, float* own) const;
  void attention(Team::Session& session, const ZapformerShape::Stack& s, const Stack& stack, const Layer& l, const Rows& r,
                 Stream::Layer* cache);
  void convolution(Team::Session& session, const ZapformerShape::Stack& s, const Layer& l, const Rows& r, Stream::Layer* cache);

  const ZapformerShape shape_;
  const Activation activation_, front_activation_;
  Matrix conv_[3], next_up_, next_down_, embed_;
  const float *next_depth_, *next_depth_bias_;  // [3 frames][3 bands][channels]
  std::vector<Stack> stacks_;
  std::vector<float> out_scale_;
  float out_eps_;
  FeedForward fuse_;
  size_t front_floats_;
  // The residual stream, a layer's input, the values on their way through it, what leaves the stack, a step's input or output.
  Buffer state_, input_, value_, mix_, normed_, mixed_;
};

CpuZapformer::CpuZapformer(const Pack& pack, const ZapformerShape& shape, std::vector<Head> heads, int longest,
                           const Kernels& kernels, Team& team)
    : CpuEncoder(std::move(heads), kernels, team), shape_(shape), activation_(shape.silu ? Activation::kSilu : Activation::kSwish),
      front_activation_(shape.silu ? Activation::kSilu : Activation::kSwishFront) {
  Loader loader(*this, pack);
  const auto [c1, c2, c3] = shape.channels;
  const int width = shape.width();
  loader.convolution("embed.conv1", 1, c1, &conv_[0]);
  loader.convolution("embed.conv2", c1, c2, &conv_[1]);
  loader.convolution("embed.conv3", c2, c3, &conv_[2]);
  loader.linear("embed.up", c3, 3 * c3, &next_up_);
  loader.linear("embed.down", 3 * c3, c3, &next_down_);
  loader.linear("embed.out", kBands[2] * c3, width, &embed_);
  const float* depth = pack.floats("embed.depth.weight", 3, 3, 1, c3);
  std::vector<float> taps(static_cast<size_t>(9) * c3);
  for (int c = 0; c < c3; ++c) {
    for (int k = 0; k < 9; ++k) taps[k * c3 + c] = depth[c * 9 + k];
  }
  next_depth_ = loader.keep(taps.data(), taps.size());
  next_depth_bias_ = loader.vector("embed.depth.bias", c3);

  const size_t frames = encoder_frames(longest) + 1;
  int index = 0;
  size_t need = product_scratch(kBands[2] * c3), rows_of_values = frames * (width + kLanguage);
  int widest = width;
  stacks_.resize(shape.stacks.size());
  for (size_t i = 0; i < shape.stacks.size(); ++i) {
    const auto& s = shape.stacks[i];
    Stack& stack = stacks_[i];
    const std::string a = "stacks." + std::to_string(i) + ".";
    loader.matrix(a + "in.weight", width * s.factor, s.width, &stack.in);
    loader.matrix(a + "out.weight", s.width, width * s.factor, &stack.out);
    stack.scale = *pack.floats(a + "scale", 1);
    stack.mix.assign(pack.floats(a + "mix", s.layers + 1), pack.floats(a + "mix", s.layers + 1) + s.layers + 1);
    stack.layers.resize(s.layers);
    const int inner = s.heads * s.head;
    for (int j = 0; j < s.layers; ++j) {
      const std::string b = a + "layers." + std::to_string(j) + ".";
      Layer& l = stack.layers[j];
      for (int k = 0; k < (s.kernel ? 2 : 1); ++k) {
        const std::string f = b + "ffn" + std::to_string(k + 1) + ".";
        loader.linear(f + "up", s.width, s.expansion * s.width, &l.ffn[k].up);
        loader.linear(f + "down", s.expansion * s.width, s.width, &l.ffn[k].down);
      }
      l.attn_norm = loader.vector(b + "attn.norm", s.width);
      loader.linear(b + "attn.qk", s.width, 2 * inner, &l.qk);
      loader.linear(b + "attn.vg", s.width, 3 * inner, &l.vg);
      loader.linear(b + "attn.out", inner, s.width, &l.attn_out);
      if (s.kernel) {
        loader.linear(b + "conv.gate", s.width, 2 * s.width, &l.gate);
        l.depth = loader.keep(pack.floats(b + "conv.depth.weight", s.width, s.kernel), static_cast<size_t>(s.kernel) * s.width);
        l.depth_bias = loader.vector(b + "conv.depth.bias", s.width);
        l.mean = loader.vector(b + "conv.mean", s.width);
        loader.linear(b + "conv.out", s.width, s.width, &l.conv_out);
      }
      l.norm = loader.vector(b + "norm", s.width);
      if (shape.film && ++index % shape.film == 0) loader.linear(b + "film", kLanguage, 2 * s.width, &l.film);
    }
    const size_t rows = frames / s.factor + 1, all = rows + kLeft / s.factor, wide = padded_width(static_cast<int>(all));
    const size_t most = static_cast<size_t>(share_most(s.heads)) * s.head, columns = static_cast<size_t>(share_most(s.width / 32)) * 32;
    need = std::max({need, product_scratch(width * s.factor), feed_forward_scratch(s.width, s.expansion * s.width),
                     multiply_add_scratch(inner, s.width), multiply_add_scratch(s.width, width * s.factor),
                     all * 5 * most + std::max(product_scratch(s.width), 2 * wide * s.head + kPanel * wide),
                     (2 * all + 2 * s.kernel + kLeft + 2) * columns + product_scratch(s.width)});
    rows_of_values = std::max(rows_of_values, rows * std::max(s.width, inner));
    widest = std::max(widest, s.width);
    stack.turns = buffer(all * s.head);
    for (int k = 0; k < s.head / 2; ++k) {
      const double step = std::pow(static_cast<double>(kZapformerRope), -2.0 * k / s.head);
      for (size_t t = 0; t < all; ++t) {
        stack.turns[t * s.head + k] = static_cast<float>(std::cos(static_cast<double>(t) * step));
        stack.turns[t * s.head + s.head / 2 + k] = static_cast<float>(std::sin(static_cast<double>(t) * step));
      }
    }
  }
  out_scale_.assign(width, *pack.floats("norm.scale", 1));
  out_eps_ = *pack.floats("norm.eps", 1);
  if (shape.film) {
    loader.linear("language.up", width + kLanguage, kLanguageHidden, &fuse_.up);
    loader.linear("language.down", kLanguageHidden, width, &fuse_.down);
    need = std::max(need, feed_forward_scratch(width + kLanguage, kLanguageHidden));
  }
  for (size_t h = 0; h < heads_.size(); ++h) loader.linear(heads_[h].name, width, heads_[h].outputs, &ends_[h]);
  loader.load();

  // Of a block: every convolution's rows, the pointwise ones' values, the rows of the last product, patches.
  const size_t block = kFrontBlock + 3;
  const int wide[] = {padded_width(c1), padded_width(c2), padded_width(c3)};
  front_floats_ = (4 * block * kBands[0] * wide[0]) + (2 * block * kBands[1] * wide[1]) + (block * kBands[2] * wide[2]) +
                  static_cast<size_t>(kBands[2]) * 5 * wide[2] + block * kBands[2] * c3 + static_cast<size_t>(9) * kBands[0] * std::max(c1, c2);
  need = std::max(need, front_floats_ + product_scratch(std::max(kBands[2] * c3, 9 * c2)));
  for (auto* each : {&state_, &input_, &value_, &mix_, &normed_, &mixed_}) *each = buffer(rows_of_values);
  for (int t = 0; t < team.size(); ++t) {
    parts_.push_back(buffer(kBlock * static_cast<size_t>(widest)));
    scratch_.push_back(buffer(need));
  }
}

// Encoder frames [first, first + count) of the convolutions in front, count <= kFrontBlock, into the state. They are
// calculated from the features each time, with the few frames that the blocks before had too.
void CpuZapformer::front(const Features& recording, int first, int count, float* own) const {
  const auto& c = shape_.channels;
  const int wide[] = {padded_width(c[0]), padded_width(c[1]), padded_width(c[2])};  // the kernels write whole panels
  const int width = shape_.width(), last = first + count;
  const int position = recording.stream ? static_cast<int>(std::min<int64_t>(recording.stream->position, kEarlier)) : 0;
  // Every level's first row and number of rows. The frames before the recording and after its end are zeros at each level.
  const int from[] = {4 * first - 11, 2 * first - 5, first - 2}, rows[] = {4 * last - from[0], 2 * last - from[1], last - from[2]};
  int ends[] = {recording.frames, (recording.frames + 1) / 2, encoder_frames(recording.frames)};
  float* level[3];
  for (int i = 0; i < 3; ++i) {
    level[i] = own;
    own += static_cast<size_t>(rows[i]) * kBands[i] * wide[i];
  }
  float* values = own;
  float* flat = values + static_cast<size_t>(kBands[2]) * 5 * wide[2];
  float* patches = flat + static_cast<size_t>(count) * kBands[2] * c[2];
  float* room = patches + static_cast<size_t>(9) * kBands[0] * std::max(c[0], c[1]);  // for the products
  for (int i = 0; i < 3; ++i) {
    const int stride = i ? 2 : 1, in = i ? c[i - 1] : 1, wide_in = i ? wide[i - 1] : 1, bands_in = i ? kBands[i - 1] : kMels;
    const size_t in_row = static_cast<size_t>(bands_in) * wide_in, out_row = static_cast<size_t>(kBands[i]) * wide[i];
    for (int r = 0; r < rows[i]; ++r) {
      const int t = from[i] + r;
      float* to = level[i] + r * out_row;
      if (t < -(position * 4 >> i) || t >= ends[i]) {
        std::fill_n(to, out_row, 0.f);
        continue;
      }
      float* patch = patches;
      for (int f = 0; f < kBands[i]; ++f) {
        for (int k = 0; k < 9; ++k, patch += in) {
          const int at = stride * t + k / 3 - (i ? 1 : 2), band = stride * f + k % 3 - (i ? 0 : 1);
          const bool inside = band >= 0 && band < bands_in;
          if (i == 0) {
            *patch = inside && at >= -position * 4 && at < recording.frames ? recording.mel[at * kMels + band] : 0.f;
          } else {
            std::copy_n(level[i - 1] + (at - from[i - 1]) * static_cast<std::ptrdiff_t>(in_row) + band * wide_in, in, patch);
          }
        }
      }
      kernels_.product(conv_[i], {0, conv_[i].panels(), 0, 9 * in}, patches, 9 * in, kBands[i], to, wide[i], true, activation_, room);
    }
  }
  const int channels = c[2], apart = wide[2];
  float *up = values + static_cast<size_t>(kBands[2]) * apart, *down = up + static_cast<size_t>(kBands[2]) * 3 * apart;
  for (int r = 0; r < count; ++r) {
    const float* x = level[2] + static_cast<size_t>(r) * kBands[2] * apart;  // two frames earlier
    for (int f = 0; f < kBands[2]; ++f) {
      float* y = values + f * apart;
      std::copy_n(next_depth_bias_, channels, y);
      for (int k = 0; k < 9; ++k) {
        const int band = f + k % 3 - 1;
        if (band < 0 || band >= kBands[2]) continue;
        const float *a = x + (k / 3 * kBands[2] + band) * apart, *w = next_depth_ + k * channels;
        for (int i = 0; i < channels; ++i) y[i] += a[i] * w[i];
      }
    }
    kernels_.product(next_up_, {0, next_up_.panels(), 0, channels}, values, apart, kBands[2], up, 3 * apart, true,
                     front_activation_, room);
    kernels_.product(next_down_, {0, next_down_.panels(), 0, 3 * channels}, up, 3 * apart, kBands[2], down, apart, true,
                     Activation::kNone, room);
    const float* same = x + static_cast<size_t>(2) * kBands[2] * apart;
    float* row = flat + static_cast<size_t>(r) * kBands[2] * channels;
    for (int f = 0; f < kBands[2]; ++f) {
      for (int i = 0; i < channels; ++i) row[i * kBands[2] + f] = same[f * apart + i] + down[f * apart + i];
    }
  }
  kernels_.product(embed_, {0, embed_.panels(), 0, embed_.depth}, flat, embed_.depth, count, state_.get() + static_cast<size_t>(first) * width,
                   width, true, Activation::kNone, room);
}

// The keys and queries are of the layer's input, in normed_, and the values and gates of value_, which its output is added to.
void CpuZapformer::attention(Team::Session& session, const ZapformerShape::Stack& s, const Stack& stack, const Layer& l, const Rows& r,
                             Stream::Layer* cache) {
  const size_t width = s.width, inner = static_cast<size_t>(s.heads) * s.head;
  const int panels = s.head / kPanel, all = r.before + r.rows;
  std::vector<Seen> seen;
  if (r.chunk) {
    for (int t = 0; t < r.rows; ++t) seen.push_back(r.seen(t));
  }
  session.run([&](int thread) {
    const auto [first, count] = share(s.heads, thread);
    if (count == 0) return;
    const size_t mine = static_cast<size_t>(count) * s.head, stride = 5 * mine, offset = static_cast<size_t>(first) * s.head;
    float* q = scratch_[thread].get();
    float *k = q + mine, *v = k + mine, *in = v + mine, *out = in + mine, *own = q + all * stride;
    const auto recall = [&](std::vector<float>& rows, float* here) {
      for (int t = 0; t < r.before; ++t) std::copy_n(rows.data() + t * inner + offset, mine, here + t * stride);
    };
    const auto remember = [&](std::vector<float>& rows, const float* here) {
      const int kept = std::min(all, r.left);
      for (int t = 0; t < kept; ++t) std::copy_n(here + (all - kept + t) * stride, mine, rows.data() + t * inner + offset);
    };
    in_chunks(r.rows, [&](size_t from, int rows) {
      const float *normed = normed_.get() + from * width, *value = value_.get() + from * width;
      const size_t to = (r.before + from) * stride;
      const auto part = [&](int group) { return Slice{(group * s.heads + first) * panels, count * panels, 0, s.width}; };
      kernels_.product(l.qk, part(0), normed, width, rows, q + to, stride, true, Activation::kNone, own);
      kernels_.product(l.qk, part(1), normed, width, rows, k + to, stride, true, Activation::kNone, own);
      kernels_.product(l.vg, part(0), value, width, rows, v + to, stride, true, Activation::kNone, own);
      kernels_.product(l.vg, part(1), value, width, rows, in + to, stride, true, Activation::kNone, own);
      kernels_.product(l.vg, part(2), value, width, rows, out + to, stride, true, Activation::kNone, own);
      kernels_.gate(v + to, stride, in + to, stride, rows, static_cast<int>(mine), v + to, stride, Activation::kNone);
    });
    if (cache) {
      recall(cache->keys, k);
      recall(cache->values, v);
      remember(cache->keys, k);
      remember(cache->values, v);
    }
    const size_t fresh = r.before * stride;
    kernels_.rotate(q + fresh, stride, r.rows, count, s.head, stack.turns.get() + static_cast<size_t>(r.before) * s.head, q + fresh, stride);
    kernels_.rotate(k, stride, all, count, s.head, stack.turns.get(), k, stride);
    float* mixed = mixed_.get() + offset;
    float* scores = own + 2 * static_cast<size_t>(padded_width(all)) * s.head;
    for (int h = 0; h < count; ++h) {
      const size_t at = static_cast<size_t>(h) * s.head;
      kernels_.lay_out(k + at, v + at, stride, 0, all, all, s.head, 1.f / std::sqrt(static_cast<float>(s.head)), own);
      kernels_.attend(q + fresh + at, stride, r.rows, own, all, seen.empty() ? nullptr : seen.data(), s.head, mixed + at, inner, scores);
    }
    kernels_.gate(mixed, inner, out + fresh, stride, r.rows, static_cast<int>(mine), mixed, inner, Activation::kNone);
  });
  multiply_add(session, l.attn_out, mixed_.get(), inner, r.rows, value_.get(), width);
}

// Gated pointwise, depthwise over time plus the mean of the frames that are seen, pointwise: of value_, added to it.
void CpuZapformer::convolution(Team::Session& session, const ZapformerShape::Stack& s, const Layer& l, const Rows& r,
                               Stream::Layer* cache) {
  const size_t width = s.width;
  const int side = s.kernel / 2, half = s.width / kPanel, all = r.before + r.rows;
  session.run([&](int thread) {
    const auto [first, count] = share(half / 2, thread);
    if (count == 0) return;
    const int columns = 32 * count;
    const size_t offset = static_cast<size_t>(first) * 32;
    float* series = scratch_[thread].get();  // `side` rows of zeros, the stream's rows, the new ones, `side` rows of zeros
    float* gates = series + static_cast<size_t>(all + 2 * side) * columns;
    float* chunk = gates + static_cast<size_t>(r.rows) * columns;
    float* bias = chunk + static_cast<size_t>(r.chunk + 2 * side) * columns;
    float *own = bias + columns, *x = series + static_cast<size_t>(side) * columns, *fresh = x + static_cast<size_t>(r.before) * columns;
    std::fill_n(series, side * columns, 0.f);
    std::fill_n(x + static_cast<size_t>(all) * columns, side * columns, 0.f);
    in_chunks(r.rows, [&](size_t from, int rows) {
      const float* value = value_.get() + from * width;
      kernels_.product(l.gate, {2 * first, 2 * count, 0, s.width}, value, width, rows, fresh + from * columns, columns, true,
                       Activation::kNone, own);
      kernels_.product(l.gate, {half + 2 * first, 2 * count, 0, s.width}, value, width, rows, gates + from * columns, columns, true,
                       Activation::kNone, own);
    });
    if (cache) {
      for (int t = 0; t < r.before; ++t) std::copy_n(cache->series.data() + t * width + offset, columns, x + static_cast<size_t>(t) * columns);
      const int kept = std::min(all, r.left);
      for (int t = 0; t < kept; ++t) {
        std::copy_n(x + static_cast<size_t>(all - kept + t) * columns, columns, cache->series.data() + t * width + offset);
      }
    }
    const auto mean = [&](const Seen& seen) {  // times its weights, plus the convolution's bias
      std::fill_n(bias, columns, 0.f);
      for (int t = seen.first; t < seen.end; ++t) {
        const float* row = x + static_cast<size_t>(t) * columns;
        for (int i = 0; i < columns; ++i) bias[i] += row[i];
      }
      const float share = 1.f / static_cast<float>(seen.end - seen.first);
      for (int i = 0; i < columns; ++i) bias[i] = bias[i] * share * l.mean[offset + i] + l.depth_bias[offset + i];
    };
    float* mixed = mixed_.get() + offset;
    if (!r.chunk) {
      mean(r.seen(0));
      kernels_.depthwise(fresh - side * columns, columns, r.rows, columns, s.kernel, l.depth + offset, width, bias, mixed, width);
    }
    for (int from = 0; r.chunk && from < r.rows; from += r.chunk) {  // the convolution sees nothing after the chunk
      const int rows = std::min(r.chunk, r.rows - from);
      std::copy_n(fresh + (from - side) * columns, static_cast<size_t>(rows + side) * columns, chunk);
      std::fill_n(chunk + static_cast<size_t>(rows + side) * columns, side * columns, 0.f);
      for (int t = 0; t < rows; ++t) {
        mean(r.seen(from + t));
        kernels_.depthwise(chunk + static_cast<size_t>(t) * columns, columns, 1, columns, s.kernel, l.depth + offset, width, bias,
                           mixed + (from + t) * width, width);
      }
    }
    kernels_.gate(mixed, width, gates, columns, r.rows, columns, mixed, width, activation_);
  });
  multiply_add(session, l.conv_out, mixed_.get(), width, r.rows, value_.get(), width);
}

void CpuZapformer::run(const Features& recording, void* const* out) {
  const size_t width = shape_.width();
  const int frames = encoder_frames(recording.frames);
  Stream* stream = recording.stream;
  if (stream && stream->layers.empty()) {
    for (const auto& s : shape_.stacks) {
      const size_t left = kLeft / s.factor;
      for (int i = 0; i < s.layers; ++i) {
        stream->layers.push_back({std::vector<float>(left * s.heads * s.head), std::vector<float>(left * s.heads * s.head),
                                  std::vector<float>(s.kernel ? left * s.width : 0)});
      }
    }
  }
  Team::Session session(team_);
  const auto by_rows = [&](int rows, const auto& step) {
    session.run([&](int t) {
      const auto [first, count] = share(rows, t);
      if (count > 0) step(static_cast<size_t>(first), count);
    });
  };
  session.run([&](int t) {
    const auto [first, rows] = share(frames, t);
    for (int done = 0; done < rows; done += kFrontBlock) {
      front(recording, first + done, std::min(kFrontBlock, rows - done), scratch_[t].get());
    }
  });

  size_t index = 0;
  for (size_t i = 0; i < stacks_.size(); ++i) {
    const auto& s = shape_.stacks[i];
    const Stack& stack = stacks_[i];
    const size_t here = s.width, wide = width * s.factor;
    const int left = kLeft / s.factor;
    const Rows r{stream ? static_cast<int>(std::min<int64_t>(stream->position / s.factor, left)) : 0,
                 (frames + s.factor - 1) / s.factor, recording.chunk / s.factor, left};
    std::fill_n(state_.get() + frames * width, r.rows * wide - frames * width, 0.f);
    multiply(session, stack.in, state_.get(), wide, r.rows, input_.get(), here, Activation::kNone);
    // Rows [first, first + rows) of the values that enter a layer: into the mix, and as the layer's modules read them.
    const auto enter = [&](size_t first, int rows, const Layer* next) {
      const size_t at = first * here;
      if (!next) return;
      std::copy_n(input_.get() + at, rows * here, value_.get() + at);
      kernels_.rms(input_.get() + at, here, nullptr, 0, 0.f, rows, s.width, kEps, next->attn_norm, nullptr, normed_.get() + at, here);
    };
    by_rows(r.rows, [&](size_t first, int rows) {
      float *x = input_.get() + first * here, *mix = mix_.get() + first * here;
      for (size_t k = 0; k < rows * here; ++k) {
        mix[k] = x[k] * stack.mix[0];
        x[k] *= stack.scale;
      }
      enter(first, rows, &stack.layers[0]);
    });
    for (size_t j = 0; j < stack.layers.size(); ++j, ++index) {
      const Layer& l = stack.layers[j];
      Stream::Layer* cache = stream ? &stream->layers[index] : nullptr;
      feed_forward(session, l.ffn[0], value_.get(), value_.get(), r.rows, activation_, 1.f);
      attention(session, s, stack, l, r, cache);
      if (s.kernel) {
        convolution(session, s, l, r, cache);
        feed_forward(session, l.ffn[1], value_.get(), value_.get(), r.rows, activation_, 1.f);
      }
      // A language scales and shifts the values that leave some layers.
      std::vector<float> film(l.film.data ? 2 * here : 0), gain(l.film.data ? here : 0);
      if (l.film.data) {
        kernels_.product(l.film, {0, l.film.panels(), 0, kLanguage}, recording.language, kLanguage, 1, film.data(), 2 * here, true,
                         Activation::kNone, scratch_[0].get());
        for (size_t k = 0; k < here; ++k) gain[k] = l.norm[k] * (1.f + film[k]);
      }
      by_rows(r.rows, [&](size_t first, int rows) {
        float* x = input_.get() + first * here;
        kernels_.rms(x, here, value_.get() + first * here, here, 0.25f, rows, s.width, kEps, l.film.data ? gain.data() : l.norm,
                     l.film.data ? film.data() + here : nullptr, x, here);
        const float* part = x;
        kernels_.add(mix_.get() + first * here, here, rows, s.width, &part, 1, here, nullptr, stack.mix[j + 1]);
        enter(first, rows, j + 1 < stack.layers.size() ? &stack.layers[j + 1] : nullptr);
      });
    }
    multiply_add(session, stack.out, mix_.get(), here, r.rows, state_.get(), wide);
  }
  by_rows(frames, [&](size_t first, int rows) {
    float* x = state_.get() + first * width;
    kernels_.rms(x, width, nullptr, 0, 0.f, rows, shape_.width(), out_eps_ * out_eps_, out_scale_.data(), nullptr, x, width);
    if (!shape_.film) return;
    for (size_t t = first; t < first + rows; ++t) {
      float* row = normed_.get() + t * (width + kLanguage);
      std::copy_n(state_.get() + t * width, width, row);
      std::copy_n(recording.language, kLanguage, row + width);
    }
  });
  if (shape_.film) feed_forward(session, fuse_, normed_.get(), state_.get(), frames, Activation::kRelu, 1.f);
  finish(session, state_.get(), shape_.width(), frames, normed_.get(), out);
  if (stream) stream->position += frames;
}

}  // namespace

std::unique_ptr<CpuEncoder> cpu_zapformer(const Pack& pack, const ZapformerShape& shape, std::vector<Head> heads, int longest,
                                          const Kernels& kernels, Team& team) {
  return std::make_unique<CpuZapformer>(pack, shape, std::move(heads), longest, kernels, team);
}

}  // namespace mm_gigaam
