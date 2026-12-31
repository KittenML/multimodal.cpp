// Qwen2.5-VL as the publisher's pipeline uses it: the vision tower turns each picture into one state per 2 x 2 patches,
// and the language model reads the prompt with those states in place of its image tokens. Its last normalised states,
// without those of the system prompt, condition the transformer.
#include "qwen_image_edit_parts.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vc::media::edit {
namespace {

constexpr int64_t kWidth = 3584, kHeads = 28, kKeyHeads = 4, kHead = 128;
constexpr int kLayers = 28;
constexpr int32_t kImagePad = 151655;
constexpr float kEpsilon = 1e-6f;
constexpr int64_t kVisionWidth = 1280, kVisionHeads = 16, kVisionHead = 80, kPatch = 1176;
constexpr int kVisionLayers = 32;
constexpr int kWindow = 4;  // merged patches on a side of the windows that most vision blocks attend within

struct Linear {
  ggml_tensor *weight = nullptr, *bias = nullptr;
};

ggml_tensor* apply(ggml_context* c, const Linear& linear, ggml_tensor* x) {
  auto* result = ggml_mul_mat(c, linear.weight, x);
  return linear.bias ? ggml_add(c, result, linear.bias) : result;
}

struct Layer {
  ggml_tensor *norm1, *norm2;
  Linear q, k, v, out, gate, up, down;
};

struct VisionBlock {
  ggml_tensor *norm1, *norm2;
  Linear qkv, out, gate, up, down;
};

// The publisher's rotate_half on [head, ...]: the first half of each head turns against the second.
ggml_tensor* rotate(ggml_context* c, ggml_tensor* x, ggml_tensor* cosine, ggml_tensor* sine) {
  const int64_t half = x->ne[0] / 2;
  auto* low = ggml_cont(c, ggml_view_3d(c, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0));
  auto* high = ggml_cont(c, ggml_view_3d(c, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], size_t(half) * x->nb[0]));
  auto* first = ggml_sub(c, ggml_mul(c, low, cosine), ggml_mul(c, high, sine));
  auto* second = ggml_add(c, ggml_mul(c, high, cosine), ggml_mul(c, low, sine));
  return ggml_concat(c, first, second, 0);
}

// Attention of every query to every key with an additive mask [keys, queries]. query: [head, tokens, heads].
ggml_tensor* attend(ggml_context* c, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value, ggml_tensor* mask) {
  auto* scores = ggml_mul_mat(c, key, query);  // [keys, queries, heads]
  auto* probability = ggml_soft_max_ext(c, scores, mask, 1.0f / std::sqrt(float(query->ne[0])), 0.0f);
  auto* columns = ggml_cont(c, ggml_permute(c, value, 1, 0, 2, 3));  // [tokens, head, heads]
  auto* out = ggml_mul_mat(c, columns, probability);                 // [head, queries, heads]
  return ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));           // [head, heads, queries]
}

}  // namespace

struct Conditioner::Impl {
  explicit Impl(const std::filesystem::path& file, ggml_backend* device) : weights(file, device) {
    const auto at = [&](const std::string& name) {
      all.push_back(weights.at(name));
      return all.back();
    };
    const auto linear = [&](const std::string& name, bool bias) {
      return Linear{at(name + ".weight"), bias ? at(name + ".bias") : nullptr};
    };
    patch = at("visual.patch_embed.proj.weight");
    for (int i = 0; i < kVisionLayers; ++i) {
      const auto p = "visual.blocks." + std::to_string(i) + '.';
      vision.push_back({at(p + "norm1.weight"), at(p + "norm2.weight"), linear(p + "attn.qkv", true),
                        linear(p + "attn.proj", true), linear(p + "mlp.gate_proj", true),
                        linear(p + "mlp.up_proj", true), linear(p + "mlp.down_proj", true)});
    }
    merger_norm = at("visual.merger.ln_q.weight");
    merger_in = linear("visual.merger.mlp.0", true);
    merger_out = linear("visual.merger.mlp.2", true);
    embeddings = at("model.embed_tokens.weight");
    for (int i = 0; i < kLayers; ++i) {
      const auto p = "model.layers." + std::to_string(i) + '.';
      layers.push_back({at(p + "input_layernorm.weight"), at(p + "post_attention_layernorm.weight"),
                        linear(p + "self_attn.q_proj", true), linear(p + "self_attn.k_proj", true),
                        linear(p + "self_attn.v_proj", true), linear(p + "self_attn.o_proj", false),
                        linear(p + "mlp.gate_proj", false), linear(p + "mlp.up_proj", false),
                        linear(p + "mlp.down_proj", false)});
    }
    norm = at("model.norm.weight");
  }

  // Keeps the list of weights (load_together) so that they can leave the device and come back.
  Weights weights;
  std::vector<ggml_tensor*> all;
  ggml_tensor *patch, *merger_norm, *embeddings, *norm;
  Linear merger_in, merger_out;
  std::vector<VisionBlock> vision;
  std::vector<Layer> layers;
};

Conditioner::Conditioner(const std::filesystem::path& file, ggml_backend* backend)
    : impl_(std::make_unique<Impl>(file, backend)) {}
Conditioner::~Conditioner() = default;
bool Conditioner::loaded() const { return impl_->weights.loaded(); }
size_t Conditioner::bytes() const { return impl_->weights.bytes(); }
void Conditioner::unload() {
  // Forget the old buffer, or the next load would leave the tensors pointing at it.
  for (auto* tensor : impl_->all) tensor->buffer = nullptr, tensor->data = nullptr;
  impl_->weights.release();
}

bool Conditioner::load(size_t room) {
  if (loaded()) return true;
  return impl_->weights.load_together(room, 0);
}

std::vector<float> Conditioner::see(Device& device, const std::vector<float>& patches, int rows, int columns) {
  auto& m = *impl_;
  const int64_t count = int64_t(rows) * columns;
  Graph g;
  auto* c = g.c();
  auto* input = g.input(GGML_TYPE_F32, kPatch, count);
  auto* cosine = g.input(GGML_TYPE_F32, kVisionHead / 2, count, 1);
  auto* sine = g.input(GGML_TYPE_F32, kVisionHead / 2, count, 1);
  auto* mask = g.input(GGML_TYPE_F32, count, count);
  auto* h = ggml_mul_mat(c, m.patch, input);
  for (int i = 0; i < kVisionLayers; ++i) {
    const auto& block = m.vision[size_t(i)];
    const bool full = i % 8 == 7;
    auto* normed = ggml_mul(c, ggml_rms_norm(c, h, kEpsilon), block.norm1);
    auto* qkv = apply(c, block.qkv, normed);
    qkv = ggml_reshape_4d(c, qkv, kVisionHead, kVisionHeads, 3, count);
    const auto part = [&](int which) {  // [head, heads, tokens]
      return ggml_cont(c, ggml_view_4d(c, qkv, kVisionHead, kVisionHeads, 1, count, qkv->nb[1], qkv->nb[2], qkv->nb[3],
                                       size_t(which) * qkv->nb[2]));
    };
    const auto by_head = [&](ggml_tensor* t) {
      t = ggml_reshape_3d(c, t, kVisionHead, kVisionHeads, count);
      return ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));  // [head, tokens, heads]
    };
    auto* query = rotate(c, by_head(part(0)), cosine, sine);
    auto* key = rotate(c, by_head(part(1)), cosine, sine);
    auto* attended = attend(c, query, key, by_head(part(2)), full ? nullptr : mask);
    h = ggml_add(c, h, apply(c, block.out, ggml_reshape_2d(c, attended, kVisionWidth, count)));
    normed = ggml_mul(c, ggml_rms_norm(c, h, kEpsilon), block.norm2);
    auto* gated = ggml_mul(c, ggml_silu(c, apply(c, block.gate, normed)), apply(c, block.up, normed));
    h = ggml_add(c, h, apply(c, block.down, gated));
  }
  auto* normed = ggml_mul(c, ggml_rms_norm(c, h, kEpsilon), m.merger_norm);
  auto* merged = ggml_reshape_2d(c, ggml_cont(c, normed), 4 * kVisionWidth, count / 4);
  auto* output = g.output(apply(c, m.merger_out, ggml_gelu_erf(c, apply(c, m.merger_in, merged))));
  if (!device.allocate(g.graph)) throw std::runtime_error("Qwen2.5-VL vision graph does not fit on the device");

  // Patches come in blocks of 2 x 2 (one merged position), the blocks row by row. Rotary angles over rows then columns.
  const int64_t half = kVisionHead / 2, quarter = half / 2;
  std::vector<float> cosines(size_t(half * count)), sines(size_t(half * count));
  std::vector<int> window(static_cast<size_t>(count));
  for (int64_t p = 0; p < count; ++p) {
    const int group = int(p / 4), group_row = group / (columns / 2), group_column = group % (columns / 2);
    const int row = group_row * 2 + int(p % 4) / 2, column = group_column * 2 + int(p % 2);
    window[size_t(p)] = (group_row / kWindow) * columns + group_column / kWindow;
    for (int64_t i = 0; i < quarter; ++i) {
      const float frequency = 1.0f / std::pow(10000.0f, float(2 * i) / float(half));
      cosines[size_t(p * half + i)] = std::cos(float(row) * frequency);
      sines[size_t(p * half + i)] = std::sin(float(row) * frequency);
      cosines[size_t(p * half + quarter + i)] = std::cos(float(column) * frequency);
      sines[size_t(p * half + quarter + i)] = std::sin(float(column) * frequency);
    }
  }
  std::vector<float> blocks(size_t(count * count));
  for (int64_t q = 0; q < count; ++q)
    for (int64_t k = 0; k < count; ++k)
      blocks[size_t(q * count + k)] = window[size_t(q)] == window[size_t(k)] ? 0.0f : -std::numeric_limits<float>::infinity();
  set(input, patches.data());
  set(cosine, cosines.data());
  set(sine, sines.data());
  set(mask, blocks.data());
  device.compute(g.graph);
  return get(output);
}

std::vector<float> Conditioner::read(Device& device, std::span<const int32_t> ids, std::span<const Picture> pictures) {
  auto& m = *impl_;
  const int64_t count = int64_t(ids.size());

  // The token embeddings, with each picture's states over its image tokens.
  std::vector<float> embedded;
  {
    Graph g;
    auto* input = g.input(GGML_TYPE_I32, count);
    auto* rows = g.output(ggml_get_rows(g.c(), m.embeddings, input));
    if (!device.allocate(g.graph)) throw std::runtime_error("Qwen2.5-VL embedding graph does not fit on the device");
    set(input, ids.data());
    device.compute(g.graph);
    embedded = get(rows);
  }
  // Positions on three axes (time, row, column): text tokens count up on all three; a picture's tokens keep the time of
  // its first one and count rows and columns from there; text goes on from the largest position used.
  std::array<std::vector<int>, 3> positions;
  for (auto& axis : positions) axis.resize(size_t(count));
  int next = 0;
  size_t picture = 0;
  for (int64_t i = 0; i < count;) {
    if (picture < pictures.size() && int64_t(pictures[picture].first) == i) {
      const auto& shown = pictures[picture++];
      const int tokens = shown.rows * shown.columns;
      if (shown.states->size() != size_t(tokens * kWidth) || i + tokens > count)
        throw std::logic_error("Qwen2.5-VL picture states have the wrong size");
      std::copy(shown.states->begin(), shown.states->end(), embedded.begin() + size_t(i * kWidth));
      for (int t = 0; t < tokens; ++t) {
        positions[0][size_t(i + t)] = next;
        positions[1][size_t(i + t)] = next + t / shown.columns;
        positions[2][size_t(i + t)] = next + t % shown.columns;
      }
      i += tokens;
      next += std::max(shown.rows, shown.columns);
    } else {
      for (auto& axis : positions) axis[size_t(i)] = next;
      ++i, ++next;
    }
  }
  if (picture != pictures.size()) throw std::logic_error("Qwen2.5-VL picture was not placed");

  Graph g;
  auto* c = g.c();
  auto* input = g.input(GGML_TYPE_F32, kWidth, count);
  auto* cosine = g.input(GGML_TYPE_F32, kHead / 2, count, 1);
  auto* sine = g.input(GGML_TYPE_F32, kHead / 2, count, 1);
  auto* mask = g.input(GGML_TYPE_F32, count, count);
  auto* h = static_cast<ggml_tensor*>(input);
  for (const auto& layer : m.layers) {
    auto* normed = ggml_mul(c, ggml_rms_norm(c, h, kEpsilon), layer.norm1);
    const auto heads = [&](const Linear& linear, int64_t n) {  // [head, tokens, heads]
      auto* t = ggml_reshape_3d(c, apply(c, linear, normed), kHead, n, count);
      return ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
    };
    auto* query = rotate(c, heads(layer.q, kHeads), cosine, sine);
    auto* key = rotate(c, heads(layer.k, kKeyHeads), cosine, sine);
    auto* value = heads(layer.v, kKeyHeads);
    // Each key and value head serves 7 query heads in turn.
    constexpr int64_t group = kHeads / kKeyHeads;
    const auto repeated = [&](ggml_tensor* t) {
      auto* wide = ggml_reshape_4d(c, t, kHead, count, 1, kKeyHeads);
      auto* target = ggml_new_tensor_4d(c, GGML_TYPE_F32, kHead, count, group, kKeyHeads);
      return ggml_reshape_3d(c, ggml_cont(c, ggml_repeat(c, wide, target)), kHead, count, kHeads);
    };
    auto* attended = attend(c, query, repeated(key), repeated(value), mask);
    h = ggml_add(c, h, apply(c, layer.out, ggml_reshape_2d(c, attended, kWidth, count)));
    normed = ggml_mul(c, ggml_rms_norm(c, h, kEpsilon), layer.norm2);
    auto* gated = ggml_mul(c, ggml_silu(c, apply(c, layer.gate, normed)), apply(c, layer.up, normed));
    h = ggml_add(c, h, apply(c, layer.down, gated));
  }
  auto* output = g.output(ggml_mul(c, ggml_rms_norm(c, h, kEpsilon), m.norm));
  if (!device.allocate(g.graph)) throw std::runtime_error("Qwen2.5-VL text graph does not fit on the device");

  // The rotary dimensions are split between the three axes (16, 24 and 24 of the 64).
  const int64_t half = kHead / 2;
  std::vector<float> cosines(size_t(half * count)), sines(size_t(half * count)), causal(size_t(count * count));
  for (int64_t p = 0; p < count; ++p)
    for (int64_t i = 0; i < half; ++i) {
      const int axis = i < 16 ? 0 : i < 40 ? 1 : 2;
      const float angle = float(positions[size_t(axis)][size_t(p)]) / std::pow(1000000.0f, float(2 * i) / float(kHead));
      cosines[size_t(p * half + i)] = std::cos(angle);
      sines[size_t(p * half + i)] = std::sin(angle);
    }
  for (int64_t q = 0; q < count; ++q)
    for (int64_t k = q + 1; k < count; ++k) causal[size_t(q * count + k)] = -std::numeric_limits<float>::infinity();
  set(input, embedded.data());
  set(cosine, cosines.data());
  set(sine, sines.data());
  set(mask, causal.data());
  device.compute(g.graph);
  return get(output);
}

}  // namespace vc::media::edit
