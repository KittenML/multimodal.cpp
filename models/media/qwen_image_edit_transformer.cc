// The publisher's QwenImageTransformer2DModel with zero_cond_t: 60 blocks of two streams (text and pictures) with joint
// attention. The reference pictures' tokens take the modulation of timestep 0, the target's that of the current step.
//
// The modulations depend on the timesteps only, so they are computed once per schedule, block by block from the mapped
// file. Their weights (5.5 of the model's 20 billion) then never stay on the device.
#include "dit_ops.h"
#include "qwen_image_edit_parts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>

namespace vc::media::edit {
namespace {

constexpr int64_t kWidth = 3072, kHeadWidth = 128, kHeads = 24, kChannels = 64, kTextWidth = 3584, kMods = 6;
constexpr int kTime = 256;
constexpr float kEpsilon = 1e-6f, kTheta = 10000.0f;
constexpr std::array<int, 3> kAxes{16, 56, 56};
// The values are scaled down for the attention kernel and back. The kernel reads them in F16, and on NVIDIA it adds them
// up in F16 too: with many pictures those sums overflow (at 1/32, ten pictures gave a black picture). At 2^-14 they stay
// far inside the F16 range.
constexpr float kValueScale = 1.0f / 16384.0f;

// A weight the graph makes BF16 before it multiplies: a quantised one by the backend's kernel or by gathering its rows,
// an F16 one by converting it.
enum class Expand { no, cast, widen, kernel, gather };

struct Linear {
  ggml_tensor *weight = nullptr, *bias = nullptr;
  Expand expand = Expand::no;
};

struct Stream {
  Linear q, k, v, out, mlp_in, mlp_out;
  ggml_tensor *query_norm = nullptr, *key_norm = nullptr;
};

struct Block {
  Stream image, text;
};

std::vector<ggml_tensor*> tensors_of(const Block& block) {
  std::vector<ggml_tensor*> result;
  for (const auto* stream : {&block.image, &block.text}) {
    for (const auto* linear : {&stream->q, &stream->k, &stream->v, &stream->out, &stream->mlp_in, &stream->mlp_out})
      result.insert(result.end(), {linear->weight, linear->bias});
    result.insert(result.end(), {stream->query_norm, stream->key_norm});
  }
  return result;
}

// F16 matmuls take F16 inputs, and this model's activations are far past that range: those weights become BF16 too.
// The quantised matmuls of the CPU and of HIP and CUDA round their inputs to 8 bits, a block of values with one scale.
// This model has activations thousands of times larger than their neighbours, which would round those to nothing. So the
// weights are expanded to BF16 and the matmul runs on the inputs as they are, as the publisher's does: by NVIDIA's own
// kernel where there is one, else by gathering every row. Metal's matmul already reads the inputs as they are.
Expand expands(ggml_backend* backend, ggml_type type) {
  if (type == GGML_TYPE_F16) {
    Context context = dit::context(4);
    auto* weight = ggml_new_tensor_2d(context.get(), type, 256, 16);
    // Metal has no copy from F16 to BF16: it goes through FP32.
    return ggml_backend_supports_op(backend, ggml_cast(context.get(), weight, GGML_TYPE_BF16)) ? Expand::cast
                                                                                               : Expand::widen;
  }
  if (!ggml_is_quantized(type)) return Expand::no;
  Context context = dit::context(4);
  auto* weight = ggml_new_tensor_2d(context.get(), type, 256, 16);
  auto* probe = vc::media::dit_op(context.get(), "ggml_internal_dit_dequant", GGML_TYPE_BF16, {256, 16, 1}, {weight});
  if (ggml_backend_supports_op(backend, probe)) return Expand::kernel;
  auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  return registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL"
             ? Expand::no
             : Expand::gather;
}

ggml_tensor* weighted(ggml_context* c, ggml_tensor* weight, ggml_tensor* x, Expand how) {
  if (how == Expand::no) return ggml_mul_mat(c, weight, x);
  ggml_tensor* whole;
  if (how == Expand::cast) {
    whole = ggml_cast(c, weight, GGML_TYPE_BF16);
  } else if (how == Expand::widen) {
    whole = ggml_cast(c, ggml_cast(c, weight, GGML_TYPE_F32), GGML_TYPE_BF16);
  } else if (how == Expand::kernel) {
    whole = vc::media::dit_op(c, "ggml_internal_dit_dequant", GGML_TYPE_BF16, {weight->ne[0], weight->ne[1], 1}, {weight});
  } else {
    auto* rows = ggml_cast(c, ggml_arange(c, 0.0f, float(weight->ne[1]), 1.0f), GGML_TYPE_I32);
    whole = ggml_cast(c, ggml_get_rows(c, weight, rows), GGML_TYPE_BF16);
  }
  auto* product = ggml_mul_mat(c, whole, x);
  ggml_prec_set_acc(product, GGML_PREC_BF16);
  return product;
}

ggml_tensor* apply(ggml_context* c, const Linear& linear, ggml_tensor* x) {
  return ggml_add(c, weighted(c, linear.weight, x, linear.expand), linear.bias);
}

}  // namespace

struct Transformer::Pass {
  Graph g;
  std::vector<ggml_tensor*> image_mods, text_mods;  // [width, 6, 2] and [width, 6] per block
  ggml_tensor *latents, *text, *final_mod, *output;
  std::array<ggml_tensor*, 3> positions;
  std::array<std::vector<int32_t>, 3> position_values;
  int64_t image_tokens, target_tokens, text_tokens;
};

struct Transformer::Impl {
  Impl(const std::filesystem::path& file, ggml_backend* device)
      : head(file, device), tail(head, device) {
    const auto linear = [device](Weights& w, const std::string& name) {
      Linear result{w.at(name + ".weight"), w.at(name + ".bias")};
      result.expand = expands(device, result.weight->type);
      return result;
    };
    image_in = linear(head, "img_in");
    text_norm = head.at("txt_norm.weight");
    text_in = linear(head, "txt_in");
    time_in = linear(head, "time_text_embed.timestep_embedder.linear_1");
    time_out = linear(head, "time_text_embed.timestep_embedder.linear_2");
    norm_out = linear(head, "norm_out.linear");
    proj_out = linear(head, "proj_out");
    for (int i = 0; i < kBlocks; ++i) {
      const auto p = "transformer_blocks." + std::to_string(i) + '.';
      Block block;
      auto& image = block.image;
      image.q = linear(tail, p + "attn.to_q");
      image.k = linear(tail, p + "attn.to_k");
      image.v = linear(tail, p + "attn.to_v");
      image.out = linear(tail, p + "attn.to_out.0");
      image.mlp_in = linear(tail, p + "img_mlp.net.0.proj");
      image.mlp_out = linear(tail, p + "img_mlp.net.2");
      image.query_norm = tail.at(p + "attn.norm_q.weight");
      image.key_norm = tail.at(p + "attn.norm_k.weight");
      auto& text = block.text;
      text.q = linear(tail, p + "attn.add_q_proj");
      text.k = linear(tail, p + "attn.add_k_proj");
      text.v = linear(tail, p + "attn.add_v_proj");
      text.out = linear(tail, p + "attn.to_add_out");
      text.mlp_in = linear(tail, p + "txt_mlp.net.0.proj");
      text.mlp_out = linear(tail, p + "txt_mlp.net.2");
      text.query_norm = tail.at(p + "attn.norm_added_q.weight");
      text.key_norm = tail.at(p + "attn.norm_added_k.weight");
      blocks.push_back(block);
    }
  }

  Weights head, tail;  // tail: the blocks, which may wait in system memory
  Linear image_in, text_in, time_in, time_out, norm_out, proj_out;
  ggml_tensor* text_norm;
  std::vector<Block> blocks;
  std::unique_ptr<LentBlocks> lender;
  bool ready = false, head_ready = false;
  size_t budget = 0;

  // The current schedule and its modulations, [18432, steps + 1] per block, and the last layer's [6144, steps + 1].
  std::vector<float> sigmas;
  std::vector<std::vector<float>> image_mods, text_mods;
  std::vector<float> final_mods;

  size_t block_bytes() const {
    size_t bytes = 0;
    for (const auto& block : blocks)
      for (const auto* tensor : tensors_of(block)) bytes += ggml_nbytes(tensor);
    return bytes;
  }

  void load_head() {
    if (head_ready) return;
    head.load();
    head_ready = true;
  }

  void make_lender(ggml_backend* backend) {
    // In bit-reversed order, so that the blocks that leave first are spread over the graph and each has time to be copied
    // in while the blocks before it compute.
    std::vector<int> order;
    for (int reversed = 0; reversed < 64; ++reversed) {
      int i = 0;
      for (int bit = 0; bit < 6; ++bit) i |= (reversed >> bit & 1) << (5 - bit);
      if (i < kBlocks) order.push_back(i);
    }
    LentBlocks::Source source;
    for (const int i : order) source.tensors.push_back(tensors_of(blocks[size_t(i)]));
    source.release = [this] {
      for (const auto& block : blocks)
        for (auto* tensor : tensors_of(block)) tensor->buffer = nullptr, tensor->data = nullptr;
      tail.release();
    };
    source.load = [this, order](size_t i) { return tail.load_own(tensors_of(blocks[size_t(order[i])])); };
    lender = std::make_unique<LentBlocks>(backend, std::move(source));
  }
};

Transformer::Transformer(const std::filesystem::path& file, ggml_backend* backend)
    : impl_(std::make_unique<Impl>(file, backend)) {}
Transformer::~Transformer() = default;

size_t Transformer::bytes() const { return impl_->block_bytes(); }
bool Transformer::loaded() const { return impl_->ready; }

void Transformer::load(Device& device, size_t spare, bool lend, size_t budget) {
  auto& m = *impl_;
  m.load_head();
  if (m.ready) return;
  m.budget = budget;
  if (device.cpu()) {
    m.tail.map();  // on the file's own pages: no second copy of the weights in memory
    m.ready = true;
    return;
  }
  const size_t free = device.free();
  const size_t room = budget ? std::min(free, budget) : free;
  if (m.tail.load_together(room, spare)) {
    m.tail.unstage();
    m.ready = true;
    return;
  }
  if (!lend || !LentBlocks::supported(device.backend))
    throw std::runtime_error("the Qwen Image Edit transformer does not fit in the free GPU memory");
  std::fprintf(stderr, "note: Qwen Image Edit does not fit in the free GPU memory: part of it waits in system memory and "
                       "is copied in while it runs, which is slower\n");
  m.make_lender(device.backend);
  m.lender->hold(room > spare ? room - spare : 0, false);
  if (!m.lender->lent()) m.lender->lend();
  m.tail.unstage();
  m.ready = true;
}

void Transformer::unload() {
  auto& m = *impl_;
  m.lender.reset();
  for (const auto& block : m.blocks)
    for (auto* tensor : tensors_of(block)) tensor->buffer = nullptr, tensor->data = nullptr;
  m.tail.release();
  m.ready = false;
}

void Transformer::schedule(Device& device, std::span<const float> sigmas) {
  auto& m = *impl_;
  m.load_head();
  if (m.sigmas.size() == sigmas.size() && std::equal(sigmas.begin(), sigmas.end(), m.sigmas.begin())) return;
  m.sigmas.clear();
  const int64_t times = int64_t(sigmas.size()) + 1;  // the steps, then timestep 0 of the reference pictures

  std::vector<float> features(size_t(kTime * times));
  for (int64_t t = 0; t < times; ++t) {
    const float sigma = t < int64_t(sigmas.size()) ? sigmas[size_t(t)] : 0.0f;
    constexpr int half = kTime / 2;
    for (int channel = 0; channel < half; ++channel) {
      const float angle = sigma * 1000.0f * std::exp(-std::log(10000.0f) * float(channel) / float(half));
      features[size_t(t * kTime + channel)] = std::cos(angle);
      features[size_t(t * kTime + half + channel)] = std::sin(angle);
    }
  }
  std::vector<float> silu;
  {
    Graph g;
    auto* c = g.c();
    auto* input = g.input(GGML_TYPE_F32, kTime, times);
    auto* embedding = apply(c, m.time_out, ggml_silu(c, apply(c, m.time_in, input)));
    auto* activated = g.output(ggml_silu(c, embedding));
    auto* last = g.output(apply(c, m.norm_out, activated));
    if (!device.allocate(g)) throw std::runtime_error("Qwen Image Edit timestep graph does not fit on the device");
    set(input, features.data());
    device.compute(g.graph);
    silu = get(activated);
    m.final_mods = get(last);
  }

  // One block's two modulation matrices at a time, in a place of their own on the device.
  const auto& first = m.head.source("transformer_blocks.0.img_mod.1.weight");
  Context holder = dit::context(8);
  auto* weight = ggml_new_tensor_2d(holder.get(), first.type, first.shape[0], first.shape[1]);
  auto* bias = ggml_new_tensor_1d(holder.get(), GGML_TYPE_F32, first.shape[1]);
  Buffer buffer(ggml_backend_alloc_ctx_tensors(holder.get(), device.backend), &ggml_backend_buffer_free);
  if (!buffer) throw std::runtime_error("Qwen Image Edit modulation weights do not fit on the device");
  Graph g;
  auto* c = g.c();
  auto* input = g.input(GGML_TYPE_F32, kWidth, times);
  auto* result = g.output(ggml_add(c, weighted(c, weight, input, expands(device.backend, first.type)), bias));
  if (!device.allocate(g)) throw std::runtime_error("Qwen Image Edit modulation graph does not fit on the device");
  m.image_mods.assign(kBlocks, {});
  m.text_mods.assign(kBlocks, {});
  for (int i = 0; i < kBlocks; ++i) {
    for (const bool image : {true, false}) {
      const auto name = "transformer_blocks." + std::to_string(i) + (image ? ".img_mod.1." : ".txt_mod.1.");
      const auto& matrix = m.head.source(name + "weight");
      const auto& offset = m.head.source(name + "bias");
      if (matrix.type != weight->type || matrix.bytes != ggml_nbytes(weight) || offset.type != GGML_TYPE_F32 ||
          offset.bytes != ggml_nbytes(bias))
        throw std::runtime_error("unexpected Qwen Image Edit modulation weight: " + name);
      ggml_backend_tensor_set(weight, matrix.data, 0, matrix.bytes);
      ggml_backend_tensor_set(bias, offset.data, 0, offset.bytes);
      ggml_backend_synchronize(device.backend);
      set(input, silu.data());
      device.compute(g.graph);
      (image ? m.image_mods : m.text_mods)[size_t(i)] = get(result);
    }
  }
  m.sigmas.assign(sigmas.begin(), sigmas.end());
}

std::shared_ptr<Transformer::Pass> Transformer::build(Device& device, std::span<const Grid> grids, int text_tokens) {
  auto& m = *impl_;
  auto pass = std::make_shared<Pass>();
  auto& p = *pass;
  auto* c = p.g.c();
  p.text_tokens = text_tokens;
  p.target_tokens = int64_t(grids[0].rows) * grids[0].columns;
  p.image_tokens = 0;
  int text_start = 0;
  for (const auto& grid : grids) {
    p.image_tokens += int64_t(grid.rows) * grid.columns;
    text_start = std::max({text_start, grid.rows / 2, grid.columns / 2});
  }
  const int64_t tokens = p.text_tokens + p.image_tokens;

  // Positions of every token on the three rotary axes: the picture's index in the sequence, then rows and columns centred
  // on the picture's middle; the text counts on from past the widest picture.
  auto& at = p.position_values;
  for (int i = 0; i < text_tokens; ++i)
    for (auto& axis : at) axis.push_back(text_start + i);
  for (size_t k = 0; k < grids.size(); ++k)
    for (int row = 0; row < grids[k].rows; ++row)
      for (int column = 0; column < grids[k].columns; ++column) {
        at[0].push_back(int32_t(k));
        at[1].push_back(row - (grids[k].rows - grids[k].rows / 2));
        at[2].push_back(column - (grids[k].columns - grids[k].columns / 2));
      }
  for (auto*& positions : p.positions) positions = p.g.input(GGML_TYPE_I32, tokens);
  p.latents = p.g.input(GGML_TYPE_F32, kChannels, p.image_tokens);
  p.text = p.g.input(GGML_TYPE_F32, kTextWidth, text_tokens);
  p.final_mod = p.g.input(GGML_TYPE_F32, 2 * kWidth);

  const int64_t target = p.target_tokens, references = p.image_tokens - target;
  const auto first = [&](ggml_tensor* x, int64_t count) { return ggml_view_2d(c, x, x->ne[0], count, x->nb[1], 0); };
  const auto rest = [&](ggml_tensor* x, int64_t skip) {
    return ggml_view_2d(c, x, x->ne[0], x->ne[1] - skip, x->nb[1], skip * x->nb[1]);
  };
  // Chunk `chunk` of a modulation: shift, scale, gate of the attention, then of the feed-forward.
  const auto part = [&](ggml_tensor* table, int chunk, int column) {
    return ggml_view_1d(c, table, kWidth, size_t(column * kMods + chunk) * kWidth * ggml_element_size(table));
  };
  const auto modulate = [&](ggml_tensor* x, ggml_tensor* table, int shift, int column) {
    return ggml_add(c, ggml_mul(c, x, ggml_scale_bias(c, part(table, shift + 1, column), 1.0f, 1.0f)),
                    part(table, shift, column));
  };
  // The target's rows take column 0 (this step), the references' column 1 (timestep 0).
  const auto by_picture = [&](ggml_tensor* x, const std::function<ggml_tensor*(ggml_tensor*, int)>& op) {
    if (!references) return op(x, 0);
    auto* a = op(first(x, target), 0);
    auto* b = op(rest(x, target), 1);
    return ggml_concat(c, a, b, 1);
  };

  auto* image = apply(c, m.image_in, p.latents);
  auto* text = apply(c, m.text_in, ggml_mul(c, ggml_rms_norm(c, p.text, kEpsilon), m.text_norm));
  ggml_build_forward_expand(p.g.graph, image);
  ggml_build_forward_expand(p.g.graph, text);

  for (int i = 0; i < kBlocks; ++i) {
    const auto& block = m.blocks[size_t(i)];
    auto* image_mod = p.g.input(GGML_TYPE_F32, kWidth, kMods, 2);
    auto* text_mod = p.g.input(GGML_TYPE_F32, kWidth, kMods);
    p.image_mods.push_back(image_mod);
    p.text_mods.push_back(text_mod);

    auto* image_in = by_picture(ggml_norm(c, image, kEpsilon),
                                [&](ggml_tensor* x, int column) { return modulate(x, image_mod, 0, column); });
    auto* text_in = modulate(ggml_norm(c, text, kEpsilon), text_mod, 0, 0);

    // Q, K and V read the same input: a 16-bit matmul converts it on every call, so one cast serves all three.
    const auto cast_once = [&](const Linear& linear, ggml_tensor* x) {
      const auto type = linear.expand == Expand::no ? linear.weight->type : GGML_TYPE_BF16;
      return type == GGML_TYPE_BF16 ? ggml_cast(c, x, type) : x;
    };
    auto* text_x = cast_once(block.text.q, text_in);
    auto* image_x = cast_once(block.image.q, image_in);
    const auto heads = [&](const Linear& linear, ggml_tensor* x, int64_t count) {
      return ggml_reshape_3d(c, apply(c, linear, x), kHeadWidth, kHeads, count);
    };
    const auto normed = [&](const Linear& linear, ggml_tensor* norm, ggml_tensor* x, int64_t count) {
      return ggml_mul(c, ggml_rms_norm(c, heads(linear, x, count), kEpsilon), norm);
    };
    // Text tokens first, as the publisher joins them.
    const auto rotated = [&](ggml_tensor* h) {
      int offset = 0;
      for (size_t axis = 0; axis < kAxes.size(); offset += kAxes[axis++])
        h = ggml_rope_set_offset(ggml_rope_ext(c, h, p.positions[axis], nullptr, kAxes[axis], GGML_ROPE_TYPE_NORMAL, 0,
                                               kTheta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f),
                                 offset);
      return h;
    };
    auto* query = rotated(ggml_concat(c, normed(block.text.q, block.text.query_norm, text_x, text_tokens),
                                      normed(block.image.q, block.image.query_norm, image_x, p.image_tokens), 2));
    auto* key = rotated(ggml_concat(c, normed(block.text.k, block.text.key_norm, text_x, text_tokens),
                                    normed(block.image.k, block.image.key_norm, image_x, p.image_tokens), 2));
    auto* value = ggml_concat(c, heads(block.text.v, text_x, text_tokens), heads(block.image.v, image_x, p.image_tokens), 2);
    const auto by_head = [&](ggml_tensor* h) { return ggml_cont(c, ggml_permute(c, h, 0, 2, 1, 3)); };
    // Keys and values go to F16 in the same copy that brings each head together.
    const auto by_head_16 = [&](ggml_tensor* h) { return ggml_cast(c, ggml_permute(c, h, 0, 2, 1, 3), GGML_TYPE_F16); };
    auto* attended = ggml_flash_attn_ext(c, by_head(query), by_head_16(key), by_head_16(ggml_scale(c, value, kValueScale)),
                                         nullptr, 1.0f / std::sqrt(float(kHeadWidth)), 0.0f, 0.0f);
    if (!ggml_prec_set_acc(attended, GGML_PREC_F32)) throw std::runtime_error("GGML refused FP32 attention sums");
    attended = ggml_scale(c, ggml_reshape_2d(c, attended, kWidth, tokens), 1.0f / kValueScale);

    auto* text_out = apply(c, block.text.out, first(attended, text_tokens));
    auto* image_out = apply(c, block.image.out, rest(attended, text_tokens));
    image = ggml_add(c, image, by_picture(image_out, [&](ggml_tensor* x, int column) {
      return ggml_mul(c, x, part(image_mod, 2, column));
    }));
    text = ggml_add(c, text, ggml_mul(c, text_out, part(text_mod, 2, 0)));

    const auto feed = [&](const Stream& stream, ggml_tensor* x) {
      return apply(c, stream.mlp_out, ggml_gelu(c, apply(c, stream.mlp_in, x)));
    };
    auto* image_fed = feed(block.image, by_picture(ggml_norm(c, image, kEpsilon), [&](ggml_tensor* x, int column) {
      return modulate(x, image_mod, 3, column);
    }));
    image = ggml_add(c, image, by_picture(image_fed, [&](ggml_tensor* x, int column) {
      return ggml_mul(c, x, part(image_mod, 5, column));
    }));
    // In this order, a block's weights are all read before the next block's (lent_blocks.h). The last block's text is
    // not used.
    ggml_build_forward_expand(p.g.graph, image);
    if (i + 1 < kBlocks) {
      auto* text_fed = feed(block.text, modulate(ggml_norm(c, text, kEpsilon), text_mod, 3, 0));
      text = ggml_add(c, text, ggml_mul(c, text_fed, part(text_mod, 5, 0)));
      ggml_build_forward_expand(p.g.graph, text);
    }
  }

  auto* kept = first(image, target);
  auto* scale = ggml_view_1d(c, p.final_mod, kWidth, 0);
  auto* shift = ggml_view_1d(c, p.final_mod, kWidth, kWidth * ggml_element_size(p.final_mod));
  auto* normalised = ggml_add(c, ggml_mul(c, ggml_norm(c, kept, kEpsilon), ggml_scale_bias(c, scale, 1.0f, 1.0f)), shift);
  p.output = p.g.output(apply(c, m.proj_out, normalised));
  (void)device;
  return pass;
}

std::vector<float> Transformer::run(Device& device, Pass& p, int step, const std::vector<float>& latents,
                                    const std::vector<float>& text, const std::function<void()>& check_cancel) {
  auto& m = *impl_;
  if (check_cancel) check_cancel();
  const auto times = int64_t(m.sigmas.size()) + 1;
  // The lent blocks' places, then graph memory: the kernels' scratch must fit beside the places. When the card is full,
  // more blocks leave it.
  for (;;) {
    if ((!m.lender || m.lender->reserve_places()) && device.allocate(p.g)) break;
    if (!m.lender) {
      if (device.cpu() || !LentBlocks::supported(device.backend))
        throw std::runtime_error("the Qwen Image Edit request does not fit on the device");
      device.release_memory();
      m.make_lender(device.backend);
    }
    if (!m.lender->lend()) throw std::runtime_error("the Qwen Image Edit request does not fit on the device");
  }
  for (size_t axis = 0; axis < p.positions.size(); ++axis) set(p.positions[axis], p.position_values[axis].data());
  set(p.latents, latents.data());
  set(p.text, text.data());
  set(p.final_mod, m.final_mods.data() + size_t(step) * 2 * kWidth);
  const size_t chunk = size_t(kMods * kWidth);
  for (int i = 0; i < kBlocks; ++i) {
    const auto& image = m.image_mods[size_t(i)];
    ggml_backend_tensor_set(p.image_mods[size_t(i)], image.data() + size_t(step) * chunk, 0, chunk * sizeof(float));
    ggml_backend_tensor_set(p.image_mods[size_t(i)], image.data() + size_t(times - 1) * chunk, chunk * sizeof(float),
                            chunk * sizeof(float));
    set(p.text_mods[size_t(i)], m.text_mods[size_t(i)].data() + size_t(step) * chunk);
  }
  if (m.lender && m.lender->lent()) {
    if (!m.lender->compute(p.g.graph)) throw std::runtime_error("Qwen Image Edit graph execution failed");
    device.scratch.ran(p.g.graph);
  } else {
    device.compute(p.g.graph);
  }
  return get(p.output);
}

}  // namespace vc::media::edit
