// Wan2.1 and Wan2.2 A14B text to video: the transformer and the pipeline around it (Diffusers WanPipeline is the
// reference).
#include "wan.h"

#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#include "ggml_cpu_backend.h"
#include "graph_cancellation.h"
#include "wan_parts.h"

#include "../../tools/edge_wan_unipc.hpp"
#include "vc/portable_random.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>

namespace vc::media {
namespace {

constexpr int kHead = 128, kPatch = 64, kText = 4096, kContext = 512, kFrequency = 256, kChannels = 16;
constexpr float kEpsilon = 1e-6f;
constexpr double kTheta = 10000;
const std::string kRoot = "model.diffusion_model.";

struct Linear {
  ggml_tensor *weight, *bias;
};

struct Attention {
  Linear q, k, v, o;
  ggml_tensor *norm_q, *norm_k;
};

struct Block {
  ggml_tensor* modulation;
  Attention self, cross;
  Linear norm;  // the affine layer norm before cross attention
  Linear ffn_in, ffn_out;
};

// The publisher rotates adjacent channels (2p, 2p+1) of every head. This order puts the first of each pair into the
// head's first half and the second into the other. Query and key rows both move, so the attention is unchanged.
int64_t publisher_channel(int64_t channel) {
  const int64_t head = channel / kHead, at = channel % kHead;
  return head * kHead + (at < kHead / 2 ? 2 * at : 2 * (at - kHead / 2) + 1);
}

struct Dit {
  wan::Weights weights;
  Linear patch, text_in, text_out, time_in, time_out, projection, head;
  ggml_tensor* head_modulation;
  std::vector<Block> blocks;
  int64_t width = 0, heads = 0;

  Dit(const std::filesystem::path& file, ggml_backend* backend) : weights(file, backend) {
    if (!weights.contains(kRoot + "blocks.0.self_attn.q.weight"))
      throw std::runtime_error("not a Wan transformer: " + file.string());
    width = weights.source(kRoot + "blocks.0.self_attn.q.weight").shape[0];
    heads = width / kHead;
    const auto& embedding = weights.source(kRoot + "patch_embedding.weight");
    if (width % kHead || embedding.bytes != ggml_row_size(embedding.type, kPatch) * size_t(width))
      throw std::runtime_error("unsupported Wan transformer (only text to video with 16 latent channels)");
    patch = {weights.at(kRoot + "patch_embedding.weight", {kPatch, width}), weights.at(kRoot + "patch_embedding.bias")};
    text_in = linear("text_embedding.0");
    text_out = linear("text_embedding.2");
    time_in = linear("time_embedding.0");
    time_out = linear("time_embedding.2");
    projection = linear("time_projection.1");
    head = linear("head.head");
    head_modulation = weights.at(kRoot + "head.modulation", {width, 2});
    for (int i = 0; weights.contains(kRoot + "blocks." + std::to_string(i) + ".modulation"); ++i) {
      const auto name = "blocks." + std::to_string(i) + ".";
      weights.block(i);
      Block block;
      block.modulation = weights.at(kRoot + name + "modulation", {width, 6});
      block.self = {rotated(name + "self_attn.q"), rotated(name + "self_attn.k"), linear(name + "self_attn.v"),
                    linear(name + "self_attn.o"), reordered(name + "self_attn.norm_q.weight", false),
                    reordered(name + "self_attn.norm_k.weight", false)};
      block.cross = {linear(name + "cross_attn.q"), linear(name + "cross_attn.k"), linear(name + "cross_attn.v"),
                     linear(name + "cross_attn.o"), weights.at(kRoot + name + "cross_attn.norm_q.weight"),
                     weights.at(kRoot + name + "cross_attn.norm_k.weight")};
      block.norm = linear(name + "norm3");
      block.ffn_in = linear(name + "ffn.0");
      block.ffn_out = linear(name + "ffn.2");
      blocks.push_back(block);
    }
    weights.block(-1);
  }

  Linear linear(const std::string& name) {
    return {weights.at(kRoot + name + ".weight"), weights.at(kRoot + name + ".bias")};
  }

  // A matrix whose rows, or a vector whose values, are put in the order of publisher_channel.
  ggml_tensor* reordered(const std::string& name, bool matrix) {
    const auto& source = weights.source(kRoot + name);
    const size_t row = matrix ? ggml_row_size(source.type, source.shape[0]) : ggml_type_size(source.type);
    const int64_t rows = matrix ? source.shape[1] : source.shape[0];
    if (rows != width || source.bytes != row * size_t(rows)) throw std::runtime_error("Wan weight has the wrong size: " + name);
    std::vector<int64_t> shape(source.shape.begin(), source.shape.begin() + source.dimensions);
    return weights.made(kRoot + name, shape, [row, rows](const MiniMaxH3Weight& from, uint8_t* to) {
      for (int64_t i = 0; i < rows; ++i) std::memcpy(to + size_t(i) * row, from.data + size_t(publisher_channel(i)) * row, row);
    });
  }

  Linear rotated(const std::string& name) { return {reordered(name + ".weight", true), reordered(name + ".bias", false)}; }
};

// GGML's CUDA and ROCm flash attention rounds FP32 keys and values to FP16.
bool attention_rounds_keys(ggml_backend* backend) {
  const std::string_view name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
  return name == "CUDA" || name == "ROCm";
}

size_t denoise_graph_capacity(const Dit& dit, int64_t tokens, CpuGemm cpu, bool fused, bool rounds_keys) {
  if (cpu != CpuGemm::none || fused || !rounds_keys) return wan::kGraph;
  const uint64_t exact_blocks = std::count_if(dit.blocks.begin(), dit.blocks.end(), [](const Block& block) {
    return block.self.v.weight->type == GGML_TYPE_F32;
  });
  if (!exact_blocks) return wan::kGraph;

  // The ordinary graph uses up to 31 fixed and 98 per-block tensors, outside the split attention bodies.
  // Each split attention adds one scale, four tensors per part, and parts - 1 concat tensors.
  constexpr uint64_t fixed = 64, per_block = 128, per_part = 5;
  constexpr uint64_t limit = std::numeric_limits<int>::max();
  if (dit.blocks.size() > (limit - fixed) / per_block) throw std::overflow_error("Wan graph has too many tensors");
  const uint64_t base = fixed + per_block * dit.blocks.size();
  const auto parts = [&](int64_t keys) { return 1 + uint64_t(tokens - 1) / float32_attention_chunk(keys, dit.heads); };
  const uint64_t split_parts = parts(tokens) + parts(kContext);
  if (split_parts > (limit - base) / (per_part * exact_blocks))
    throw std::overflow_error("Wan graph has too many tensors");
  return std::max(wan::kGraph, size_t(base + per_part * exact_blocks * split_parts));
}

// The graph of one transformer call: patches [64, tokens] and the prompt's states in, the velocity [64, tokens] out.
// With two prompts (both sides of classifier-free guidance) it runs each block for the one and then for the other, so that
// weights read from the model file are read once for the pair.
// fused: CUDA's fused kernels (dit_ops.h) with 16-bit activations; then `cosine` holds cos and sin, [128, tokens].
struct Denoise {
  const bool rounds_keys;
  wan::Graph g;
  ggml_tensor *patches, *frequency, *cosine, *sine = nullptr;
  std::array<ggml_tensor*, 2> context{}, result{};  // the second ones only with two prompts
  ggml_context* c = g.context.get();
  CpuGemm cpu = CpuGemm::none;
  ggml_backend* device;
  // The fused blocks' activations: F16 for F16 weights, else BF16, as the publisher's pipeline at that precision.
  ggml_type act = GGML_TYPE_BF16;

  Denoise(const Dit& dit, int64_t tokens, CpuGemm kernel, bool fused, ggml_backend* backend, int prompts = 1)
      : rounds_keys(attention_rounds_keys(backend)),
        g(denoise_graph_capacity(dit, tokens, kernel, fused, rounds_keys)),
        cpu(kernel), device(backend) {
    if (dit.blocks.front().self.q.weight->type == GGML_TYPE_F16) act = GGML_TYPE_F16;
    patches = wan::input(c, GGML_TYPE_F32, kPatch, tokens);
    for (int p = 0; p < prompts; ++p) context[p] = wan::input(c, GGML_TYPE_F32, kText, kContext);
    frequency = wan::input(c, GGML_TYPE_F32, kFrequency);
    cosine = wan::input(c, GGML_TYPE_F32, fused ? kHead : kHead / 2, fused ? tokens : 1, fused ? 1 : tokens);
    if (!fused) sine = wan::input(c, GGML_TYPE_F32, kHead / 2, 1, tokens);

    std::array<ggml_tensor*, 2> text{}, x{};
    for (int p = 0; p < prompts; ++p) text[p] = linear(dit.text_out, ggml_gelu(c, linear(dit.text_in, context[p])));
    auto* time = linear(dit.time_out, ggml_silu(c, linear(dit.time_in, frequency)));
    auto* six = ggml_reshape_2d(c, linear(dit.projection, ggml_silu(c, time)), dit.width, 6);
    auto* first = linear(dit.patch, patches);
    if (fused) {
      for (int p = 0; p < prompts; ++p) text[p] = ggml_cast(c, text[p], act);
      first = ggml_cast(c, first, act);
    }
    for (int p = 0; p < prompts; ++p) x[p] = first;
    for (const auto& block : dit.blocks)
      for (int p = 0; p < prompts; ++p) {
        x[p] = fused ? run_fused(dit, block, x[p], text[p], six) : run(dit, block, x[p], text[p], six);
        if (prompts > 1) ggml_build_forward_expand(g.graph, x[p]);  // this block for both before the next block
      }
    auto* e = ggml_add(c, dit.head_modulation, ggml_reshape_2d(c, time, dit.width, 1));
    for (int p = 0; p < prompts; ++p) {
      auto* out = fused ? ggml_cast(c, x[p], GGML_TYPE_F32) : x[p];
      result[p] = linear(dit.head, modulated(out, part(e, 0), part(e, 1)));
      ggml_set_output(result[p]);
      ggml_build_forward_expand(g.graph, result[p]);
    }
  }

  ggml_tensor* linear(const Linear& layer, ggml_tensor* x) { return ggml_add(c, ggml_mul_mat(c, layer.weight, x), layer.bias); }

  ggml_tensor* part(ggml_tensor* rows, int i) { return ggml_view_1d(c, rows, rows->ne[0], i * rows->nb[1]); }

  // Layer norm without its own weights, then this step's scale and shift.
  ggml_tensor* modulated(ggml_tensor* x, ggml_tensor* shift, ggml_tensor* scale) {
    auto* normed = ggml_norm(c, x, kEpsilon);
    return ggml_add(c, ggml_add(c, normed, ggml_mul(c, normed, scale)), shift);
  }

  ggml_tensor* rms(ggml_tensor* x, ggml_tensor* weight) { return ggml_mul(c, ggml_rms_norm(c, x, kEpsilon), weight); }

  // Projection rows [width, tokens] as [head, heads, tokens].
  ggml_tensor* split(const Dit& dit, ggml_tensor* x) { return ggml_reshape_3d(c, x, kHead, dit.heads, x->ne[1]); }

  ggml_tensor* rotate(ggml_tensor* x) {
    const auto half = [&](int i) {
      return ggml_view_3d(c, x, kHead / 2, x->ne[1], x->ne[2], x->nb[1], x->nb[2], i * kHead / 2 * x->nb[0]);
    };
    auto *low = half(0), *high = half(1);
    auto* first = ggml_sub(c, ggml_mul(c, low, cosine), ggml_mul(c, high, sine));
    auto* second = ggml_add(c, ggml_mul(c, high, cosine), ggml_mul(c, low, sine));
    return ggml_concat(c, first, second, 0);
  }

  // query, key, value [head, heads, tokens] -> [width, queries]. exact keeps FP32 keys and values.
  ggml_tensor* attend(ggml_tensor* query, ggml_tensor* key, ggml_tensor* value, bool exact) {
    const int64_t width = query->ne[0] * query->ne[1], queries = query->ne[2];
    if (cpu != CpuGemm::none) return cpu_attention(c, cpu, query, key, value, nullptr, nullptr, nullptr);
    const auto by_head = [&](ggml_tensor* t, ggml_type type) {  // [head, tokens, heads]
      return ggml_cont(c, ggml_permute(c, type == t->type ? t : ggml_cast(c, t, type), 0, 2, 1, 3));
    };
    if (exact && rounds_keys) {
      auto* out = float32_attention(c, by_head(query, GGML_TYPE_F32), by_head(key, GGML_TYPE_F32),
                                    ggml_cont(c, ggml_permute(c, value, 1, 2, 0, 3)));  // [head, queries, heads]
      return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), width, queries);
    }
    const auto kv = exact ? GGML_TYPE_F32 : GGML_TYPE_F16;
    auto* out = ggml_flash_attn_ext(c, by_head(query, GGML_TYPE_F32), by_head(key, kv), by_head(value, kv), nullptr,
                                    1.0f / std::sqrt(float(kHead)), 0.0f, 0.0f);
    if (!exact)
      sum_attention_in_float32(device, out);  // 81 frames at 832x480 are 32,760 tokens
    else if (!ggml_prec_set_acc(out, GGML_PREC_F32))  // FP32 sums
      throw std::runtime_error("GGML refused FP32 attention");
    return ggml_reshape_2d(c, out, width, queries);
  }

  ggml_tensor* run(const Dit& dit, const Block& block, ggml_tensor* x, ggml_tensor* text, ggml_tensor* six) {
    auto* e = ggml_add(c, block.modulation, six);  // shift, scale, gate for self attention, then for the feed forward
    const bool exact = block.self.v.weight->type == GGML_TYPE_F32;

    auto* input = modulated(x, part(e, 0), part(e, 1));
    auto* q = rotate(split(dit, rms(linear(block.self.q, input), block.self.norm_q)));
    auto* k = rotate(split(dit, rms(linear(block.self.k, input), block.self.norm_k)));
    auto* attended = attend(q, k, split(dit, linear(block.self.v, input)), exact);
    x = ggml_add(c, x, ggml_mul(c, linear(block.self.o, attended), part(e, 2)));

    input = ggml_add(c, ggml_mul(c, ggml_norm(c, x, kEpsilon), block.norm.weight), block.norm.bias);
    q = split(dit, rms(linear(block.cross.q, input), block.cross.norm_q));
    k = split(dit, rms(linear(block.cross.k, text), block.cross.norm_k));
    attended = attend(q, k, split(dit, linear(block.cross.v, text)), exact);
    x = ggml_add(c, x, linear(block.cross.o, attended));

    input = modulated(x, part(e, 3), part(e, 4));
    auto* forward = linear(block.ffn_out, ggml_gelu(c, linear(block.ffn_in, input)));
    return ggml_add(c, x, ggml_mul(c, forward, part(e, 5)));
  }

  // The same block with 16-bit values between the matmuls and one kernel for each run of
  // element-wise work, so a [width, tokens] tensor crosses GPU memory once per step and not once per ggml op.
  ggml_tensor* run_fused(const Dit& dit, const Block& block, ggml_tensor* x, ggml_tensor* text, ggml_tensor* six) {
    auto* e = ggml_add(c, block.modulation, six);
    const int64_t tokens = x->ne[1];
    const auto modnorm = [&](ggml_tensor* value, ggml_tensor* gain, ggml_tensor* shift) {  // no shift: RMSNorm
      std::vector<ggml_tensor*> in{value, gain};
      if (shift) in = {value, shift, gain};
      return dit_op(c, "ggml_internal_dit_modnorm", act, {value->ne[0], value->ne[1], 1}, in,
                    {dit_bits(kEpsilon)});
    };
    const auto one_plus = [&](int i) { return ggml_scale_bias(c, part(e, i), 1.0f, 1.0f); };
    const auto project = [&](const Linear& layer, ggml_tensor* value) {
      auto* out = layer.weight->type == act
                      ? typed_mul_mat(c, layer.weight, value, act)
                      : ggml_cast(c, ggml_mul_mat(c, layer.weight, ggml_cast(c, value, GGML_TYPE_F32)), act);
      return ggml_add(c, out, layer.bias);
    };
    const auto heads = [&](ggml_tensor* rows) {  // [kHead, heads, tokens]
      return ggml_view_3d(c, rows, kHead, dit.heads, rows->ne[1], kHead * rows->nb[0], rows->nb[1], 0);
    };
    // [width, tokens] -> RMSNorm over the width, then F16 [kHead, tokens, heads], rotated when there is a table.
    const auto normed = [&](ggml_tensor* rows, ggml_tensor* weight, ggml_tensor* table) {
      std::vector<ggml_tensor*> in{heads(modnorm(rows, weight, nullptr))};
      if (table) in.push_back(table);
      return dit_op(c, "ggml_internal_dit_qk", GGML_TYPE_F16, {kHead, rows->ne[1], dit.heads}, in,
                    {dit_bits(kEpsilon), 0, 1, 0});
    };
    const auto attention = [&](ggml_tensor* query, ggml_tensor* key, ggml_tensor* value) {
      return dit_op(c, "ggml_internal_dit_attn", act, {dit.width, tokens, 1}, {query, key, heads(value)},
                    {dit_bits(1.0f / std::sqrt(float(kHead))), 0, 0});
    };
    const auto residual = [&](ggml_tensor* value, std::vector<ggml_tensor*> terms) {  // x + term, or x + gate * term
      terms.insert(terms.begin(), value);
      return dit_op(c, "ggml_internal_dit_residual", act, {value->ne[0], value->ne[1], 1}, terms);
    };

    auto* input = modnorm(x, one_plus(1), part(e, 0));
    auto* attended = attention(normed(project(block.self.q, input), block.self.norm_q, cosine),
                               normed(project(block.self.k, input), block.self.norm_k, cosine),
                               project(block.self.v, input));
    x = residual(x, {part(e, 2), project(block.self.o, attended)});

    input = modnorm(x, block.norm.weight, block.norm.bias);
    attended = attention(normed(project(block.cross.q, input), block.cross.norm_q, nullptr),
                         normed(project(block.cross.k, text), block.cross.norm_k, nullptr),
                         project(block.cross.v, text));
    x = residual(x, {project(block.cross.o, attended)});

    input = modnorm(x, one_plus(4), part(e, 3));
    // FP32 out of the first matmul: CUDA then adds the bias and the GELU in the product's own last kernel.
    if (block.ffn_in.weight->type != GGML_TYPE_BF16) input = ggml_cast(c, input, GGML_TYPE_F32);
    auto* hidden = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, block.ffn_in.weight, input), block.ffn_in.bias));
    return residual(x, {part(e, 5), project(block.ffn_out, ggml_cast(c, hidden, act))});
  }
};

// cos and sin, [64, 1, tokens] each, of the publisher's angles: of a head's 64 channel pairs, 22 turn with the frame,
// 21 with the row and 21 with the column.
std::pair<std::vector<float>, std::vector<float>> angles(int64_t frames, int64_t rows, int64_t columns) {
  std::vector<float> cosine(size_t(frames * rows * columns * kHead / 2)), sine(cosine.size());
  size_t i = 0;
  for (int64_t t = 0; t < frames; ++t)
    for (int64_t y = 0; y < rows; ++y)
      for (int64_t x = 0; x < columns; ++x)
        for (const auto& [position, size] : {std::pair{t, 44}, std::pair{y, 42}, std::pair{x, 42}})
          for (int k = 0; k < size; k += 2, ++i) {
            const double angle = double(position) / std::pow(kTheta, double(k) / size);
            cosine[i] = float(std::cos(angle)), sine[i] = float(std::sin(angle));
          }
  return {std::move(cosine), std::move(sine)};
}

// The publisher's embedding of a time step, cos then sin.
std::vector<float> sinusoid(float time) {
  std::vector<float> result(kFrequency);
  for (int i = 0; i < kFrequency / 2; ++i) {
    const float angle = time * std::exp(-std::log(10000.0f) * float(i) / (kFrequency / 2));
    result[i] = std::cos(angle), result[kFrequency / 2 + i] = std::sin(angle);
  }
  return result;
}

// One transformer with its weights.
struct Expert {
  Dit dit;
  wan::Part part;
  Expert(const std::filesystem::path& file, ggml_backend* backend, wan::Streaming streaming)
      : dit(file, backend), part(dit.weights, backend, streaming) {}
};

}  // namespace

struct Wan::Impl {
  ggml_backend* backend;
  bool staged;
  GpuScratch scratch;
  Umt5 text;
  Expert high;  // the only transformer of Wan2.1
  std::unique_ptr<Expert> low;
  WanVae vae;
  CpuGemm cpu = CpuGemm::none;
  bool fused = false;

  Impl(const std::filesystem::path& transformer, const std::filesystem::path& low_noise,
       const std::filesystem::path& text_encoder, const std::filesystem::path& tokenizer,
       const std::filesystem::path& vae_file, ggml_backend* device, bool stage, wan::Streaming streaming)
      : backend(device), staged(stage), scratch(device), text(text_encoder, tokenizer, device, streaming),
        high(transformer, device, streaming), vae(vae_file, device) {
    if (!low_noise.empty()) {
      low = std::make_unique<Expert>(low_noise, device, streaming);
      if (low->dit.width != high.dit.width || low->dit.blocks.size() != high.dit.blocks.size())
        throw std::runtime_error("the two Wan transformers differ in size");
    }
    if (is_cpu_backend(device)) cpu = cpu_gemm_kernel();
    // FP32 weights keep FP32 activations. MM_WAN_PLAIN measures the graph without the fused kernels.
    fused = std::getenv("MM_WAN_PLAIN") == nullptr && dit_compute_capability(device) >= 800 &&
            high.dit.blocks.front().self.q.weight->type != GGML_TYPE_F32;
    if (!staged) {
      text.load(), high.part.load(), vae.load();
      if (low) low->part.load();
    }
  }

  // Staged: nothing stays on the device between requests, also after one that failed or was cancelled.
  void unload() {
    text.unload(), high.part.unload(), vae.unload();
    if (low) low->part.unload();
  }
};

Wan::Wan(const std::filesystem::path& transformer, const std::filesystem::path& low_noise,
         const std::filesystem::path& text_encoder, const std::filesystem::path& tokenizer,
         const std::filesystem::path& vae, ggml_backend* backend, bool staged, bool stream, size_t stream_budget)
    : impl_(std::make_unique<Impl>(transformer, low_noise, text_encoder, tokenizer.empty() ? text_encoder : tokenizer,
                                   vae, backend, staged, wan::Streaming{stream, stream_budget})) {}
Wan::~Wan() = default;

WanOutput Wan::generate(const WanRequest& request, const std::function<void()>& cancel,
                        const std::function<void(int)>& progress, bool keep_pixels) try {
  if (request.width < 16 || request.height < 16 || request.width % 16 || request.height % 16)
    throw std::invalid_argument("Wan width and height must be multiples of 16");
  if (request.frames < 1 || (request.frames - 1) % 4) throw std::invalid_argument("Wan frames must be 4n + 1");
  if (request.steps < 1) throw std::invalid_argument("Wan needs at least one step");
  auto& impl = *impl_;
  const int64_t width = request.width / 8, height = request.height / 8, frames = (request.frames - 1) / 4 + 1;
  const int64_t rows = height / 2, columns = width / 2, tokens = frames * rows * columns, cells = width * height;
  const size_t samples = size_t(cells * frames * kChannels);
  if (!request.noise.empty() && request.noise.size() != samples)
    throw std::invalid_argument("Wan noise has the wrong size");
  const auto check = [&] {
    if (cancel) cancel();
  };
  const GraphCancellation cancel_graphs({impl.backend}, cancel);

  const bool guided = request.guidance_scale > 1 || (impl.low && request.guidance_scale_2 > 1);
  if (impl.staged) impl.unload();
  std::vector<std::vector<float>> contexts;
  if (impl.staged) impl.text.load();
  for (const auto* prompt : {&request.prompt, &request.negative_prompt}) {
    check();
    // Padded to 512 with zeros after the encoder: the transformer attends to all of them.
    auto states = impl.text.encode(impl.text.tokenize(*prompt), impl.scratch);
    states.resize(size_t(kText) * kContext, 0.0f);
    contexts.push_back(std::move(states));
    if (!guided) break;
  }
  if (impl.staged) impl.text.unload();

  std::vector<float> latent = request.noise;
  if (latent.empty()) {
    std::seed_seq sequence{uint32_t(request.seed), uint32_t(request.seed >> 32)};
    std::mt19937 random(sequence);
    vc::NormalDistribution gaussian;
    latent.resize(samples);
    for (auto& value : latent) value = gaussian(random);
  }

  // Which latent value the patch vector's entry (channel, dy, dx) of token (t, y, x) is.
  const auto at = [&](int64_t channel, int64_t t, int64_t y, int64_t x, int dy, int dx) {
    return size_t(((channel * frames + t) * height + 2 * y + dy) * width + 2 * x + dx);
  };
  int high_noise_steps = 0;
  {
    check();
    const auto sigmas = flow_unipc_sigmas(request.steps, request.flow_shift);
    FlowUniPc solver(sigmas);
    auto [cosine, sine] = angles(frames, rows, columns);
    if (impl.fused) {  // cos then sin, token by token
      std::vector<float> table(cosine.size() * 2);
      for (size_t t = 0; t < size_t(tokens); ++t) {
        std::copy_n(&cosine[t * kHead / 2], kHead / 2, &table[t * kHead]);
        std::copy_n(&sine[t * kHead / 2], kHead / 2, &table[t * kHead + kHead / 2]);
      }
      cosine = std::move(table);
    }
    std::vector<float> patches(size_t(tokens) * kPatch), velocity(samples), denoised(samples);
    Expert* expert = nullptr;
    std::unique_ptr<Denoise> model;
    int prompts = 1;
    for (int step = 0; step < request.steps; ++step) {
      for (int64_t t = 0, token = 0; t < frames; ++t)
        for (int64_t y = 0; y < rows; ++y)
          for (int64_t x = 0; x < columns; ++x, ++token)
            for (int channel = 0, i = 0; channel < kChannels; ++channel)
              for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx, ++i) patches[size_t(token * kPatch + i)] = latent[at(channel, t, y, x, dy, dx)];
      // The publisher hands the transformer the time step as a whole number.
      const double s = 1.0 - step * (1.0 - 1.0 / 1000) / request.steps;
      double sigma = request.flow_shift * s / (1 + (request.flow_shift - 1.0) * s);
      if (std::fabs(sigma - 1) < 1e-6) sigma -= 1e-6;
      const int64_t time = int64_t(sigma * 1000);
      const auto frequency = sinusoid(float(time));
      const bool high = !impl.low || double(time) >= double(request.boundary) * 1000;
      Expert& next = high ? impl.high : *impl.low;
      const float guidance = high ? request.guidance_scale : request.guidance_scale_2;
      high_noise_steps += high;
      if (&next != expert) {  // the time step only falls, so a request changes over once
        model.reset();
        // The blocks it lent would still hold their places on the card.
        if (expert && (impl.staged || expert->part.lent())) expert->part.unload();
        expert = &next;
        // Weights read from the file: both prompts in one graph, which reads them once.
        prompts = guidance > 1 && contexts.size() > 1 && expert->part.reads_file() ? 2 : 1;
        model = std::make_unique<Denoise>(expert->dit, tokens, impl.cpu, impl.fused, impl.backend, prompts);
        expert->part.prepare(model->g, impl.scratch);
      }
      std::vector<float> outputs[2];
      for (size_t i = 0; i < (guidance > 1 ? contexts.size() : 1); i += size_t(prompts)) {
        check();
        // All inputs before every run: the allocator reuses an input's memory once its last reader has run.
        wan::set(model->patches, patches.data());
        wan::set(model->frequency, frequency.data());
        wan::set(model->cosine, cosine.data());
        if (model->sine) wan::set(model->sine, sine.data());
        for (int p = 0; p < prompts; ++p) wan::set(model->context[p], contexts[i + size_t(p)].data());
        expert->part.compute(model->g, impl.scratch);
        for (int p = 0; p < prompts; ++p) outputs[i + size_t(p)] = wan::get(model->result[p]);
      }
      for (int64_t t = 0, token = 0; t < frames; ++t)
        for (int64_t y = 0; y < rows; ++y)
          for (int64_t x = 0; x < columns; ++x, ++token)
            for (int dy = 0, i = 0; dy < 2; ++dy)
              for (int dx = 0; dx < 2; ++dx)
                for (int channel = 0; channel < kChannels; ++channel, ++i) {
                  const size_t from = size_t(token * kPatch + i);
                  const float v = guidance > 1 ? outputs[1][from] + guidance * (outputs[0][from] - outputs[1][from])
                                               : outputs[0][from];
                  velocity[at(channel, t, y, x, dy, dx)] = v;
                }
      if (request.euler) {
        const float change = sigmas[step + 1] - sigmas[step];
        for (size_t i = 0; i < samples; ++i) latent[i] += change * velocity[i];
      } else {
        for (size_t i = 0; i < samples; ++i) denoised[i] = latent[i] - sigmas[step] * velocity[i];
        solver.step(latent.data(), denoised.data(), samples);
      }
      if (progress) progress(step + 1);
    }
    model.reset();
    if (impl.staged && expert) expert->part.unload();
  }

  check();
  if (impl.staged) impl.vae.load();
  auto pixels = impl.vae.decode(latent, width, height, frames, impl.scratch, check);
  if (impl.staged) impl.vae.unload();

  WanOutput output{request.width, request.height, request.frames, request.steps, high_noise_steps, {}, std::move(latent), {}};
  const size_t plane = size_t(request.width) * size_t(request.height);
  output.rgb.resize(plane * 3 * size_t(request.frames));
  for (size_t f = 0; f < size_t(request.frames); ++f)
    for (size_t channel = 0; channel < 3; ++channel) {
      const float* from = &pixels[(f * 3 + channel) * plane];
      for (size_t p = 0; p < plane; ++p)  // truncated, as the publisher's video export does
        output.rgb[(f * plane + p) * 3 + channel] = uint8_t(std::clamp(from[p] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
    }
  if (keep_pixels) output.pixels = std::move(pixels);
  return output;
} catch (...) {
  // The request's graphs and upload temporaries have already unwound.
  if (impl_->staged) impl_->unload();
  if (cancel) cancel();  // a graph stopped by the cancellation reports the cancellation, not a compute fault
  throw;
}

}  // namespace vc::media
