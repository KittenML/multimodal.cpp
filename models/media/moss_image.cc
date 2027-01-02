// MOSS-Image text to image, following the publisher's pipeline_moss_image.py and Transformers' Qwen3.5 text model.
// tools/convert_moss_image_gguf.py writes the weight files: the publisher's names, matrices as published, vectors as
// FP32, the encoder's layer-norm scales as the 1 + weight its code multiplies by, and the causal convolution's four taps
// as rows.
#include "moss_image.h"

#include "dit_ops.h"
#include "flux_image_3_vae.h"
#include "ggml_cpu_backend.h"
#include "graph_cancellation.h"
#include "qwen_image_21_noise.h"
#include "qwen_image_tokenizer.h"
#include "single_stream_dit.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace vc::media {
namespace {

constexpr int64_t kWidth = 3072, kHeads = 24, kHead = kWidth / kHeads, kChannels = 128, kLayers = 42, kTime = 256;
constexpr int64_t kText = 4096, kTextLayers = 32, kAttentionHeads = 16, kAttentionKeyHeads = 4, kAttentionHead = 256;
constexpr int64_t kKeyHeads = 16, kValueHeads = 32, kGdnHead = 128, kKeys = kKeyHeads * kGdnHead;
constexpr int kTaps = 4, kRotary = 64;
constexpr float kEpsilon = 1e-6f, kRopeTheta = 1e7f, kRange = 8.0f;
constexpr size_t kNodes = 16384;

using Context = dit::Context;
using Buffer = dit::Buffer;

Context operations_context() {
  Context result(ggml_init({kNodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(kNodes, false), nullptr, true}),
                 &ggml_free);
  if (!result) throw std::runtime_error("MOSS-Image graph context allocation failed");
  return result;
}

void set(ggml_tensor* tensor, const void* data) { ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor)); }

std::vector<float> read(const ggml_tensor* tensor) {
  std::vector<float> result(size_t(ggml_nelements(tensor)));
  ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(float));
  return result;
}

ggml_tensor* input(ggml_context* c, ggml_type type, int64_t a, int64_t b = 1, int64_t d = 1, int64_t e = 1) {
  auto* tensor = ggml_new_tensor_4d(c, type, a, b, d, e);
  ggml_set_input(tensor);
  return tensor;
}

ggml_tensor* multiply(ggml_context* c, ggml_tensor* weight, ggml_tensor* x) { return ggml_mul_mat(c, weight, x); }

ggml_tensor* linear(ggml_context* c, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* x) {
  return ggml_add(c, ggml_mul_mat(c, weight, x), bias);
}

ggml_tensor* norm(ggml_context* c, ggml_tensor* x, ggml_tensor* scale) {
  return ggml_mul(c, ggml_rms_norm(c, x, kEpsilon), scale);
}

// Columns [first, first + count) of a [width, tokens] tensor, contiguous.
ggml_tensor* part(ggml_context* c, ggml_tensor* x, int64_t first, int64_t count) {
  return ggml_cont(c, ggml_view_2d(c, x, count, x->ne[1], x->nb[1], size_t(first) * x->nb[0]));
}

// query, key, value: [head, heads, tokens] (the key and value heads may be fewer). Returns [head * heads, tokens].
ggml_tensor* attention(ggml_context* c, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value, ggml_tensor* mask) {
  const int64_t head = query->ne[0], heads = query->ne[1], tokens = query->ne[2];
  auto* q = ggml_cont(c, ggml_permute(c, query, 0, 2, 1, 3));
  auto* k = ggml_cast(c, ggml_cont(c, ggml_permute(c, key, 0, 2, 1, 3)), GGML_TYPE_F16);
  // Flash attention reads 16-bit values: scaled down on the way in so that none overflows.
  auto* v = ggml_cast(c, ggml_scale(c, ggml_cont(c, ggml_permute(c, value, 0, 2, 1, 3)), 1.0f / kRange), GGML_TYPE_F16);
  auto* out = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f / std::sqrt(float(head)), 0.0f, 0.0f);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  return ggml_scale(c, ggml_reshape_2d(c, out, head * heads, tokens), kRange);
}

// The publisher's _rotate with its (sin, cos) table: x * cos + (-x_high, x_low) * sin over each head.
ggml_tensor* rotate(ggml_context* c, ggml_tensor* heads, ggml_tensor* cosine, ggml_tensor* sine) {
  const int64_t half = heads->ne[0] / 2;
  const auto half_of = [&](int i) {
    return ggml_view_3d(c, heads, half, heads->ne[1], heads->ne[2], heads->nb[1], heads->nb[2], i * half * heads->nb[0]);
  };
  auto* swapped = ggml_concat(c, half_of(1), half_of(0), 0);
  return ggml_add(c, ggml_mul(c, heads, cosine), ggml_mul(c, swapped, sine));
}

ggml_tensor* situ(ggml_context* c, ggml_tensor* hidden, ggml_tensor* gate) {
  auto* gated = ggml_mul(c, ggml_tanh(c, ggml_scale(c, gate, 0.25f)), ggml_sigmoid(c, gate));
  auto* limited = ggml_tanh(c, ggml_scale(c, hidden, 0.04f));
  return ggml_mul(c, ggml_scale(c, gated, 4.0f), ggml_scale(c, limited, 25.0f));
}

// ----- the transformer -----

struct TextBlock {
  ggml_tensor *norm1, *norm2, *norm_q, *norm_k, *qkv, *qkv_bias, *proj, *proj_bias;
  ggml_tensor *gate, *gate_bias, *up, *up_bias, *down, *down_bias;
};

struct Block {
  ggml_tensor *norm1, *norm2, *norm_q, *norm_k, *q, *k, *v, *o, *up_gate, *down;
};

struct Transformer {
  ggml_tensor *video, *video_bias, *text, *text_bias, *time0, *time0_bias, *time2, *time2_bias;
  ggml_tensor *shared, *shared_bias, *head, *head_bias, *final_norm, *final;
  std::array<TextBlock, 2> refiner;
  std::array<Block, kLayers> blocks;

  void declare(dit::Weights& w) {
    const auto at = [&](const std::string& name) { return w.at(name); };
    video = at("video_embedder.weight"), video_bias = at("video_embedder.bias");
    text = at("text_embedder.proj.weight"), text_bias = at("text_embedder.proj.bias");
    time0 = at("time_embedding.0.weight"), time0_bias = at("time_embedding.0.bias");
    time2 = at("time_embedding.2.weight"), time2_bias = at("time_embedding.2.bias");
    shared = at("shared_block_modulation.weight"), shared_bias = at("shared_block_modulation.bias");
    head = at("video_head_modulation.weight"), head_bias = at("video_head_modulation.bias");
    final_norm = at("final_norm_video.weight"), final = at("final_linear_video.weight");
    for (int i = 0; i < 2; ++i) {
      const auto p = "text_embedder.blocks." + std::to_string(i) + ".";
      refiner[i] = {at(p + "norm1.weight"), at(p + "norm2.weight"), at(p + "q_norm.weight"), at(p + "k_norm.weight"),
                    at(p + "qkv.weight"), at(p + "qkv.bias"), at(p + "proj.weight"), at(p + "proj.bias"),
                    at(p + "ffn_gate.weight"), at(p + "ffn_gate.bias"), at(p + "ffn_up.weight"), at(p + "ffn_up.bias"),
                    at(p + "ffn_down.weight"), at(p + "ffn_down.bias")};
    }
    for (int i = 0; i < kLayers; ++i) {
      const auto p = "layers." + std::to_string(i) + ".";
      blocks[i] = {at(p + "norm1.weight"), at(p + "norm2.weight"), at(p + "q_norm.weight"), at(p + "k_norm.weight"),
                   at(p + "proj.q.weight"), at(p + "proj.k.weight"), at(p + "proj.v.weight"), at(p + "proj.o.weight"),
                   at(p + "proj.ffn_up_gate.weight"), at(p + "proj.ffn_down.weight")};
    }
  }
};

ggml_tensor* text_block(ggml_context* c, const TextBlock& b, ggml_tensor* x, ggml_tensor* cosine, ggml_tensor* sine) {
  const int64_t tokens = x->ne[1];
  auto* qkv = linear(c, b.qkv, b.qkv_bias, norm(c, x, b.norm1));
  const auto heads = [&](int i) { return ggml_reshape_3d(c, part(c, qkv, i * kWidth, kWidth), kHead, kHeads, tokens); };
  auto* query = rotate(c, norm(c, heads(0), b.norm_q), cosine, sine);
  auto* key = rotate(c, norm(c, heads(1), b.norm_k), cosine, sine);
  auto* attended = attention(c, query, key, heads(2), nullptr);
  x = ggml_add(c, x, linear(c, b.proj, b.proj_bias, attended));
  auto* y = norm(c, x, b.norm2);
  auto* gated = situ(c, linear(c, b.up, b.up_bias, y), linear(c, b.gate, b.gate_bias, y));
  return ggml_add(c, x, linear(c, b.down, b.down_bias, gated));
}

// modulation: [3072, 6] rows shift, scale and gate for the attention, then for the feed-forward.
ggml_tensor* joint_block(ggml_context* c, const Block& b, ggml_tensor* x, ggml_tensor* modulation, ggml_tensor* cosine,
                         ggml_tensor* sine) {
  const int64_t tokens = x->ne[1];
  const auto row = [&](int i) { return ggml_view_1d(c, modulation, kWidth, i * modulation->nb[1]); };
  const auto modulated = [&](ggml_tensor* value, ggml_tensor* weight, ggml_tensor* shift, ggml_tensor* scale) {
    return ggml_add(c, ggml_mul(c, norm(c, value, weight), ggml_scale_bias(c, scale, 1.0f, 1.0f)), shift);
  };
  auto* y = modulated(x, b.norm1, row(0), row(1));
  const auto heads = [&](ggml_tensor* weight) { return ggml_reshape_3d(c, multiply(c, weight, y), kHead, kHeads, tokens); };
  auto* query = rotate(c, norm(c, heads(b.q), b.norm_q), cosine, sine);
  auto* key = rotate(c, norm(c, heads(b.k), b.norm_k), cosine, sine);
  auto* attended = attention(c, query, key, heads(b.v), nullptr);
  x = ggml_add(c, x, ggml_mul(c, multiply(c, b.o, attended), row(2)));
  auto* both = multiply(c, b.up_gate, modulated(x, b.norm2, row(3), row(4)));
  const int64_t inner = both->ne[0] / 2;
  auto* gated = situ(c, part(c, both, 0, inner), part(c, both, inner, inner));
  return ggml_add(c, x, ggml_mul(c, multiply(c, b.down, gated), row(5)));
}

// joint_block with the fused kernels of dit_ops.h (CUDA): x stays BF16 as in the publisher's run, each element-wise step
// between two matmuls reads and writes its tensor once, and SiTU-GLU is one kernel. table holds, per token, the
// kHead / 2 cosines and then the sines. Weights other than BF16 multiply in FP32.
ggml_tensor* fused_block(ggml_context* c, const Block& b, ggml_tensor* x, ggml_tensor* modulation, ggml_tensor* table) {
  const int64_t tokens = x->ne[1];
  const auto row = [&](int i) { return ggml_view_1d(c, modulation, kWidth, i * modulation->nb[1]); };
  const auto product = [&](ggml_tensor* weight, ggml_tensor* value) {
    if (weight->type == GGML_TYPE_BF16) return bfloat16_mul_mat(c, weight, value);
    return ggml_cast(c, ggml_mul_mat(c, weight, ggml_cast(c, value, GGML_TYPE_F32)), GGML_TYPE_BF16);
  };
  const auto modulated = [&](ggml_tensor* value, ggml_tensor* weight, int shift) {
    auto* gain = ggml_mul(c, weight, ggml_scale_bias(c, row(shift + 1), 1.0f, 1.0f));
    return dit_op(c, "ggml_internal_dit_modnorm", GGML_TYPE_BF16, {kWidth, tokens, 1}, {value, row(shift), gain},
                  {dit_bits(kEpsilon), 1});
  };
  const auto add = [&](ggml_tensor* value, int gate, ggml_tensor* term) {
    return dit_op(c, "ggml_internal_dit_residual", GGML_TYPE_BF16, {kWidth, tokens, 1}, {value, row(gate), term});
  };
  auto* y = modulated(x, b.norm1, 0);
  const auto heads = [&](ggml_tensor* weight) {
    auto* out = product(weight, y);
    return ggml_view_3d(c, out, kHead, kHeads, tokens, kHead * out->nb[0], out->nb[1], 0);
  };
  const auto rotated = [&](ggml_tensor* weight, ggml_tensor* scale) {  // [kHead, tokens, kHeads]: norm and rotation
    return dit_op(c, "ggml_internal_dit_qk", GGML_TYPE_F16, {kHead, tokens, kHeads}, {heads(weight), scale, table},
                  {dit_bits(kEpsilon), 0, 1, 1});
  };
  auto* attended = dit_op(c, "ggml_internal_dit_attn", GGML_TYPE_BF16, {kWidth, tokens, 1},
                          {rotated(b.q, b.norm_q), rotated(b.k, b.norm_k), heads(b.v)},
                          {dit_bits(1.0f / std::sqrt(float(kHead)))});
  x = add(x, 2, product(b.o, attended));
  auto* both = product(b.up_gate, modulated(x, b.norm2, 3));
  auto* gated = dit_op(c, "ggml_internal_dit_swiglu", GGML_TYPE_BF16, {both->ne[0] / 2, tokens, 1}, {both}, {1});
  return add(x, 5, product(b.down, gated));
}

// ----- the text encoder -----

struct TextLayer {
  ggml_tensor *norm1, *norm2, *gate_proj, *up_proj, *down_proj;
  // Gated DeltaNet layers
  ggml_tensor *in_qkv = nullptr, *in_z = nullptr, *in_a = nullptr, *in_b = nullptr, *conv = nullptr, *a_log = nullptr,
              *dt_bias = nullptr, *gdn_norm = nullptr, *out = nullptr;
  // full attention layers
  ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *norm_q = nullptr, *norm_k = nullptr;
  std::vector<ggml_tensor*> tensors;
  bool delta() const { return in_qkv != nullptr; }
};

// An iPhone may have room for the working layer while rejecting a mapping of the whole encoder.
class FileEncoderWeights {
 public:
  FileEncoderWeights(const std::filesystem::path& path, ggml_backend* backend)
      : data_(path, std::ios::binary), records_(read_gguf_records(path)), tensors_(dit::context(2048)), backend_(backend) {
    if (!data_) throw std::runtime_error("could not open the MOSS-Image text encoder");
  }

  const GgufRecord& source(const std::string& name) const { return records_.at(name); }

  ggml_tensor* at(const std::string& name) {
    const auto& weight = source(name);
    auto* tensor = weight.dimensions == 1 ? ggml_new_tensor_1d(tensors_.get(), weight.type, weight.shape[0])
                                         : ggml_new_tensor_2d(tensors_.get(), weight.type, weight.shape[0], weight.shape[1]);
    if (ggml_nbytes(tensor) != weight.bytes) throw std::runtime_error("invalid MOSS-Image encoder weight " + name);
    ggml_set_name(tensor, name.c_str());
    uploads_.emplace(tensor, &weight);
    return tensor;
  }

  void read(const GgufRecord& weight, size_t offset, void* destination, size_t bytes) {
    if (offset > weight.bytes || bytes > weight.bytes - offset)
      throw std::runtime_error("invalid MOSS-Image encoder read");
    data_.clear();
    data_.seekg(std::streamoff(weight.offset + offset));
    if (!data_.read(static_cast<char*>(destination), std::streamsize(bytes)))
      throw std::runtime_error("could not read a MOSS-Image text encoder tensor");
  }

  Buffer load_own(std::span<ggml_tensor* const> tensors) {
    auto buffer = dit::allocate_weight_buffer(backend_, tensors);
    if (!buffer) return buffer;
    for (auto* tensor : tensors) {
      const auto& weight = *uploads_.at(tensor);
      const size_t chunk = std::min(dit::kStaging, weight.bytes);
      if (staging_.size() < chunk) staging_.resize(chunk);
      for (size_t offset = 0; offset < weight.bytes; offset += chunk) {
        const size_t bytes = std::min(chunk, weight.bytes - offset);
        read(weight, offset, staging_.data(), bytes);
        ggml_backend_tensor_set(tensor, staging_.data(), offset, bytes);
      }
    }
    return buffer;
  }

 private:
  std::ifstream data_;
  std::map<std::string, GgufRecord, std::less<>> records_;
  Context tensors_;
  ggml_backend* backend_;
  std::unordered_map<const ggml_tensor*, const GgufRecord*> uploads_;
  std::vector<uint8_t> staging_;
};

struct TextEncoder {
  std::array<TextLayer, kTextLayers> layers;
  ggml_tensor* final_norm = nullptr;

  void declare(auto& w) {
    for (int i = 0; i < kTextLayers; ++i) {
      TextLayer& l = layers[i];
      const auto p = "layers." + std::to_string(i) + ".";
      const auto at = [&](const std::string& name) {
        l.tensors.push_back(w.at(p + name));
        return l.tensors.back();
      };
      l.norm1 = at("input_layernorm.weight"), l.norm2 = at("post_attention_layernorm.weight");
      l.gate_proj = at("mlp.gate_proj.weight"), l.up_proj = at("mlp.up_proj.weight"), l.down_proj = at("mlp.down_proj.weight");
      if (i % 4 != 3) {  // the checkpoint's layer_types: three linear attention layers, then a full one
        l.in_qkv = at("linear_attn.in_proj_qkv.weight"), l.in_z = at("linear_attn.in_proj_z.weight");
        l.in_a = at("linear_attn.in_proj_a.weight"), l.in_b = at("linear_attn.in_proj_b.weight");
        l.conv = at("linear_attn.conv1d.weight"), l.a_log = at("linear_attn.A_log");
        l.dt_bias = at("linear_attn.dt_bias"), l.gdn_norm = at("linear_attn.norm.weight");
        l.out = at("linear_attn.out_proj.weight");
      } else {
        l.q = at("self_attn.q_proj.weight"), l.k = at("self_attn.k_proj.weight"), l.v = at("self_attn.v_proj.weight");
        l.o = at("self_attn.o_proj.weight"), l.norm_q = at("self_attn.q_norm.weight"), l.norm_k = at("self_attn.k_norm.weight");
      }
    }
    final_norm = w.at("norm.weight");
  }
};

// Gated DeltaNet: a causal depthwise convolution over q, k and v, then the gated delta-rule recurrence, which ggml has as
// an op. Two value heads share each key head.
ggml_tensor* delta_net(ggml_context* c, const TextLayer& l, ggml_tensor* x, ggml_tensor* state) {
  const int64_t tokens = x->ne[1];
  auto* projected = multiply(c, l.in_qkv, x);
  auto* padded = ggml_pad_ext(c, projected, 0, 0, kTaps - 1, 0, 0, 0, 0, 0);
  ggml_tensor* mixed = nullptr;
  for (int tap = 0; tap < kTaps; ++tap) {
    auto* shifted = ggml_view_2d(c, padded, padded->ne[0], tokens, padded->nb[1], tap * padded->nb[1]);
    auto* weight = ggml_view_1d(c, l.conv, l.conv->ne[0], tap * l.conv->nb[1]);
    auto* term = ggml_mul(c, shifted, weight);
    mixed = mixed ? ggml_add(c, mixed, term) : term;
  }
  mixed = ggml_silu(c, mixed);
  // q or k as [128, 32, tokens]: L2 normalised, each of the 16 heads twice in a row.
  const auto keys = [&](int64_t first) {
    auto* heads = ggml_reshape_3d(c, part(c, mixed, first, kKeys), kGdnHead, 1, kKeyHeads * tokens);
    // rms_norm divides by sqrt(mean + eps); the publisher divides by sqrt(sum + eps).
    heads = ggml_scale(c, ggml_rms_norm(c, heads, kEpsilon / kGdnHead), 1.0f / std::sqrt(float(kGdnHead)));
    return ggml_reshape_4d(c, ggml_concat(c, heads, heads, 1), kGdnHead, kValueHeads, tokens, 1);
  };
  auto* query = keys(0);
  auto* key = keys(kKeys);
  auto* value = ggml_reshape_4d(c, part(c, mixed, 2 * kKeys, kValueHeads * kGdnHead), kGdnHead, kValueHeads, tokens, 1);
  auto* decay = ggml_scale(c, ggml_exp(c, l.a_log), -1.0f);
  auto* g = ggml_mul(c, ggml_softplus(c, ggml_add(c, multiply(c, l.in_a, x), l.dt_bias)), decay);
  auto* beta = ggml_sigmoid(c, multiply(c, l.in_b, x));
  auto* result = ggml_gated_delta_net_ext(c, query, key, value, ggml_reshape_4d(c, g, 1, kValueHeads, tokens, 1),
                                          ggml_reshape_4d(c, beta, 1, kValueHeads, tokens, 1), state, nullptr, nullptr,
                                          nullptr, nullptr, false);
  // The op's output is the attention scores followed by the final state.
  auto* scores = ggml_view_2d(c, result, kGdnHead, kValueHeads * tokens, kGdnHead * sizeof(float), 0);
  auto* z = ggml_reshape_2d(c, multiply(c, l.in_z, x), kGdnHead, kValueHeads * tokens);
  auto* gated = ggml_mul(c, norm(c, ggml_cont(c, scores), l.gdn_norm), ggml_silu(c, z));
  return multiply(c, l.out, ggml_reshape_2d(c, gated, kValueHeads * kGdnHead, tokens));
}

ggml_tensor* full_attention(ggml_context* c, const TextLayer& l, ggml_tensor* x, ggml_tensor* positions, ggml_tensor* mask) {
  const int64_t tokens = x->ne[1];
  // The query projection holds each head's query and then its output gate.
  auto* both = ggml_reshape_3d(c, multiply(c, l.q, x), 2 * kAttentionHead, kAttentionHeads, tokens);
  const auto half = [&](int i) {
    return ggml_cont(c, ggml_view_3d(c, both, kAttentionHead, kAttentionHeads, tokens, both->nb[1], both->nb[2],
                                     i * kAttentionHead * both->nb[0]));
  };
  const auto rope = [&](ggml_tensor* t) {
    return ggml_rope_ext(c, t, positions, nullptr, kRotary, GGML_ROPE_TYPE_NEOX, 0, kRopeTheta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  };
  auto* query = rope(norm(c, half(0), l.norm_q));
  auto* key = rope(norm(c, ggml_reshape_3d(c, multiply(c, l.k, x), kAttentionHead, kAttentionKeyHeads, tokens), l.norm_k));
  auto* value = ggml_reshape_3d(c, multiply(c, l.v, x), kAttentionHead, kAttentionKeyHeads, tokens);
  auto* attended = attention(c, query, key, value, mask);
  auto* gate = ggml_sigmoid(c, ggml_reshape_2d(c, half(1), kAttentionHeads * kAttentionHead, tokens));
  return multiply(c, l.o, ggml_mul(c, attended, gate));
}

// MM_MOSS_PHASES=1 prints each request's phase times to stderr.
class Phases {
 public:
  void lap(const char* phase) {
    const auto now = std::chrono::steady_clock::now();
    if (std::getenv("MM_MOSS_PHASES"))
      std::fprintf(stderr, "moss-image %s %.3f s\n", phase, std::chrono::duration<double>(now - last_).count());
    last_ = now;
  }

 private:
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

std::string stripped(const std::string& text) {  // as Jinja's trim: Python's str.strip()
  static constexpr const char* kSpaces[] = {" ",          "\t",         "\n",         "\v",         "\f",         "\r",
                                            "\x1c",       "\x1d",       "\x1e",       "\x1f",       "\xc2\x85",   "\xc2\xa0",
                                            "\xe1\x9a\x80", "\xe2\x80\x80", "\xe2\x80\x81", "\xe2\x80\x82", "\xe2\x80\x83",
                                            "\xe2\x80\x84", "\xe2\x80\x85", "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88",
                                            "\xe2\x80\x89", "\xe2\x80\x8a", "\xe2\x80\xa8", "\xe2\x80\xa9", "\xe2\x80\xaf",
                                            "\xe2\x81\x9f", "\xe3\x80\x80"};
  std::string_view view = text;
  for (bool again = true; again;) {
    again = false;
    for (const std::string_view space : kSpaces) {
      if (view.starts_with(space)) view.remove_prefix(space.size()), again = true;
      if (view.ends_with(space)) view.remove_suffix(space.size()), again = true;
    }
  }
  return std::string(view);
}

// torch.linspace on FP32: from the start in the first half, from the end in the second.
std::vector<float> linspace(float start, float end, int count) {
  std::vector<float> values(count, start);
  if (count == 1) return values;
  const float step = (end - start) / float(count - 1);
  for (int i = 0; i < count; ++i) values[i] = i < count / 2 ? start + step * float(i) : end - step * float(count - 1 - i);
  return values;
}

std::vector<float> shifted_grid(int count, float shift) {
  auto values = linspace(1.0f, float(double(shift) / (1000.0 + double(shift) - 1.0)), count);
  for (auto& value : values) value = shift * value / (1.0f + (shift - 1.0f) * value);
  return values;
}

}  // namespace

std::vector<float> moss_image_sigmas(int steps) {
  if (steps < 1) throw std::invalid_argument("MOSS-Image needs at least one step");
  auto training = shifted_grid(1000, 1.0f);
  std::reverse(training.begin(), training.end());
  std::vector<float> sigmas;
  for (const float sigma : shifted_grid(steps, 5.0f)) {
    const auto found = std::lower_bound(training.begin(), training.end(), sigma);
    const size_t upper = std::min<size_t>(found - training.begin(), training.size() - 1);
    const size_t lower = upper ? upper - 1 : 0;
    const float snapped = training[std::abs(sigma - training[lower]) <= std::abs(training[upper] - sigma) ? lower : upper];
    if (sigmas.empty() || sigmas.back() != snapped) sigmas.push_back(snapped);
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

struct MossImage::Impl {
  ggml_backend* backend;
  bool gpu, stream_text, fused = false;
  std::optional<dit::Weights> text_weights, weights;
  std::unique_ptr<FileEncoderWeights> encoder_file;
  std::unique_ptr<PagedBlocks> pager, text_pager;  // when the weights do not fit; destroyed before the weights
  std::optional<FluxImage3Vae> vae;
  std::unique_ptr<QwenImageTokenizer> tokenizer;
  TextEncoder encoder;
  Transformer transformer;
  std::array<float, kChannels> mean{}, deviation{};
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace{nullptr, &ggml_gallocr_free};

  // Activations follow the weights' width on 16-bit tensor cores, as the publisher's BF16 pipeline; quantized and FP32
  // weights multiply in FP32.
  void run(ggml_cgraph* graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      auto* node = ggml_graph_node(graph, i);
      if (node->op != GGML_OP_MUL_MAT) continue;
      const auto* weight = node->src[0];
      if (gpu && weight->type == GGML_TYPE_F16) continue;
      ggml_prec_set_acc(node, gpu && weight->type == GGML_TYPE_BF16 ? GGML_PREC_BF16 : GGML_PREC_F32);
    }
    if (!ggml_gallocr_alloc_graph(workspace.get(), graph))
      throw std::runtime_error("MOSS-Image does not fit on the device");
  }

  void compute(ggml_cgraph* graph) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("MOSS-Image graph execution failed");
  }

  Buffer load_text_layer(std::span<ggml_tensor* const> tensors) {
    return encoder_file ? encoder_file->load_own(tensors) : text_weights->load_own(tensors);
  }

  std::vector<float> encode(const std::vector<int32_t>& ids, const std::function<void()>& cancel) {
    const int64_t tokens = int64_t(ids.size());
    if (!tokens) throw std::invalid_argument("MOSS-Image needs at least one token");
    const std::string embedding_name = "embed_tokens.weight";
    const auto* file_embedding = encoder_file ? &encoder_file->source(embedding_name) : nullptr;
    const auto* mapped_embedding = text_weights ? &text_weights->source(embedding_name) : nullptr;
    const auto type = file_embedding ? file_embedding->type : mapped_embedding->type;
    const auto& shape = file_embedding ? file_embedding->shape : mapped_embedding->shape;
    if ((type != GGML_TYPE_BF16 && type != GGML_TYPE_F32) || shape[0] != kText)
      throw std::runtime_error("unexpected MOSS-Image embedding type");
    std::vector<float> embedded(size_t(tokens * kText));
    alignas(64) std::array<ggml_bf16_t, kText> bf16_row;
    for (int64_t i = 0; i < tokens; ++i) {
      if (ids[i] < 0 || ids[i] >= shape[1]) throw std::invalid_argument("token outside the vocabulary");
      const size_t bytes = kText * ggml_type_size(type);
      const size_t offset = size_t(ids[i]) * bytes;
      auto* output = &embedded[size_t(i * kText)];
      const auto* mapped = mapped_embedding ? mapped_embedding->data + offset : nullptr;
      if (type == GGML_TYPE_BF16) {
        if (file_embedding) encoder_file->read(*file_embedding, offset, bf16_row.data(), bytes);
        const auto* row = file_embedding ? bf16_row.data() : reinterpret_cast<const ggml_bf16_t*>(mapped);
        ggml_bf16_to_fp32_row(row, output, kText);
      } else if (file_embedding) {
        encoder_file->read(*file_embedding, offset, output, bytes);
      } else {
        std::memcpy(output, mapped, bytes);
      }
    }
    auto data = dit::context(8);
    auto* hidden = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kText, tokens);
    auto* positions = ggml_new_tensor_1d(data.get(), GGML_TYPE_I32, tokens);
    auto* mask = ggml_new_tensor_2d(data.get(), GGML_TYPE_F16, tokens, tokens);
    auto* state = ggml_new_tensor_4d(data.get(), GGML_TYPE_F32, kGdnHead, kGdnHead, kValueHeads, 1);
    Buffer buffer(ggml_backend_alloc_ctx_tensors(data.get(), backend), &ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("MOSS-Image does not fit on the device");
    set(hidden, embedded.data());
    {
      std::vector<int32_t> values(tokens);
      for (int64_t i = 0; i < tokens; ++i) values[i] = int32_t(i);
      set(positions, values.data());
      std::vector<ggml_fp16_t> causal(size_t(tokens * tokens), ggml_fp32_to_fp16(0.0f));
      const auto hidden_value = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
      for (int64_t row = 0; row < tokens; ++row)
        for (int64_t column = row + 1; column < tokens; ++column) causal[size_t(row * tokens + column)] = hidden_value;
      set(mask, causal.data());
      const std::vector<float> zeros(size_t(ggml_nelements(state)), 0.0f);
      set(state, zeros.data());
    }
    for (int i = 0; i < kTextLayers; ++i) {
      if (cancel) cancel();
      const TextLayer& l = encoder.layers[i];
      Buffer own(nullptr, &ggml_backend_buffer_free);
      if (stream_text) {
        own = load_text_layer(l.tensors);
        if (!own) throw std::runtime_error("a MOSS-Image encoder layer does not fit on the device");
      }
      auto c = operations_context();
      auto* x = norm(c.get(), hidden, l.norm1);
      auto* mixed = l.delta() ? delta_net(c.get(), l, x, state) : full_attention(c.get(), l, x, positions, mask);
      auto* h = ggml_add(c.get(), hidden, mixed);
      auto* y = norm(c.get(), h, l.norm2);
      auto* gated = ggml_mul(c.get(), ggml_silu(c.get(), multiply(c.get(), l.gate_proj, y)), multiply(c.get(), l.up_proj, y));
      h = ggml_add(c.get(), h, multiply(c.get(), l.down_proj, gated));
      if (i == kTextLayers - 1) h = norm(c.get(), h, final_norm);
      auto* graph = ggml_new_graph_custom(c.get(), kNodes, false);
      ggml_build_forward_expand(graph, ggml_cpy(c.get(), h, hidden));
      run(graph);
      if (text_pager) text_pager->compute(graph);
      else compute(graph);
      ggml_backend_synchronize(backend);
    }
    return read(hidden);
  }

  struct Conditioning {
    const std::vector<float>& text;
    std::span<const int> skip;
  };

  struct VelocityBranch {
    ggml_tensor *context, *cosine, *sine, *table, *hidden;
  };

  VelocityBranch velocity_branch(ggml_context* g, ggml_tensor* projected_video, int64_t image, int64_t words) {
    const int64_t tokens = image + words;
    auto* context = input(g, GGML_TYPE_F32, kText, words);
    auto* cosine = input(g, GGML_TYPE_F32, kHead, 1, tokens);
    auto* sine = input(g, GGML_TYPE_F32, kHead, 1, tokens);
    auto* table = fused ? input(g, GGML_TYPE_F32, kHead, tokens) : nullptr;
    const auto text_rows = [&](ggml_tensor* t) {
      return ggml_view_3d(g, t, kHead, 1, words, t->nb[1], t->nb[2], image * t->nb[2]);
    };
    auto* refined = linear(g, transformer.text, transformer.text_bias, context);
    for (const auto& block : transformer.refiner)
      refined = text_block(g, block, refined, text_rows(cosine), text_rows(sine));
    auto* hidden = ggml_concat(g, projected_video, refined, 1);
    if (fused) hidden = ggml_cast(g, hidden, GGML_TYPE_BF16);
    return {context, cosine, sine, table, hidden};
  }

  void set_velocity_positions(const VelocityBranch& branch, int64_t columns, int64_t rows, int64_t words) {
    // Positions (r, f, h, w): image tokens first, centred, after `words` on the f axis; then the text along f.
    const int64_t image = columns * rows, tokens = image + words;
    constexpr int kBands = kHead / 8;
    std::array<float, kBands> bands{};
    for (int k = 0; k < kBands; ++k) bands[k] = 1.0f / std::pow(10000.0f, float(k) / kBands);
    std::vector<float> cos(size_t(tokens * kHead)), sin(cos.size());
    for (int64_t t = 0; t < tokens; ++t) {
      std::array<float, 4> at{0.0f, float(words), 0.0f, 0.0f};
      if (t < image) {
        at[2] = float(t / columns) - float(rows - 1) / 2.0f;
        at[3] = float(t % columns) - float(columns - 1) / 2.0f;
      } else {
        at = {0.0f, float(t - image), 0.0f, 0.0f};
      }
      for (int axis = 0; axis < 4; ++axis)
        for (int k = 0; k < kBands; ++k) {
          const float phase = at[axis] * bands[k];
          const size_t i = size_t(t * kHead + axis * kBands + k);
          cos[i] = cos[i + kHead / 2] = std::cos(phase);
          sin[i] = -std::sin(phase);
          sin[i + kHead / 2] = std::sin(phase);
        }
    }
    set(branch.cosine, cos.data());
    set(branch.sine, sin.data());
    if (branch.table && branch.table->buffer) {  // with every block left out nothing reads it, and it has no memory
      std::vector<float> both(cos.size());
      for (int64_t t = 0; t < tokens; ++t)
        for (int64_t i = 0; i < kHead / 2; ++i) {
          both[size_t(t * kHead + i)] = cos[size_t(t * kHead + i)];
          both[size_t(t * kHead + kHead / 2 + i)] = sin[size_t(t * kHead + kHead / 2 + i)];
        }
      set(branch.table, both.data());
    }
  }

  // Like Wan's paged graph, expand both sides of guidance for each block before adding the next block.
  std::array<std::vector<float>, 2> velocities(const std::vector<float>& latent, int64_t columns, int64_t rows,
                                               float timestep, std::span<const Conditioning> prompts) {
    const int64_t image = columns * rows;
    auto c = operations_context();
    auto* g = c.get();
    auto* graph = ggml_new_graph_custom(g, kNodes, false);
    auto* video = input(g, GGML_TYPE_F32, kChannels, image);
    auto* sinusoid = input(g, GGML_TYPE_F32, kTime);
    auto* time = linear(g, transformer.time2, transformer.time2_bias,
                        ggml_silu(g, linear(g, transformer.time0, transformer.time0_bias, sinusoid)));
    auto* modulation = ggml_reshape_2d(g, linear(g, transformer.shared, transformer.shared_bias, time), kWidth, 6);
    auto* head = ggml_reshape_2d(g, linear(g, transformer.head, transformer.head_bias, time), kWidth, 2);
    auto* projected_video = linear(g, transformer.video, transformer.video_bias, video);

    std::array<VelocityBranch, 2> branches{};
    for (size_t p = 0; p < prompts.size(); ++p)
      branches[p] = velocity_branch(g, projected_video, image, int64_t(prompts[p].text.size()) / kText);

    for (int i = 0; i < kLayers; ++i)
      for (size_t p = 0; p < prompts.size(); ++p) {
        const auto skip = prompts[p].skip;
        if (std::find(skip.begin(), skip.end(), i) != skip.end()) continue;
        auto& branch = branches[p];
        const auto& block = transformer.blocks[i];
        branch.hidden = fused ? fused_block(g, block, branch.hidden, modulation, branch.table)
                              : joint_block(g, block, branch.hidden, modulation, branch.cosine, branch.sine);
        if (prompts.size() > 1) ggml_build_forward_expand(graph, branch.hidden);
      }

    std::array<ggml_tensor*, 2> outputs{};
    const auto row = [&](int i) { return ggml_view_1d(g, head, kWidth, i * head->nb[1]); };
    for (size_t p = 0; p < prompts.size(); ++p) {
      auto* x = branches[p].hidden;
      if (fused) x = ggml_cast(g, x, GGML_TYPE_F32);
      x = ggml_view_2d(g, x, kWidth, image, x->nb[1], 0);
      x = ggml_add(g, ggml_mul(g, norm(g, x, transformer.final_norm), ggml_scale_bias(g, row(1), 1.0f, 1.0f)), row(0));
      outputs[p] = multiply(g, transformer.final, x);
      ggml_set_output(outputs[p]);
      ggml_build_forward_expand(graph, outputs[p]);
    }
    run(graph);

    set(video, latent.data());
    std::array<float, kTime> values{};
    for (int i = 0; i < kTime / 2; ++i) {
      const double phase = double(timestep) * std::pow(10000.0, -double(i) / (kTime / 2));
      values[i] = float(std::cos(phase));
      values[kTime / 2 + i] = float(std::sin(phase));
    }
    set(sinusoid, values.data());
    for (size_t p = 0; p < prompts.size(); ++p) {
      const auto& text = prompts[p].text;
      set(branches[p].context, text.data());
      set_velocity_positions(branches[p], columns, rows, int64_t(text.size()) / kText);
    }

    if (pager) pager->compute(graph);
    else compute(graph);
    std::array<std::vector<float>, 2> result;
    for (size_t p = 0; p < prompts.size(); ++p) result[p] = read(outputs[p]);
    return result;
  }

  // latent: [128, image tokens]; text: [4096, text tokens] from encode().
  std::vector<float> velocity(const std::vector<float>& latent, int64_t columns, int64_t rows, float timestep,
                              const std::vector<float>& text, const std::vector<int>& skip) {
    const std::array prompts{Conditioning{text, skip}};
    return std::move(velocities(latent, columns, rows, timestep, prompts).front());
  }

  std::vector<uint8_t> decode(const std::vector<float>& latent, int width, int height) {
    // The latent's 128 channels are 2 x 2 patches of the VAE's 32, normalised by its batch-norm statistics.
    const int64_t columns = width / 16, rows = height / 16;
    std::vector<float> planes(size_t(columns * rows * kChannels));
    for (int64_t y = 0; y < rows; ++y)
      for (int64_t x = 0; x < columns; ++x)
        for (int64_t c = 0; c < kChannels; ++c) {
          const int64_t at = ((c / 4) * 2 * rows + 2 * y + (c / 2) % 2) * 2 * columns + 2 * x + c % 2;
          planes[size_t(at)] = latent[size_t((y * columns + x) * kChannels + c)] * deviation[c] + mean[c];
        }
    auto c = operations_context();
    auto* z = input(c.get(), GGML_TYPE_F32, width / 8, height / 8, kChannels / 4);
    auto* graph = ggml_new_graph_custom(c.get(), kNodes, false);
    auto* image = vae->decode(c.get(), z, graph);
    ggml_set_output(image);
    ggml_build_forward_expand(graph, image);
    if (!ggml_gallocr_alloc_graph(workspace.get(), graph)) throw std::runtime_error("MOSS-Image does not fit on the device");
    set(z, planes.data());
    compute(graph);
    const auto planar = read(image);
    const size_t pixels = size_t(width) * height;
    std::vector<uint8_t> rgb(pixels * 3);
    for (size_t i = 0; i < pixels; ++i)
      for (size_t channel = 0; channel < 3; ++channel)
        rgb[3 * i + channel] =
            uint8_t(std::nearbyint(std::clamp(planar[channel * pixels + i] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
    return rgb;
  }

  ggml_tensor* final_norm = nullptr;
  Buffer final_buffer{nullptr, &ggml_backend_buffer_free};
};

MossImage::MossImage(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
                     const std::filesystem::path& tokenizer, const std::filesystem::path& vae, ggml_backend* backend,
                     bool stream_text, size_t memory_budget)
    : impl_(std::make_unique<Impl>()) {
  auto& m = *impl_;
  m.backend = backend;
  m.gpu = !is_cpu_backend(backend);
  m.stream_text = stream_text && m.gpu;
  m.tokenizer = std::make_unique<QwenImageTokenizer>(tokenizer);
  const bool can_page = memory_budget && shares_memory(backend) && PagedBlocks::supported(backend);
  m.weights.emplace(transformer, backend, can_page);
  m.transformer.declare(*m.weights);
  // Apple GPUs and CPUs: when the weights do not fit beside the work (about 5 GiB at 1024 x 1024), the transformer's
  // blocks stay in the file, and on a CPU the text encoder's layers too (on a GPU they are streamed already).
  bool short_of_memory = false;
  if (can_page) {
    uintmax_t needed = (uintmax_t(5) << 30) + std::filesystem::file_size(transformer);
    if (!m.stream_text) needed += std::filesystem::file_size(text_encoder);
    short_of_memory = needed > std::min<uintmax_t>(memory_budget, free_shared_memory(backend));
  }
  if (short_of_memory) {
    std::fprintf(stderr, "note: memory is short for MOSS-Image: its weights are read from the file while it runs, which "
                         "is slower\n");
    m.pager = std::make_unique<PagedBlocks>(backend, m.weights->paged([](const ggml_tensor* tensor) {
      const std::string_view name = ggml_get_name(tensor);
      return name.starts_with("layers.") ? std::atoi(name.data() + 7) : -1;
    }));
  }
  m.weights->load();
  {
    // The fused kernels are the CUDA ops of tools/ggml_cuda_dit_ops.patch. The CPU backend reports any custom op as
    // supported, so CUDA is asked for by name. They keep activations in BF16, which F32 weights are not run for.
    auto probe = dit::context(8);
    auto* row = ggml_new_tensor_1d(probe.get(), GGML_TYPE_BF16, kHead);
    auto* vector = ggml_new_tensor_1d(probe.get(), GGML_TYPE_F32, kHead);
    m.fused = std::getenv("MM_MOSS_PLAIN") == nullptr && std::string_view(ggml_backend_name(backend)).starts_with("CUDA") &&
              m.transformer.blocks[0].q->type != GGML_TYPE_F32 &&
              ggml_backend_supports_op(backend, dit_op(probe.get(), "ggml_internal_dit_modnorm", GGML_TYPE_BF16,
                                                          {kHead, 1, 1}, {row, vector, vector}));
  }
#if defined(__APPLE__) && TARGET_OS_IOS
  if (m.stream_text) m.encoder_file = std::make_unique<FileEncoderWeights>(text_encoder, backend);
#endif
  if (m.encoder_file) {
    m.encoder.declare(*m.encoder_file);
  } else {
    m.text_weights.emplace(text_encoder, backend);
    m.encoder.declare(*m.text_weights);
  }
  m.final_norm = m.encoder.final_norm;
  if (m.stream_text) {  // only the last norm stays on the device; each layer is copied in while it runs
    std::array<ggml_tensor*, 1> last{m.final_norm};
    m.final_buffer = m.load_text_layer(last);
    if (!m.final_buffer) throw std::runtime_error("the MOSS-Image text encoder does not fit on the device");
  } else {
    if (short_of_memory && !m.gpu)
      m.text_pager = std::make_unique<PagedBlocks>(backend, m.text_weights->paged([&m](const ggml_tensor* tensor) {
        for (size_t i = 0; i < m.encoder.layers.size(); ++i) {
          const auto& layer = m.encoder.layers[i].tensors;
          if (std::find(layer.begin(), layer.end(), tensor) != layer.end()) return int(i);
        }
        return -1;
      }));
    m.text_weights->load();
  }
  {
    const MiniMaxH3Weights stats(vae);
    const auto values = [&](const char* name, std::array<float, kChannels>& out) {
      const auto& source = stats.at(name);
      if (source.type != GGML_TYPE_F32 || source.bytes != sizeof(out))
        throw std::runtime_error("unexpected MOSS-Image VAE normalisation weights");
      std::memcpy(out.data(), source.data, sizeof(out));
    };
    values("bn.running_mean", m.mean);
    values("bn.running_var", m.deviation);
    for (auto& value : m.deviation) value = std::sqrt(value + 1e-4f);
  }
  m.vae.emplace(vae, backend, true, false, false, true);
  m.workspace.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
}

MossImage::~MossImage() = default;

std::vector<int32_t> MossImage::tokenize(const std::string& prompt, int max_sequence_length) const {
  auto ids = impl_->tokenizer->tokenize("<|im_start|>user\n" + stripped(prompt) +
                                        "<|im_end|>\n<|im_start|>assistant\n<think>\n");
  if (ids.size() > size_t(max_sequence_length)) ids.resize(max_sequence_length);
  return ids;
}

std::vector<float> MossImage::encode(const std::vector<int32_t>& ids, const std::function<void()>& cancel) {
  return impl_->encode(ids, cancel);
}

std::vector<float> MossImage::velocity(const std::vector<float>& latent, int width, int height, float timestep,
                                       const std::vector<float>& text, const std::vector<int>& skip_layers) {
  const int64_t columns = width / 16, rows = height / 16, image = columns * rows;
  if (int64_t(latent.size()) != image * kChannels) throw std::invalid_argument("MOSS-Image latent size differs");
  std::vector<float> tokens(latent.size());
  for (int64_t c = 0; c < kChannels; ++c)
    for (int64_t t = 0; t < image; ++t) tokens[size_t(t * kChannels + c)] = latent[size_t(c * image + t)];
  const auto out = impl_->velocity(tokens, columns, rows, timestep, text, skip_layers);
  std::vector<float> planar(out.size());
  for (int64_t c = 0; c < kChannels; ++c)
    for (int64_t t = 0; t < image; ++t) planar[size_t(c * image + t)] = out[size_t(t * kChannels + c)];
  return planar;
}

MossImageOutput MossImage::generate(const MossImageRequest& r, const std::function<void()>& cancel,
                                    const std::function<void(int)>& progress) {
  auto& m = *impl_;
  if (r.width < 16 || r.height < 16 || r.width % 16 || r.height % 16)
    throw std::invalid_argument("MOSS-Image needs sides that are multiples of 16");
  if (r.max_sequence_length < 1 || r.max_sequence_length > 4096)
    throw std::invalid_argument("max_sequence_length must be between 1 and 4096");
  for (const auto* layers : {&r.uncond_skip_layers, &r.slg_layers})
    for (const int layer : *layers)
      if (layer < 0 || layer >= kLayers) throw std::invalid_argument("skipped layers must be between 0 and 41");
  GraphCancellation stop({m.backend}, cancel);
  Phases phases;
  const int64_t columns = r.width / 16, rows = r.height / 16, image = columns * rows;
  const bool guided = r.guidance_scale != 1.0f;
  bool paired = false;
#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
  paired = guided && m.pager && !m.gpu &&
           std::all_of(m.transformer.blocks.begin(), m.transformer.blocks.end(), [](const Block& block) {
             const std::array matrices{block.q, block.k, block.v, block.o, block.up_gate, block.down};
             return std::all_of(matrices.begin(), matrices.end(),
                                [](const ggml_tensor* weight) { return weight->type == GGML_TYPE_F32; });
           });
#endif
  if (paired && std::getenv("MM_MOSS_PHASES"))
    std::fprintf(stderr, "moss-image computes both guidance branches while each paged block is resident\n");
  const auto positive = m.encode(tokenize(r.prompt, r.max_sequence_length), cancel);
  std::vector<float> negative;
  if (guided) negative = m.encode(tokenize(r.negative_prompt, r.max_sequence_length), cancel);
  phases.lap("text");

  std::vector<float> latent(size_t(image * kChannels));
  {
    auto planar = r.noise;
    if (planar.empty()) planar = qwen_image_21_noise(r.seed, {}, latent.size());
    if (planar.size() != latent.size()) throw std::invalid_argument("MOSS-Image noise size differs");
    for (int64_t c = 0; c < kChannels; ++c)
      for (int64_t t = 0; t < image; ++t) latent[size_t(t * kChannels + c)] = planar[size_t(c * image + t)];
  }
  const auto sigmas = moss_image_sigmas(r.steps);
  const int steps = int(sigmas.size()) - 1;
  if (progress) progress(0);
  for (int step = 0; step < steps; ++step) {
    if (cancel) cancel();
    const float at = float(step) / float(steps), timestep = sigmas[step] * 1000.0f;
    const bool active = r.slg_start <= at && at < r.slg_stop;
    const auto run = [&](const std::vector<float>& text, const std::vector<int>& skip) {
      return m.velocity(latent, columns, rows, timestep, text, skip);
    };
    std::vector<float> prediction, unconditional;
    if (paired) {
      const auto negative_skip = active ? std::span<const int>{r.uncond_skip_layers} : std::span<const int>{};
      const std::array prompts{Impl::Conditioning{positive, {}}, Impl::Conditioning{negative, negative_skip}};
      auto outputs = m.velocities(latent, columns, rows, timestep, prompts);
      prediction = std::move(outputs[0]);
      unconditional = std::move(outputs[1]);
    } else {
      prediction = run(positive, {});
    }
    std::vector<float> conditional;
    const bool extra = !r.slg_layers.empty() && r.slg_scale > 0 && active;
    if (extra) conditional = prediction;
    if (guided) {
      if (!paired) unconditional = run(negative, active ? r.uncond_skip_layers : std::vector<int>{});
      for (size_t i = 0; i < prediction.size(); ++i)
        prediction[i] = unconditional[i] + r.guidance_scale * (prediction[i] - unconditional[i]);
    }
    if (extra) {
      const auto skipped = run(positive, r.slg_layers);
      if (!guided) prediction = skipped;
      for (size_t i = 0; i < prediction.size(); ++i) prediction[i] += r.slg_scale * (conditional[i] - skipped[i]);
    }
    const float delta = sigmas[step + 1] - sigmas[step];
    for (size_t i = 0; i < latent.size(); ++i) latent[i] += delta * prediction[i];
    if (progress) progress(step + 1);
  }
  phases.lap("denoise");

  MossImageOutput result;
  result.width = r.width, result.height = r.height, result.steps = steps;
  result.latent.resize(latent.size());
  for (int64_t c = 0; c < kChannels; ++c)
    for (int64_t t = 0; t < image; ++t) result.latent[size_t(c * image + t)] = latent[size_t(t * kChannels + c)];
  if (cancel) cancel();
  result.rgb = m.decode(latent, r.width, r.height);
  phases.lap("vae");
  return result;
}

}  // namespace vc::media
