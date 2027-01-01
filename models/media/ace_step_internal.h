// What the ACE-Step planner (ace_step_lm.cc) and engine (ace_step.cc) share: graph helpers and the Qwen3 attention, which
// both write with fused attention so that a long song needs no score matrices.
#pragma once

#include "ace_step.h"
#include "qwen_image_tokenizer.h"
#include "single_stream_dit.h"

#include <cmath>
#include <string_view>

namespace vc::media::ace {

using dit::Context, dit::Weights, dit::context;

constexpr int kHead = 128;
constexpr float kEps = 1e-6f;

struct Attention {
  ggml_tensor *q, *k, *v, *out, *norm_q, *norm_k;
};

struct Mlp {
  ggml_tensor *gate, *up, *down;
};

struct Layer {
  ggml_tensor *norm1, *norm2;
  Attention self;
  Mlp mlp;
};

inline Attention attention_weights(Weights& w, const std::string& p) {
  return {w.at(p + "q_proj.weight"), w.at(p + "k_proj.weight"), w.at(p + "v_proj.weight"), w.at(p + "o_proj.weight"),
          w.at(p + "q_norm.weight"), w.at(p + "k_norm.weight")};
}

inline Mlp mlp_weights(Weights& w, const std::string& p) {
  return {w.at(p + "gate_proj.weight"), w.at(p + "up_proj.weight"), w.at(p + "down_proj.weight")};
}

// A Qwen3 layer under `p` (input_layernorm, self_attn, post_attention_layernorm, mlp).
inline Layer layer_weights(Weights& w, const std::string& p) {
  return {w.at(p + "input_layernorm.weight"), w.at(p + "post_attention_layernorm.weight"),
          attention_weights(w, p + "self_attn."), mlp_weights(w, p + "mlp.")};
}

inline ggml_tensor* norm(ggml_context* c, ggml_tensor* x, ggml_tensor* weight) {
  return ggml_mul(c, ggml_rms_norm(c, x, kEps), weight);
}

// weight x [width, tokens, batch] as one product: a batched matmul reads the weight once per batch on CUDA.
inline ggml_tensor* matmul(ggml_context* c, ggml_tensor* weight, ggml_tensor* x) {
  if (x->ne[2] == 1) return ggml_mul_mat(c, weight, x);
  auto* flat = ggml_mul_mat(c, weight, ggml_reshape_2d(c, x, x->ne[0], x->ne[1] * x->ne[2]));
  return ggml_reshape_3d(c, flat, flat->ne[0], x->ne[1], x->ne[2]);
}

inline ggml_tensor* mlp(ggml_context* c, const Mlp& m, ggml_tensor* x) {
  auto* gate = ggml_silu(c, matmul(c, m.gate, x));
  return matmul(c, m.down, ggml_mul(c, gate, matmul(c, m.up, x)));
}

// Heads of [width, tokens, batch] as [kHead, heads, tokens, batch].
inline ggml_tensor* split_heads(ggml_context* c, ggml_tensor* x) {
  return ggml_reshape_4d(c, x, kHead, x->ne[0] / kHead, x->ne[1], x->ne[2]);
}

// The half-split rotary embedding on [kHead, heads, tokens, batch]; cosine and sine are [kHead/2, 1, tokens].
inline ggml_tensor* rotate(ggml_context* c, ggml_tensor* x, ggml_tensor* cosine, ggml_tensor* sine) {
  const auto half = [&](int i) {
    return ggml_view_4d(c, x, kHead / 2, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], i * (kHead / 2) * x->nb[0]);
  };
  auto *low = half(0), *high = half(1);
  auto* left = ggml_sub(c, ggml_mul(c, low, cosine), ggml_mul(c, high, sine));
  auto* right = ggml_add(c, ggml_mul(c, high, cosine), ggml_mul(c, low, sine));
  return ggml_concat(c, left, right, 0);
}

// Query or key heads of [width, tokens, batch], normalised and rotated (cosine null: not rotated).
inline ggml_tensor* query_heads(ggml_context* c, ggml_tensor* weight, ggml_tensor* scale, ggml_tensor* x, ggml_tensor* cosine,
                                ggml_tensor* sine) {
  auto* h = norm(c, split_heads(c, matmul(c, weight, x)), scale);
  return cosine ? rotate(c, h, cosine, sine) : h;
}

// [kHead, heads, tokens, batch] to the attention's [kHead, tokens, heads, batch].
inline ggml_tensor* by_head(ggml_context* c, ggml_tensor* x, ggml_type type = GGML_TYPE_F32) {
  auto* out = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
  return type == GGML_TYPE_F32 ? out : ggml_cast(c, out, type);
}

// Attention of q [kHead, tokens, heads, batch] over k and v [kHead, keys, key heads, batch]; mask [keys, tokens, 1, batch]
// (0 or -infinity) or null. Returns [kHead * heads, tokens, batch].
inline ggml_tensor* attend(ggml_context* c, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask) {
  auto* out = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f / std::sqrt(float(kHead)), 0.0f, 0.0f);
  return ggml_reshape_3d(c, out, kHead * out->ne[1], out->ne[2], out->ne[3]);
}

// cos and sin of the positions first..first+count-1 with theta 1e6, [kHead/2 x count] each.
inline void rotary_table(int count, int first, std::vector<float>& cosine, std::vector<float>& sine) {
  cosine.resize(size_t(count) * kHead / 2);
  sine.resize(cosine.size());
  for (int i = 0; i < kHead / 2; ++i) {
    const double frequency = std::pow(1e6, -2.0 * i / kHead);
    for (int t = 0; t < count; ++t) {
      const auto angle = float((first + t) * frequency);
      cosine[size_t(t) * kHead / 2 + i] = std::cos(angle);
      sine[size_t(t) * kHead / 2 + i] = std::sin(angle);
    }
  }
}

inline ggml_tensor* input(ggml_context* c, ggml_type type, int64_t a, int64_t b = 1, int64_t d = 1, int64_t e = 1) {
  auto* tensor = ggml_new_tensor_4d(c, type, a, b, d, e);
  ggml_set_input(tensor);
  return tensor;
}

inline ggml_tensor* output(ggml_cgraph* graph, ggml_tensor* tensor) {
  ggml_set_output(tensor);
  ggml_build_forward_expand(graph, tensor);
  return tensor;
}

template <class T>
void set(ggml_tensor* tensor, const std::vector<T>& values) {
  if (values.size() * sizeof(T) != ggml_nbytes(tensor)) throw std::logic_error("ACE-Step input has the wrong size");
  ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

// Fused attention takes its mask as FP16.
inline void set_mask(ggml_tensor* tensor, const std::vector<float>& values) {
  std::vector<ggml_fp16_t> half(values.size());
  ggml_fp32_to_fp16_row(values.data(), half.data(), int64_t(values.size()));
  set(tensor, half);
}

inline std::vector<float> get(const ggml_tensor* tensor) {
  std::vector<float> values(size_t(ggml_nelements(tensor)));
  ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
  return values;
}

// One reusable graph allocator.
class Runner {
 public:
  explicit Runner(ggml_backend* backend)
      : backend(backend), allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {}
  ~Runner() { ggml_gallocr_free(allocator_); }
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;
  void allocate(ggml_cgraph* graph) {
    // The transformer's partial sums pass the FP16 range (65504) with F16 weights: accumulate those matmuls in FP32.
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      auto* node = ggml_graph_node(graph, i);
      if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F16) ggml_prec_set_acc(node, GGML_PREC_F32);
    }
    if (!ggml_gallocr_alloc_graph(allocator_, graph)) throw std::runtime_error("ACE-Step does not fit in the device memory");
  }
  void compute(ggml_cgraph* graph) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("ACE-Step graph execution failed");
  }
  // Frees the graph buffer.
  void release() {
    ggml_gallocr_free(allocator_);
    allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  }
  ggml_backend* const backend;

 private:
  ggml_gallocr* allocator_;
};

inline ggml_cgraph* graph(ggml_context* c) { return ggml_new_graph_custom(c, 16384, false); }

// What the planner decided, merged with the request.
struct Plan {
  std::string caption, language, keyscale, timesignature;
  int bpm = 0;
  double duration = 0;
  std::vector<int> codes;
};

class Planner {
 public:
  Planner(const std::filesystem::path& file, ggml_backend* backend);
  ~Planner();
  // Bytes of weights, loaded by load() and freed by release().
  size_t bytes() const;
  void load();
  void release();
  Plan plan(const AceStepRequest& request, const std::function<void()>& cancel, const std::function<void(int, int)>& progress);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media::ace
