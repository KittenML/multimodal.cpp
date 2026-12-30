#include "lm_graph.h"

#include "graph_weights.h"

#include <ggml.h>

#include <stdexcept>
#include <string>

namespace mm_pokka {
namespace {

using detail::linear;
using detail::project;
using detail::projection_weights;
using detail::tensor;

constexpr int64_t kWidth = 640;
constexpr int64_t kLatentWidth = 32;
constexpr int64_t kFfnWidth = 1920;
constexpr int64_t kHeadWidth = 64;
constexpr int64_t kHeads = kWidth / kHeadWidth;
constexpr int64_t kKvHeads = 2;
constexpr int64_t kKvWidth = kKvHeads * kHeadWidth;
constexpr int64_t kVocabulary = 12160;
constexpr float kAttentionScale = 0.125f;

bool matrix(const ggml_tensor* x, ggml_type type, int64_t width, int64_t rows) {
  return x && x->type == type && x->ne[0] == width && x->ne[1] == rows && x->ne[2] == 1 && x->ne[3] == 1;
}

ggml_tensor* rms_norm(ggml_context* graph, ggml_context* weights, ggml_tensor* x, const std::string& name) {
  return ggml_mul(graph, ggml_rms_norm(graph, x, 1.0e-6f), tensor(weights, name, x->ne[0]));
}

ggml_tensor* slice(ggml_context* graph, ggml_tensor* rows, int64_t start, int64_t width) {
  return ggml_view_2d(graph, rows, width, rows->ne[1], rows->nb[1], start * rows->nb[0]);
}

ggml_tensor* head_major(ggml_context* graph, ggml_tensor* rows) {
  return ggml_permute(graph, rows, 0, 2, 1, 3);
}

ggml_tensor* cache_span(ggml_context* graph, ggml_tensor* cache, int64_t start, int64_t count) {
  return ggml_view_3d(graph, cache, kHeadWidth, count, kKvHeads, cache->nb[1], cache->nb[2], start * cache->nb[1]);
}

ggml_tensor* rotate(ggml_context* graph, ggml_context* weights, ggml_tensor* rows, ggml_tensor* positions,
                    const std::string& norm) {
  auto* heads = ggml_reshape_3d(graph, ggml_cont(graph, rows), kHeadWidth, rows->ne[0] / kHeadWidth, rows->ne[1]);
  heads = rms_norm(graph, weights, heads, norm);
  // Pokka rotates adjacent components, over the full head width.
  return ggml_rope_ext(graph, heads, positions, nullptr, kHeadWidth, GGML_ROPE_TYPE_NORMAL, 0,
                       10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

ggml_tensor* attend(ggml_context* graph, ggml_tensor* queries, ggml_tensor* keys, ggml_tensor* values) {
  auto* q = ggml_cont(graph, head_major(graph, queries));
  auto* k = ggml_cont(graph, keys);
  auto* v = ggml_cont(graph, ggml_transpose(graph, values));
  auto* scores = ggml_soft_max(graph, ggml_scale(graph, project(graph, k, q), kAttentionScale));
  auto* attended = ggml_cont(graph, head_major(graph, project(graph, v, scores)));
  return ggml_reshape_2d(graph, attended, kWidth, queries->ne[2]);
}

ggml_tensor* transformer(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights, const LmCache& cache,
                         ggml_tensor* x, ggml_tensor* positions, int64_t used, bool prefix) {
  ggml_tensor* first_values = nullptr;
  const auto frames = x->ne[1];
  const auto seen = used + frames;
  for (int layer = 0; layer < LmCache::kLayers; ++layer) {
    const auto name = "lm.block." + std::to_string(layer);
    const auto attention_name = name + ".self_attn";
    auto* h = rms_norm(graph, weights, x, name + ".norm1.weight");
    auto* w = projection_weights(weights, attention_name + ".in_proj.weight", kWidth, 2 * (kWidth + kKvWidth));
    auto* qgkv = project(graph, w, h);
    auto* k = rotate(graph, weights, slice(graph, qgkv, 2 * kWidth, kKvWidth), positions,
                     attention_name + ".k_norm.weight");
    auto* value_rows = ggml_cont(graph, slice(graph, qgkv, 2 * kWidth + kKvWidth, kKvWidth));
    auto* values = ggml_reshape_3d(graph, value_rows, kHeadWidth, kKvHeads, frames);
    if (layer == 0) {
      first_values = values;
    } else {
      auto* mix = ggml_sigmoid(graph, tensor(weights, attention_name + ".v_res_logit", kKvHeads));
      mix = ggml_reshape_3d(graph, mix, 1, kKvHeads, 1);
      auto* current_gain = ggml_scale_bias(graph, mix, -1.0f, 1.0f);
      values = ggml_add(graph, ggml_mul(graph, values, current_gain), ggml_mul(graph, first_values, mix));
    }
    auto* keys_slot = cache_span(graph, cache.keys[layer], used, frames);
    auto* values_slot = cache_span(graph, cache.values[layer], used, frames);
    ggml_build_forward_expand(execution, ggml_cpy(graph, head_major(graph, k), keys_slot));
    ggml_build_forward_expand(execution, ggml_cpy(graph, head_major(graph, values), values_slot));

    if (prefix && layer + 1 == LmCache::kLayers) break;
    auto* q = rotate(graph, weights, slice(graph, qgkv, 0, kWidth), positions, attention_name + ".q_norm.weight");
    auto* a = attend(graph, q, cache_span(graph, cache.keys[layer], 0, seen),
                     cache_span(graph, cache.values[layer], 0, seen));
    auto* gate = ggml_sigmoid(graph, ggml_cont(graph, slice(graph, qgkv, kWidth, kWidth)));
    auto* o = projection_weights(weights, attention_name + ".out_proj.weight", kWidth, kWidth);
    a = project(graph, o, ggml_mul(graph, a, gate));
    x = ggml_add(graph, x, rms_norm(graph, weights, a, name + ".norm1_post.weight"));

    h = rms_norm(graph, weights, x, name + ".norm2.weight");
    auto* expansion = projection_weights(weights, name + ".linear1.weight", kWidth, 2 * kFfnWidth);
    h = project(graph, expansion, h);
    auto* active = ggml_silu(graph, ggml_cont(graph, slice(graph, h, 0, kFfnWidth)));
    auto* reduce = projection_weights(weights, name + ".linear2.weight", kFfnWidth, kWidth);
    h = project(graph, reduce, ggml_mul(graph, active, slice(graph, h, kFfnWidth, kFfnWidth)));
    x = ggml_add(graph, x, rms_norm(graph, weights, h, name + ".norm2_post.weight"));
  }
  return x;
}

}  // namespace

LmCache make_lm_cache(ggml_context* cache_context, int64_t capacity) {
  if (capacity < 1) throw std::invalid_argument("Pokka Mini LM cache capacity must be positive");
  LmCache result;
  result.capacity = capacity;
  for (int layer = 0; layer < LmCache::kLayers; ++layer) {
    result.keys[layer] = ggml_new_tensor_3d(cache_context, GGML_TYPE_F32, kHeadWidth, capacity, kKvHeads);
    result.values[layer] = ggml_new_tensor_3d(cache_context, GGML_TYPE_F32, kHeadWidth, capacity, kKvHeads);
  }
  return result;
}

ggml_tensor* build_lm_prefill(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights,
                             const LmCache& cache, ggml_tensor* positions, ggml_tensor* tokens, ggml_tensor* voice) {
  if (!tokens || !voice || !matrix(tokens, GGML_TYPE_I32, tokens->ne[0], 1)
      || !matrix(voice, GGML_TYPE_F32, kLatentWidth, voice->ne[1]) || voice->ne[1] < 1 || tokens->ne[0] < 1) {
    throw std::invalid_argument("Pokka prefix needs int32 tokens and float32 voice latents");
  }
  const int64_t length = 1 + voice->ne[1] + tokens->ne[0];
  if (length > cache.capacity || !matrix(positions, GGML_TYPE_I32, length, 1)) {
    throw std::invalid_argument("Pokka prefix positions exceed the cache or do not match the prefix size");
  }

  auto* start = tensor(weights, "lm.bos_before_voice", kWidth);
  auto* speaker = project(graph, tensor(weights, "lm.speaker_proj_weight", kLatentWidth, kWidth), voice);
  auto* embedding = projection_weights(weights, "lm.conditioner.embed.weight", kWidth, kVocabulary + 1);
  if (embedding->type == GGML_TYPE_Q8_0) throw std::runtime_error("Pokka Mini requires an F32 or F16 embedding table");
  auto* text = ggml_get_rows(graph, embedding, tokens);
  // The dense publisher CPU loader and the peer round each embedding row to F16.
  if (embedding->type == GGML_TYPE_F32) text = ggml_cast(graph, ggml_cast(graph, text, GGML_TYPE_F16), GGML_TYPE_F32);
  auto* prefix = ggml_concat(graph, ggml_concat(graph, start, speaker, 1), text, 1);
  transformer(graph, execution, weights, cache, prefix, positions, 0, true);
  return prefix;
}

LmStep build_lm_step(ggml_context* graph, ggml_cgraph* execution, ggml_context* weights,
                    const LmCache& cache, int64_t used, ggml_tensor* position, ggml_tensor* previous) {
  if (used < 1 || used >= cache.capacity || !matrix(position, GGML_TYPE_I32, 1, 1)
      || (previous && !matrix(previous, GGML_TYPE_F32, kLatentWidth, 1))) {
    throw std::invalid_argument("Pokka decode requires an available cache slot and a valid position and latent");
  }

  auto* latent = previous ? previous : tensor(weights, "lm.bos_emb", kLatentWidth);
  auto* x = project(graph, tensor(weights, "lm.input_linear.weight", kLatentWidth, kWidth), latent);
  x = transformer(graph, execution, weights, cache, x, position, used, false);
  auto* conditioning = rms_norm(graph, weights, x, "lm.out_norm.weight");
  return {conditioning, linear(graph, weights, conditioning, "lm.out_eos", 1)};
}

}  // namespace mm_pokka
