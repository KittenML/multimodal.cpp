// The ZONOS3-Mini backbone: 11 layers of width 1024, Gated DeltaNet in nine and grouped-query attention in two
// (layers 3 and 7), a dense FFN then top-2 latent MoE, joined by Full AttnRes (every sublayer reads a learned softmax
// mix of all earlier sublayer outputs). One graph runs either a whole prompt (one stream) or one row of every stream.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "model.h"

namespace mm_zonos3 {
namespace {

constexpr float kEps = 1e-5f;
constexpr float kQkEps = 1e-6f;
constexpr int kGdnHeads = 4, kGdnDim = 128, kGdnInner = kGdnHeads * kGdnDim, kChannels = 3 * kGdnInner;
constexpr int kKernel = 4;
constexpr int kHeads = 16, kKvHeads = 4, kHeadDim = 32, kGroup = kHeads / kKvHeads;
constexpr int kSources = 2 * kLayers + 1;
constexpr float kSoftcap = 15.0f;

}  // namespace

struct Backbone::Layer {
  bool gdn = false;
  ggml_tensor *attn_norm, *ffn_norm, *attn_out;
  ggml_tensor *gdn_in, *gdn_norm, *a_log, *dt_bias, *conv;                  // Gated DeltaNet
  ggml_tensor *q, *k, *v, *temp, *gate;                                     // attention
  ggml_tensor *up, *down, *ffn_gate;                                        // dense FFN
  ggml_tensor *gate_exps, *up_exps, *down_exps, *latent_down, *latent_up;   // latent MoE
  ggml_tensor *router, *router_norm, *router_bias;
  ggml_tensor *state = nullptr, *history = nullptr, *keys = nullptr, *values = nullptr;  // per slot
};

struct Backbone::Call {
  Graph* graph = nullptr;
  ggml_context* c = nullptr;
  int n = 1;         // rows per stream
  int streams = 1;   // streams in slots [first_slot, first_slot + streams)
  int first_slot = 0;
  int columns() const { return n * streams; }
  int cached = 0;    // cache rows the attention reads
  std::vector<int32_t> positions;  // [columns]
  std::vector<float> mask;         // [cached, 4 n, 1, streams]
  ggml_tensor* pos = nullptr;
  ggml_tensor* masked = nullptr;
};

Backbone::Backbone(const Pack& pack, ggml_backend_t backend, int slots, int context)
    : pack_(pack), backend_(backend), slots_(slots), context_(context), position_(static_cast<size_t>(slots), 0),
      graph_(std::make_unique<Graph>(backend)),
      step_graph_(std::make_unique<Graph>(backend)), layers_(kLayers) {
  for (int i = 0; i < kLayers; ++i) {
    Layer& l = layers_[static_cast<size_t>(i)];
    const std::string p = "blk." + std::to_string(i) + ".";
    const auto at = [&](const char* name) { return pack.at(p + name); };
    l.attn_norm = at("attn_norm.weight");
    l.ffn_norm = at("ffn_norm.weight");
    l.attn_out = at("attn_output.weight");
    l.gdn = pack.find(p + "gdn_in.weight") != nullptr;
    if (l.gdn) {
      l.gdn_in = at("gdn_in.weight");
      l.gdn_norm = at("gdn_norm.weight");
      l.a_log = at("gdn_A_log");
      l.dt_bias = at("gdn_dt_bias");
      l.conv = at("gdn_conv.weight");
    } else {
      l.q = at("attn_q.weight");
      l.k = at("attn_k.weight");
      l.v = at("attn_v.weight");
      l.temp = at("attn_temp");
      l.gate = at("attn_gate.weight");
    }
    if (i == 0) {
      l.up = at("ffn_up.weight");
      l.ffn_gate = at("ffn_gate.weight");
      l.down = at("ffn_down.weight");
    } else {
      l.gate_exps = at("ffn_gate_exps.weight");
      l.up_exps = at("ffn_up_exps.weight");
      l.down_exps = at("ffn_down_exps.weight");
      l.latent_down = at("ffn_latent_down.weight");
      l.latent_up = at("ffn_latent_up.weight");
      l.router = at("router.weight");
      l.router_norm = at("router_norm.weight");
      l.router_bias = at("router_bias");
    }
  }
  reserve(1);
}

Backbone::~Backbone() = default;

// A slot's state is 10.5 MB (two KV caches of `context` rows and nine recurrences), so it is allocated when a stream
// first needs it: one user pays for one. The capacity doubles, and nothing changes if the allocation fails.
void Backbone::reserve(int streams) {
  if (streams <= capacity_) return;
  const int capacity = std::min(slots_, std::max(streams, 2 * capacity_));
  auto state = std::make_unique<State>(backend_);
  std::vector<Layer> layers = layers_;
  for (Layer& l : layers) {
    if (l.gdn) {
      l.state = state->add(kGdnDim, kGdnDim, kGdnHeads, capacity);
      l.history = state->add(kChannels, kKernel - 1, capacity);
    } else {
      l.keys = state->add(kHeadDim, context_, kKvHeads, capacity);
      l.values = state->add(kHeadDim, context_, kKvHeads, capacity);
    }
  }
  state->allocate();
  // The slot is every tensor's last dimension, so the old state is the start of the new one.
  std::vector<uint8_t> data;
  for (size_t i = 0; capacity_ && i < layers_.size(); ++i)
    for (auto field : {&Layer::state, &Layer::history, &Layer::keys, &Layer::values}) {
      const ggml_tensor* from = layers_[i].*field;
      if (!from) continue;
      data.resize(ggml_nbytes(from));
      ggml_backend_tensor_get(from, data.data(), 0, data.size());
      ggml_backend_tensor_set(layers[i].*field, data.data(), 0, data.size());
    }
  step_call_.reset();  // it reads the old state
  layers_ = std::move(layers);
  state_ = std::move(state);
  capacity_ = capacity;
}

// Gated DeltaNet: a causal depthwise convolution (kernel 4) over q, k, v, then the gated delta-rule recurrence, which
// ggml has as one op (state [value, key] per head), then a per-head RMS norm and a SiLU output gate.
ggml_tensor* Backbone::gdn(Call& call, int layer, ggml_tensor* x) {
  ggml_context* c = call.c;
  const Layer& l = layers_[static_cast<size_t>(layer)];
  const int n = call.n, s = call.streams, columns = call.columns();
  ggml_tensor* proj = ggml_mul_mat(c, l.gdn_in, x);  // [2056, columns]: qkv, z, decay gate, beta
  const auto part = [&](int64_t offset, int64_t width) {
    return ggml_cont(c, ggml_view_2d(c, proj, width, columns, proj->nb[1], static_cast<size_t>(offset) * proj->nb[0]));
  };
  ggml_tensor* qkv = ggml_reshape_3d(c, part(0, kChannels), kChannels, n, s);
  ggml_tensor* history = ggml_view_3d(c, l.history, kChannels, kKernel - 1, s, l.history->nb[1], l.history->nb[2],
                                      static_cast<size_t>(call.first_slot) * l.history->nb[2]);
  ggml_tensor* sequence = ggml_concat(c, history, qkv, 1);  // [channels, 3 + n, streams]
  ggml_tensor* conv = nullptr;
  for (int j = 0; j < kKernel; ++j) {  // weight 0 is the oldest input
    ggml_tensor* window = ggml_view_3d(c, sequence, kChannels, n, s, sequence->nb[1], sequence->nb[2],
                                       static_cast<size_t>(j) * sequence->nb[1]);
    ggml_tensor* term = ggml_mul(c, ggml_cont(c, window),
                                 ggml_view_1d(c, l.conv, kChannels, static_cast<size_t>(j) * l.conv->nb[1]));
    conv = conv ? ggml_add(c, conv, term) : term;
  }
  ggml_tensor* last = ggml_view_3d(c, sequence, kChannels, kKernel - 1, s, sequence->nb[1], sequence->nb[2],
                                   static_cast<size_t>(n) * sequence->nb[1]);
  ggml_tensor* kept = ggml_cpy(c, ggml_cont(c, last), history);
  ggml_tensor* active = ggml_reshape_2d(c, ggml_silu(c, conv), kChannels, columns);
  const auto head = [&](int64_t offset) {
    ggml_tensor* view = ggml_view_2d(c, active, kGdnInner, columns, active->nb[1],
                                     static_cast<size_t>(offset) * active->nb[0]);
    return ggml_reshape_4d(c, ggml_cont(c, view), kGdnDim, kGdnHeads, n, s);
  };
  // q / sqrt(sum q^2 + 1e-6): the RMS norm divides by the root of the mean, so scale by 1 / sqrt(128)
  const float unit = 1.0f / std::sqrt(static_cast<float>(kGdnDim));
  ggml_tensor* q = ggml_scale(c, ggml_rms_norm(c, head(0), kQkEps / kGdnDim), unit);
  ggml_tensor* k = ggml_scale(c, ggml_rms_norm(c, head(kGdnInner), kQkEps / kGdnDim), unit);
  ggml_tensor* v = head(2 * kGdnInner);
  // log decay = -exp(A_log) * softplus(a + dt_bias)
  ggml_tensor* log_decay = ggml_mul(c, ggml_softplus(c, ggml_add(c, part(kChannels + kGdnInner, kGdnHeads), l.dt_bias)),
                                    ggml_scale(c, ggml_exp(c, l.a_log), -1.0f));
  ggml_tensor* beta = ggml_sigmoid(c, part(kChannels + kGdnInner + kGdnHeads, kGdnHeads));
  ggml_tensor* state = ggml_view_4d(c, l.state, kGdnDim, kGdnDim, kGdnHeads, s, l.state->nb[1], l.state->nb[2],
                                    l.state->nb[3], static_cast<size_t>(call.first_slot) * l.state->nb[3]);
  ggml_tensor* result = ggml_gated_delta_net_ext(c, q, k, v, ggml_reshape_4d(c, log_decay, 1, kGdnHeads, n, s),
                                                 ggml_reshape_4d(c, beta, 1, kGdnHeads, n, s), state, nullptr, nullptr,
                                                 nullptr, nullptr, false);
  // the result packs the outputs [512, columns] and then the new state
  ggml_tensor* next = ggml_view_4d(c, result, kGdnDim, kGdnDim, kGdnHeads, s, l.state->nb[1], l.state->nb[2],
                                   l.state->nb[3], static_cast<size_t>(columns) * result->nb[1]);
  call.graph->keep(kept);
  call.graph->keep(ggml_cpy(c, next, state));
  ggml_tensor* recurrent = ggml_view_2d(c, result, kGdnInner, columns, result->nb[1], 0);
  ggml_tensor* per_head = ggml_reshape_3d(c, recurrent, kGdnDim, kGdnHeads, columns);
  ggml_tensor* normal = ggml_mul(c, ggml_rms_norm(c, per_head, kEps), l.gdn_norm);
  ggml_tensor* z = ggml_silu(c, part(kChannels, kGdnInner));
  return ggml_mul_mat(c, l.attn_out, ggml_mul(c, ggml_reshape_2d(c, normal, kGdnInner, columns), z));
}

// Grouped-query attention (16 query heads on 4 key/value heads) with RoPE, RMS-normed q and k, a learned temperature
// per head on q and a sigmoid output gate per head.
ggml_tensor* Backbone::attention(Call& call, int layer, ggml_tensor* x) {
  ggml_context* c = call.c;
  const Layer& l = layers_[static_cast<size_t>(layer)];
  const int n = call.n, s = call.streams, columns = call.columns();
  ggml_tensor* gate = ggml_sigmoid(c, ggml_mul_mat(c, l.gate, x));  // [16, columns]
  ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, l.q, x), kHeadDim, kHeads, columns);
  q = ggml_mul(c, ggml_rms_norm(c, q, kQkEps), ggml_reshape_3d(c, ggml_abs(c, l.temp), 1, kHeads, 1));
  q = ggml_rope(c, q, call.pos, kHeadDim, 0);
  ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, l.k, x), kHeadDim, kKvHeads, columns);
  k = ggml_rope(c, ggml_rms_norm(c, k, kQkEps), call.pos, kHeadDim, 0);
  ggml_tensor* v = ggml_reshape_3d(c, ggml_mul_mat(c, l.v, x), kHeadDim, kKvHeads, columns);

  // Writes [dim, kv heads, n * streams] at each stream's position of the KV cache. The position is an input tensor
  // (set_rows), not an offset in the graph, so ggml-cuda can replay the captured decode step.
  const auto write = [&](ggml_tensor* cache, ggml_tensor* rows) {
    ggml_tensor* at = ggml_view_4d(c, cache, kHeadDim, context_, kKvHeads, s, cache->nb[1], cache->nb[2], cache->nb[3],
                                   static_cast<size_t>(call.first_slot) * cache->nb[3]);
    ggml_tensor* block = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, rows, kHeadDim, kKvHeads, n, s), 0, 2, 1, 3));
    ggml_tensor* after = ggml_set_rows(c, at, block, ggml_reshape_3d(c, call.pos, n, 1, s));
    return ggml_view_4d(c, after, kHeadDim, call.cached, kKvHeads, s, after->nb[1], after->nb[2], after->nb[3], 0);
  };
  ggml_tensor* keys = write(l.keys, k);
  ggml_tensor* values = write(l.values, v);

  ggml_tensor* grouped;  // [dim, 4 n, kv heads, streams], query head h = kv * 4 + j
  if (n == 1) {
    grouped = ggml_reshape_4d(c, q, kHeadDim, kGroup, kKvHeads, s);
  } else {
    ggml_tensor* split = ggml_reshape_4d(c, q, kHeadDim, kGroup, kKvHeads, n);
    grouped = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, split, 0, 1, 3, 2)), kHeadDim, kGroup * n, kKvHeads, 1);
  }
  ggml_tensor* scores = ggml_scale(c, ggml_mul_mat(c, keys, grouped), 1.0f / std::sqrt(static_cast<float>(kHeadDim)));
  ggml_tensor* weights = ggml_soft_max(c, ggml_add(c, scores, call.masked));  // [cached, 4 n, kv heads, streams]
  ggml_tensor* out = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, values, 1, 0, 2, 3)), weights);
  if (n > 1) {
    ggml_tensor* split = ggml_reshape_4d(c, out, kHeadDim, kGroup, n, kKvHeads);
    out = ggml_cont(c, ggml_permute(c, split, 0, 1, 3, 2));
  }
  out = ggml_mul(c, ggml_reshape_3d(c, out, kHeadDim, kHeads, columns), ggml_reshape_3d(c, gate, 1, kHeads, columns));
  return ggml_mul_mat(c, l.attn_out, ggml_reshape_2d(c, out, kHeadDim * kHeads, columns));
}

// Layer 0: a dense SwiGLU. Layers 1-10: down to a 256-wide latent, the two experts of 64 with the highest balanced
// router logit (weighted by a softmax over their raw logits), and back up.
ggml_tensor* Backbone::feed_forward(Call& call, int layer, ggml_tensor* x) {
  ggml_context* c = call.c;
  const Layer& l = layers_[static_cast<size_t>(layer)];
  if (layer == 0) {
    ggml_tensor* hidden = ggml_mul(c, ggml_mul_mat(c, l.up, x), ggml_silu(c, ggml_mul_mat(c, l.ffn_gate, x)));
    return ggml_mul_mat(c, l.down, hidden);
  }
  const int columns = call.columns();
  ggml_tensor* logits = ggml_mul_mat(c, l.router, ggml_mul(c, ggml_rms_norm(c, x, kEps), l.router_norm));
  ggml_tensor* ids = ggml_top_k(c, ggml_sub(c, logits, l.router_bias), 2);  // [2, columns]
  ggml_tensor* picked = ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, logits->ne[0], columns), ids);
  ggml_tensor* weight = ggml_soft_max(c, ggml_reshape_2d(c, picked, 2, columns));
  ggml_tensor* latent = ggml_reshape_3d(c, ggml_mul_mat(c, l.latent_down, x), l.gate_exps->ne[0], 1, columns);
  ggml_tensor* gate = ggml_mul_mat_id(c, l.gate_exps, latent, ids);  // [1536, 2, columns]
  ggml_tensor* up = ggml_mul_mat_id(c, l.up_exps, latent, ids);
  ggml_tensor* out = ggml_mul_mat_id(c, l.down_exps, ggml_mul(c, ggml_silu(c, gate), up), ids);  // [256, 2, columns]
  out = ggml_mul(c, out, ggml_reshape_3d(c, weight, 1, 2, columns));
  ggml_tensor* first = ggml_view_2d(c, out, out->ne[0], columns, out->nb[2], 0);
  ggml_tensor* second = ggml_view_2d(c, out, out->ne[0], columns, out->nb[2], out->nb[1]);
  return ggml_mul_mat(c, l.latent_up, ggml_add(c, ggml_cont(c, first), ggml_cont(c, second)));
}

// Embedded rows [1024, columns] -> the final mixed, normed hidden rows.
ggml_tensor* Backbone::forward(Call& call, ggml_tensor* x) {
  ggml_context* c = call.c;
  const int columns = call.columns();
  call.pos = call.graph->input(GGML_TYPE_I32, {columns}, call.positions.data());
  call.masked = call.graph->input(GGML_TYPE_F32, {call.cached, kGroup * call.n, 1, call.streams}, call.mask.data());
  ggml_tensor* queries = pack_.at("attnres_q.weight");  // [1024, 23]

  // Full AttnRes keeps every sublayer output: `bank` [sources, dim, columns] for the mix (ggml multiplies over the
  // first dimension) and `keys` [dim, sources, columns] for the scores.
  ggml_tensor* bank = ggml_new_tensor_3d(c, GGML_TYPE_F32, kSources, kDim, columns);
  ggml_tensor* keys = ggml_new_tensor_3d(c, GGML_TYPE_F32, kDim, kSources, columns);
  int count = 0;
  const auto append = [&](ggml_tensor* source) {
    bank = ggml_set_inplace(c, bank, ggml_reshape_3d(c, source, 1, kDim, columns), bank->nb[1], bank->nb[2],
                            ggml_nbytes(bank), static_cast<size_t>(count) * bank->nb[0]);
    keys = ggml_set_inplace(c, keys, ggml_reshape_3d(c, ggml_rms_norm(c, source, kEps), kDim, 1, columns), keys->nb[1],
                            keys->nb[2], ggml_nbytes(keys), static_cast<size_t>(count) * keys->nb[1]);
    ++count;
  };
  const auto mix = [&](int query) {
    ggml_tensor* row = ggml_view_2d(c, queries, kDim, 1, queries->nb[1], static_cast<size_t>(query) * queries->nb[1]);
    ggml_tensor* seen = ggml_view_3d(c, keys, kDim, count, columns, keys->nb[1], keys->nb[2], 0);
    ggml_tensor* weight = ggml_soft_max(c, ggml_reshape_2d(c, ggml_mul_mat(c, row, seen), count, columns));
    ggml_tensor* held = ggml_view_3d(c, bank, count, kDim, columns, bank->nb[1], bank->nb[2], 0);
    return ggml_reshape_2d(c, ggml_mul_mat(c, held, ggml_reshape_3d(c, weight, count, 1, columns)), kDim, columns);
  };

  append(ggml_rms_norm(c, x, kEps));
  for (int i = 0; i < kLayers; ++i) {
    const Layer& l = layers_[static_cast<size_t>(i)];
    ggml_tensor* h = ggml_mul(c, ggml_rms_norm(c, mix(2 * i), kEps), l.attn_norm);
    append(l.gdn ? gdn(call, i, h) : attention(call, i, h));
    h = ggml_mul(c, ggml_rms_norm(c, mix(2 * i + 1), kEps), l.ffn_norm);
    append(feed_forward(call, i, h));
  }
  return ggml_mul(c, ggml_rms_norm(c, mix(kSources - 1), kEps), pack_.at("output_norm.weight"));
}

void Backbone::output(Call& call, ggml_tensor* hidden, std::vector<float>& logits) {
  ggml_context* c = call.c;
  ggml_tensor* out = ggml_mul_mat(c, pack_.at("output.weight"), hidden);  // [10 * 4098, rows]
  out = ggml_scale(c, ggml_tanh(c, ggml_scale(c, out, 1.0f / kSoftcap)), kSoftcap);
  call.graph->output(out, &logits);
}

bool Backbone::prefill(int slot, const Prompt& prompt, std::vector<float>& logits, const std::function<bool()>& stop) {
  const int n = prompt.length();
  if (n > context_) throw std::invalid_argument("the prompt is longer than the model context");
  if (slot >= slots_) throw std::invalid_argument("bad stream slot");
  reserve(slot + 1);
  position_[static_cast<size_t>(slot)] = 0;
  for (Layer& l : layers_) {
    if (!l.gdn) continue;
    ggml_backend_tensor_memset(l.state, 0, static_cast<size_t>(slot) * l.state->nb[3], l.state->nb[3]);
    ggml_backend_tensor_memset(l.history, 0, static_cast<size_t>(slot) * l.history->nb[2], l.history->nb[2]);
  }
  const size_t m = prompt.rows.size();
  const int prefix = n - static_cast<int>(m);  // the speaker and condition rows
  std::vector<int32_t> ids(kColumns * m);
  for (size_t t = 0; t < m; ++t)
    for (int cb = 0; cb < kColumns; ++cb) ids[static_cast<size_t>(cb) * m + t] = prompt.rows[t][static_cast<size_t>(cb)];

  // A long prompt goes in as chunks that continue each other through the KV cache and the recurrent state: the
  // attention scores hold a chunk's rows times all rows so far, which for 3,500 rows at once is 1.6 GB.
  constexpr int kChunk = 512;
  for (int start = 0; start < n; start += kChunk) {
    if (start && stop && stop()) return false;
    const int count = std::min(kChunk, n - start);
    Call call;
    call.graph = graph_.get();
    call.c = call.graph->begin();
    call.n = count;
    call.first_slot = slot;
    call.cached = std::min(context_, (start + count + 255) / 256 * 256);
    call.positions.resize(static_cast<size_t>(count));
    for (int t = 0; t < count; ++t) call.positions[static_cast<size_t>(t)] = start + t;
    call.mask.assign(static_cast<size_t>(call.cached) * kGroup * count, 0.0f);
    for (int t = 0; t < count; ++t)
      for (int j = 0; j < kGroup; ++j)
        std::fill_n(call.mask.begin() +
                        static_cast<ptrdiff_t>(static_cast<size_t>(t * kGroup + j) * call.cached + start + t + 1),
                    call.cached - start - t - 1, -std::numeric_limits<float>::infinity());

    // [speaker][conditions][text and silence rows], each summed embedding replaced by its special row
    ggml_context* c = call.c;
    ggml_tensor* x = nullptr;
    const auto add_rows = [&](ggml_tensor* rows) { x = x ? ggml_concat(c, x, rows, 1) : rows; };
    if (!start) {
      if (!prompt.speaker.empty()) {
        ggml_tensor* embedding = call.graph->input(GGML_TYPE_F32, {kSpeakerDim, 1}, prompt.speaker.data());
        add_rows(
            ggml_add(c, ggml_mul_mat(c, pack_.at("speaker_proj.weight"), embedding), pack_.at("speaker_proj.bias")));
      }
      for (int i = 0; i < 3; ++i) {
        ggml_tensor* id = call.graph->input(GGML_TYPE_I32, {1}, &prompt.buckets[static_cast<size_t>(i)]);
        add_rows(ggml_get_rows(c, pack_.at("cond_embd." + std::to_string(i) + ".weight"), id));
      }
    }
    const int first = std::max(start - prefix, 0), rows = start + count - prefix - first;
    ggml_tensor* sum = nullptr;
    for (int cb = 0; cb < kColumns; ++cb) {
      ggml_tensor* table =
          pack_.at(cb < kCodebooks ? "audio_embd." + std::to_string(cb) + ".weight" : "text_embd.weight");
      ggml_tensor* column = call.graph->input(GGML_TYPE_I32, {rows}, ids.data() + cb * m + first);
      ggml_tensor* embedded = ggml_get_rows(c, table, column);
      sum = sum ? ggml_add(c, sum, embedded) : embedded;
    }
    add_rows(sum);
    ggml_tensor* hidden = forward(call, x);
    // Every chunk asks for its last row's logits, which makes the whole chunk run; the last one's are the result.
    output(call, ggml_view_2d(c, hidden, kDim, 1, hidden->nb[1], static_cast<size_t>(count - 1) * hidden->nb[1]),
           logits);
    call.graph->run();
  }
  position_[static_cast<size_t>(slot)] += n;
  return true;
}

void Backbone::step(std::span<const std::array<int32_t, kColumns>> rows, std::vector<float>& logits,
                    const std::function<void()>& meanwhile) {
  const int s = static_cast<int>(rows.size());
  if (s < 1 || s > slots_) throw std::invalid_argument("bad stream count");
  int longest = 0;
  for (int b = 0; b < s; ++b) longest = std::max(longest, position_[static_cast<size_t>(b)] + 1);
  if (longest > context_) throw std::invalid_argument("the stream is longer than the model context");
  const int cached = std::min(context_, (longest + 255) / 256 * 256);
  if (!step_call_ || step_call_->streams != s || step_call_->cached != cached) {
    step_call_.reset();
    auto built = std::make_unique<Call>();
    Call& call = *built;
    call.graph = step_graph_.get();
    call.c = call.graph->begin();
    call.streams = s;
    call.cached = cached;
    call.positions.assign(static_cast<size_t>(s), 0);
    call.mask.assign(static_cast<size_t>(cached) * kGroup * s, 0.0f);
    step_ids_.assign(static_cast<size_t>(kColumns) * s, 0);
    ggml_context* c = call.c;
    ggml_tensor* sum = nullptr;
    for (int cb = 0; cb < kColumns; ++cb) {
      ggml_tensor* table = pack_.at(cb < kCodebooks ? "audio_embd." + std::to_string(cb) + ".weight" : "text_embd.weight");
      ggml_tensor* column = call.graph->input(GGML_TYPE_I32, {s}, step_ids_.data() + static_cast<size_t>(cb) * s);
      ggml_tensor* embedded = ggml_get_rows(c, table, column);
      sum = sum ? ggml_add(c, sum, embedded) : embedded;
    }
    output(call, forward(call, sum), step_logits_);
    call.graph->build();
    step_call_ = std::move(built);
  }
  // Only the inputs change from step to step, and the graph reads them from these buffers.
  Call& call = *step_call_;
  std::fill(call.mask.begin(), call.mask.end(), 0.0f);
  for (int b = 0; b < s; ++b) {
    const int position = position_[static_cast<size_t>(b)];
    call.positions[static_cast<size_t>(b)] = position;
    for (int j = 0; j < kGroup; ++j)
      std::fill_n(call.mask.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b * kGroup + j) * cached + position + 1),
                  cached - position - 1, -std::numeric_limits<float>::infinity());
    for (int cb = 0; cb < kColumns; ++cb)
      step_ids_[static_cast<size_t>(cb) * s + b] = rows[static_cast<size_t>(b)][static_cast<size_t>(cb)];
  }
  call.graph->compute(meanwhile);
  logits.swap(step_logits_);
  for (int b = 0; b < s; ++b) ++position_[static_cast<size_t>(b)];
}

void Backbone::move(int from, int to) {
  ggml_context* c = graph_->begin();
  const size_t a = static_cast<size_t>(from), b = static_cast<size_t>(to);
  const int length = position_[a];
  for (Layer& l : layers_) {
    if (l.gdn) {
      const auto state = [&](size_t slot) {
        return ggml_view_3d(c, l.state, kGdnDim, kGdnDim, kGdnHeads, l.state->nb[1], l.state->nb[2], slot * l.state->nb[3]);
      };
      const auto history = [&](size_t slot) {
        return ggml_view_2d(c, l.history, kChannels, kKernel - 1, l.history->nb[1], slot * l.history->nb[2]);
      };
      graph_->keep(ggml_cpy(c, state(a), state(b)));
      graph_->keep(ggml_cpy(c, history(a), history(b)));
    } else if (length > 0) {
      for (ggml_tensor* cache : {l.keys, l.values}) {
        const auto rows = [&](size_t slot) {
          return ggml_view_3d(c, cache, kHeadDim, length, kKvHeads, cache->nb[1], cache->nb[2], slot * cache->nb[3]);
        };
        graph_->keep(ggml_cpy(c, rows(a), rows(b)));
      }
    }
  }
  graph_->run();
  position_[b] = length;
}

}  // namespace mm_zonos3
