// The text-semantic LM (28 causal layers), the residual LM (8, no RoPE), the local encoder and the local diffusion
// transformer (12 non-causal layers each), all the same block: RMSNorm, attention (16 heads over 2 KV heads, head size
// 128), RMSNorm, SwiGLU. One graph makes a batch of patches and advances both LMs over them.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "model.h"

namespace mm_voxcpm2 {
namespace {

constexpr float kEps = 1e-5f;
constexpr float kRopeBase = 10000.0f;
constexpr int kRopeContext = 32768;
constexpr int kFsqScale = 9;
constexpr int kChunk = 512;    // prompt positions per graph
constexpr int kRound = 256;    // KV rows attended over: a multiple, so a decode graph is built once for a while
constexpr int kDitTokens = 11; // two conditioning vectors, the time, four previous and four noisy frames

ggml_tensor* view3(ggml_context* c, ggml_tensor* a, int64_t n0, int64_t n1, int64_t n2, size_t offset) {
  return ggml_view_3d(c, a, n0, n1, n2, a->nb[1], a->nb[2], offset);
}

ggml_tensor* norm(ggml_context* c, ggml_tensor* x, ggml_tensor* weight) {
  return ggml_mul(c, ggml_rms_norm(c, x, kEps), weight);
}

// ggml's sinusoid is not the publisher's: exp(-i ln(10000) / 511), times 1000 t, sines then cosines.
void sinusoid(float t, float* out) {
  constexpr int half = kSmall / 2;
  for (int i = 0; i < half; ++i) {
    const double angle = 1000.0 * t * std::exp(-i * std::log(10000.0) / (half - 1));
    out[i] = static_cast<float>(std::sin(angle));
    out[half + i] = static_cast<float>(std::cos(angle));
  }
}

int round_up(int value, int step) { return (value + step - 1) / step * step; }

// [rows, queries, streams] in F16: row k is visible to query i of a stream whose first new position is start[s] when
// k <= start[s] + i.
void causal_mask(std::vector<ggml_fp16_t>& mask, int rows, int queries, std::span<const int> start) {
  const ggml_fp16_t yes = ggml_fp32_to_fp16(0.0f), no = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
  mask.assign(static_cast<size_t>(rows) * queries * start.size(), no);
  for (size_t s = 0; s < start.size(); ++s) {
    for (int i = 0; i < queries; ++i) {
      auto* row = mask.data() + (s * queries + i) * static_cast<size_t>(rows);
      std::fill(row, row + std::min(rows, start[s] + i + 1), yes);
    }
  }
}

}  // namespace

// The publisher's Euler solver: t from linspace(1, 0, steps + 1) with sway 1, the first max(1, 4 %) steps skipped
// (their velocity is zero, "CFG-Zero*"), dt from the current t to the next point.
Schedule make_schedule(int steps) {
  std::vector<double> span(static_cast<size_t>(steps) + 1);
  const double pi = 3.14159265358979323846;
  for (int i = 0; i <= steps; ++i) {
    const double t = 1.0 - static_cast<double>(i) / steps;
    span[static_cast<size_t>(i)] = t + (std::cos(pi / 2 * t) - 1 + t);
  }
  const int zero = std::max(1, static_cast<int>((steps + 1) * 0.04));
  Schedule out;
  double t = span[0], dt = span[0] - span[1];
  for (int step = 1; step <= steps; ++step) {
    if (step > zero) {
      out.t.push_back(static_cast<float>(t));
      out.dt.push_back(static_cast<float>(dt));
    }
    t -= dt;
    if (step < steps) dt = t - span[static_cast<size_t>(step) + 1];
  }
  return out;
}

struct Model::Layer {
  ggml_tensor *q, *k, *v, *o, *gate, *up, *down, *in_norm, *post_norm;
};

struct Model::Cache {
  ggml_tensor *k, *v;  // [128, rows, 2, streams]
};

struct Model::StepInputs {
  int streams = 0, cached = 0, evals = 0;
  std::vector<float> lm, residual, cond, noise, time, time0, dt, cfg;
  std::vector<int32_t> positions, dit_positions, encoder_positions;
  std::vector<ggml_fp16_t> mask;
  std::vector<float> patch, stop, next_lm, next_residual;
};

Model::Model(const Pack& pack, ggml_backend_t backend, int slots, int context, ggml_type kv_type)
    : pack_(pack), backend_(backend), slots_(slots), context_(context), kv_type_(kv_type),
      position_(static_cast<size_t>(slots), 0) {
  const auto layers = [&](const char* prefix, int count) {
    std::vector<Layer> out;
    for (int i = 0; i < count; ++i) {
      const std::string p = std::string(prefix) + std::to_string(i) + ".";
      const auto at = [&](const char* name) { return pack.at(p + name + ".weight"); };
      out.push_back({at("q"), at("k"), at("v"), at("o"), at("gate"), at("up"), at("down"), at("in_norm"),
                     at("post_norm")});
    }
    return out;
  };
  base_ = layers("base.", kBaseLayers);
  residual_ = layers("res.", kResidualLayers);
  encoder_ = layers("enc.", kSmallLayers);
  dit_ = layers("dit.", kSmallLayers);
  graph_ = std::make_unique<Graph>(backend);
  step_graph_ = std::make_unique<Graph>(backend);
  step_ = std::make_unique<StepInputs>();
}

Model::~Model() = default;

void Model::reserve(int streams, int rows) {
  rows = std::min(round_up(rows, kRound), context_);
  if (streams <= capacity_ && rows <= rows_) return;
  const int capacity = streams > capacity_ ? std::min(slots_, std::max(streams, capacity_ * 2)) : capacity_;
  rows = std::max(rows, rows_);
  auto state = std::make_unique<State>(backend_);
  std::vector<Cache> base, residual;
  for (auto [caches, count] : {std::pair{&base, kBaseLayers}, std::pair{&residual, kResidualLayers}}) {
    for (int i = 0; i < count; ++i) {
      caches->push_back({state->add(kv_type_, kHeadDim, rows, kKvHeads, capacity),
                         state->add(kv_type_, kHeadDim, rows, kKvHeads, capacity)});
    }
  }
  state->allocate();
  // carry the streams over: [128, old rows] slices, contiguous on both sides. A slot is a few hundred views, so each
  // one gets a fresh graph context: 256 slots do not fit in one.
  for (int s = 0; s < capacity_; ++s) {
    ggml_context* c = graph_->begin();
    const auto copy = [&](ggml_tensor* from, ggml_tensor* to) {
      for (int h = 0; h < kKvHeads; ++h) {
        ggml_tensor* a = ggml_view_2d(c, from, kHeadDim, rows_, from->nb[1], h * from->nb[2] + s * from->nb[3]);
        ggml_tensor* b = ggml_view_2d(c, to, kHeadDim, rows_, to->nb[1], h * to->nb[2] + s * to->nb[3]);
        copy_view(a, b);
      }
    };
    for (size_t i = 0; i < base_cache_.size(); ++i) copy(base_cache_[i].k, base[i].k), copy(base_cache_[i].v, base[i].v);
    for (size_t i = 0; i < residual_cache_.size(); ++i)
      copy(residual_cache_[i].k, residual[i].k), copy(residual_cache_[i].v, residual[i].v);
  }
  ggml_backend_synchronize(backend_);
  state_ = std::move(state);
  base_cache_ = std::move(base);
  residual_cache_ = std::move(residual);
  capacity_ = capacity;
  rows_ = rows;
  step_->streams = 0;  // the step graph points at the old caches
}

void Model::move(int from, int to) {
  ggml_context* c = graph_->begin();
  const auto copy = [&](ggml_tensor* t) {
    for (int h = 0; h < kKvHeads; ++h) {
      ggml_tensor* a = ggml_view_2d(c, t, kHeadDim, rows_, t->nb[1], h * t->nb[2] + from * t->nb[3]);
      ggml_tensor* b = ggml_view_2d(c, t, kHeadDim, rows_, t->nb[1], h * t->nb[2] + to * t->nb[3]);
      copy_view(a, b);
    }
  };
  for (const auto& cache : base_cache_) copy(cache.k), copy(cache.v);
  for (const auto& cache : residual_cache_) copy(cache.k), copy(cache.v);
  ggml_backend_synchronize(backend_);
  position_[static_cast<size_t>(to)] = position_[static_cast<size_t>(from)];
}

void Model::rewind(int slot, int length) { position_[static_cast<size_t>(slot)] = length; }

ggml_tensor* Model::linear(ggml_context* c, const char* name, ggml_tensor* x) const {
  ggml_tensor* y = ggml_mul_mat(c, pack_.at(std::string(name) + ".weight"), x);
  if (std::string(name) == "stop.head") return y;  // the one without a bias
  return ggml_add(c, y, pack_.at(std::string(name) + ".bias"));
}

ggml_tensor* Model::fsq(ggml_context* c, ggml_tensor* x) const {
  ggml_tensor* h = ggml_tanh(c, linear(c, "fsq.in", x));
  h = ggml_scale(c, ggml_round(c, ggml_scale(c, h, kFsqScale)), 1.0f / kFsqScale);
  return linear(c, "fsq.out", h);
}

namespace {

ggml_tensor* rope(ggml_context* c, ggml_tensor* x, ggml_tensor* positions, ggml_tensor* factors) {
  return ggml_rope_ext(c, x, positions, factors, kHeadDim, GGML_ROPE_TYPE_NEOX, kRopeContext, kRopeBase, 1.0f, 0.0f,
                       1.0f, 0.0f, 0.0f);
}

}  // namespace

// One non-causal block over x [dim, tokens, batch], RoPE positions 0 .. tokens - 1.
ggml_tensor* Model::block(ggml_context* c, const Layer& l, ggml_tensor* x, ggml_tensor* positions) const {
  const int64_t d = x->ne[0], t = x->ne[1], b = x->ne[2];
  ggml_tensor* factors = pack_.at("rope.factors");
  ggml_tensor* h = norm(c, x, l.in_norm);
  const auto heads = [&](ggml_tensor* w, int count, bool rotate) {
    ggml_tensor* p = ggml_reshape_4d(c, ggml_mul_mat(c, w, h), kHeadDim, count, t, b);
    if (rotate) p = rope(c, p, positions, factors);
    return ggml_cont(c, ggml_permute(c, p, 0, 2, 1, 3));  // [head, tokens, heads, batch]
  };
  ggml_tensor* a = ggml_flash_attn_ext(c, heads(l.q, kHeads, true), heads(l.k, kKvHeads, true),
                                       heads(l.v, kKvHeads, false), nullptr, 1.0f / std::sqrt(float(kHeadDim)), 0, 0);
  x = ggml_add(c, x, ggml_reshape_3d(c, ggml_mul_mat(c, l.o, ggml_reshape_2d(c, a, kHeadDim * kHeads, t * b)), d, t, b));
  h = norm(c, x, l.post_norm);
  h = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, l.gate, h)), ggml_mul_mat(c, l.up, h));
  return ggml_add(c, x, ggml_mul_mat(c, l.down, h));
}

// The local encoder: [special token, four projected latent frames] per patch, the special token's output, projected to
// the LM. patches [64, 4, n] -> [2048, n].
ggml_tensor* Model::encode_patches(ggml_context* c, ggml_tensor* patches, ggml_tensor* positions) const {
  const int64_t n = patches->ne[2];
  ggml_tensor* x = linear(c, "enc.in", ggml_reshape_2d(c, patches, kLatent, kPatch * n));
  x = ggml_reshape_3d(c, x, kSmall, kPatch, n);
  ggml_tensor* special = ggml_reshape_3d(c, pack_.at("enc.special"), kSmall, 1, 1);
  special = ggml_repeat_4d(c, special, kSmall, 1, n, 1);
  x = ggml_concat(c, special, x, 1);
  for (const Layer& l : encoder_) x = block(c, l, x, positions);
  x = norm(c, x, pack_.at("enc.norm.weight"));
  x = ggml_cont(c, ggml_view_2d(c, x, kSmall, n, x->nb[2], 0));
  return linear(c, "proj.enc_lm", x);
}

// The causal layers of one LM over x [2048, rows * streams] (rows per stream consecutive), writing the KV cache at
// `positions` of slots [first_slot, first_slot + streams) and attending over its first `cached` rows.
ggml_tensor* Model::decoder(ggml_context* c, const std::vector<Layer>& layers, std::vector<Cache>& caches,
                            ggml_tensor* x, ggml_tensor* positions, ggml_tensor* mask, int first_slot, int streams,
                            int rows, int cached, std::vector<ggml_tensor*>& writes) const {
  const bool rotate = &layers == &base_;  // the residual LM has no positional encoding
  ggml_tensor* factors = pack_.at("rope.factors");
  const int64_t columns = static_cast<int64_t>(rows) * streams;
  for (size_t i = 0; i < layers.size(); ++i) {
    const Layer& l = layers[i];
    ggml_tensor* h = norm(c, x, l.in_norm);
    const auto heads = [&](ggml_tensor* w, int count, bool turn) {
      ggml_tensor* p = ggml_reshape_3d(c, ggml_mul_mat(c, w, h), kHeadDim, count, columns);
      if (turn && rotate) p = rope(c, p, positions, factors);
      // [head, rows, heads, streams]
      return ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, p, kHeadDim, count, rows, streams), 0, 2, 1, 3));
    };
    const auto write = [&](ggml_tensor* cache, ggml_tensor* values) {
      ggml_tensor* at = ggml_view_4d(c, cache, kHeadDim, rows_, kKvHeads, streams, cache->nb[1], cache->nb[2],
                                     cache->nb[3], static_cast<size_t>(first_slot) * cache->nb[3]);
      ggml_tensor* w = ggml_set_rows(c, at, values, ggml_reshape_3d(c, positions, rows, 1, streams));
      writes.push_back(w);
      return ggml_view_4d(c, w, kHeadDim, cached, kKvHeads, streams, w->nb[1], w->nb[2], w->nb[3], 0);
    };
    ggml_tensor* q = heads(l.q, kHeads, true);
    ggml_tensor* k = write(caches[i].k, heads(l.k, kKvHeads, true));
    ggml_tensor* v = write(caches[i].v, heads(l.v, kKvHeads, false));
    ggml_tensor* a = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f / std::sqrt(float(kHeadDim)), 0, 0);
    x = ggml_add(c, x, ggml_mul_mat(c, l.o, ggml_reshape_2d(c, a, kHeadDim * kHeads, columns)));
    h = norm(c, x, l.post_norm);
    h = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, l.gate, h)), ggml_mul_mat(c, l.up, h));
    x = ggml_add(c, x, ggml_mul_mat(c, l.down, h));
  }
  return x;
}

bool Model::prefill(int slot, const std::vector<Segment>& prompt, int rows, Head& head,
                    const std::function<bool()>& stop) {
  struct Item {
    int32_t id;
    const float* patch;  // null for text
  };
  std::vector<Item> items;
  for (const Segment& s : prompt) {
    for (int32_t id : s.ids) items.push_back({id, nullptr});
    for (size_t p = 0; p < s.patches.size(); p += kPatchValues) items.push_back({0, s.patches.data() + p});
  }
  const int total = static_cast<int>(items.size());
  if (total < 1 || rows < total || rows > context_) throw std::invalid_argument("the prompt does not fit the context");
  reserve(slot + 1, rows);
  position_[static_cast<size_t>(slot)] = 0;
  const std::vector<int32_t> encoder_positions{0, 1, 2, 3, 4};
  for (int start = 0; start < total; start += kChunk) {
    if (stop && stop()) return false;
    const int t = std::min(kChunk, total - start);
    ggml_context* c = graph_->begin();
    std::vector<int32_t> positions(static_cast<size_t>(t));
    for (int i = 0; i < t; ++i) positions[static_cast<size_t>(i)] = start + i;
    ggml_tensor* at = graph_->input(GGML_TYPE_I32, {t}, positions.data());
    // the embeddings, run by run of text ids and audio patches
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::vector<float>> patches;
    ids.reserve(static_cast<size_t>(t));
    patches.reserve(static_cast<size_t>(t));
    std::vector<float> audio(static_cast<size_t>(t), 0.0f);
    ggml_tensor* embeds = nullptr;
    bool any_audio = false;
    for (int i = 0; i < t;) {
      const bool is_audio = items[static_cast<size_t>(start + i)].patch != nullptr;
      int j = i;
      while (j < t && (items[static_cast<size_t>(start + j)].patch != nullptr) == is_audio) ++j;
      ggml_tensor* run;
      if (is_audio) {
        any_audio = true;
        auto& data = patches.emplace_back();
        for (int k = i; k < j; ++k) {
          const float* p = items[static_cast<size_t>(start + k)].patch;
          data.insert(data.end(), p, p + kPatchValues);
          audio[static_cast<size_t>(k)] = 1.0f;
        }
        ggml_tensor* in = graph_->input(GGML_TYPE_F32, {kLatent, kPatch, j - i}, data.data());
        run = encode_patches(c, in, graph_->input(GGML_TYPE_I32, {5}, encoder_positions.data()));
      } else {
        auto& data = ids.emplace_back();
        for (int k = i; k < j; ++k) data.push_back(items[static_cast<size_t>(start + k)].id);
        run = ggml_get_rows(c, pack_.at("base.embed.weight"), graph_->input(GGML_TYPE_I32, {j - i}, data.data()));
      }
      embeds = embeds ? ggml_concat(c, embeds, run, 1) : run;
      i = j;
    }
    const int cached = std::min(round_up(start + t, kRound), rows_);
    std::vector<ggml_fp16_t> mask;
    causal_mask(mask, cached, t, std::vector<int>{start});
    ggml_tensor* visible = graph_->input(GGML_TYPE_F16, {cached, t}, mask.data());
    std::vector<ggml_tensor*> writes;
    ggml_tensor* h = decoder(c, base_, base_cache_, embeds, at, visible, slot, 1, t, cached, writes);
    h = norm(c, h, pack_.at("base.norm.weight"));
    ggml_tensor* feat = embeds;
    if (any_audio) {
      ggml_tensor* is_audio = graph_->input(GGML_TYPE_F32, {1, t}, audio.data());
      h = ggml_add(c, h, ggml_mul(c, ggml_sub(c, fsq(c, h), h), is_audio));
      feat = ggml_mul(c, embeds, is_audio);
    } else {
      feat = ggml_scale(c, embeds, 0.0f);
    }
    ggml_tensor* r = linear(c, "proj.fusion", ggml_concat(c, h, feat, 0));
    r = decoder(c, residual_, residual_cache_, r, at, visible, slot, 1, t, cached, writes);
    r = norm(c, r, pack_.at("res.norm.weight"));
    for (ggml_tensor* w : writes) graph_->keep(w);
    if (start + t == total) {
      graph_->output(ggml_cont(c, ggml_view_1d(c, h, kHidden, (t - 1) * h->nb[1])), &head.lm);
      graph_->output(ggml_cont(c, ggml_view_1d(c, r, kHidden, (t - 1) * r->nb[1])), &head.residual);
    }
    graph_->run();
  }
  // the DiT's first condition: the last patch of the prompt when it ends in audio, else silence
  const float* last = items.back().patch;
  head.patch.assign(kPatchValues, 0.0f);
  if (last) std::copy_n(last, kPatchValues, head.patch.begin());
  position_[static_cast<size_t>(slot)] = total;
  return true;
}

void Model::step(std::span<StepStream*> streams) {
  const int n = static_cast<int>(streams.size());
  int evals = 1, top = 0;
  for (int s = 0; s < n; ++s) {
    evals = std::max(evals, static_cast<int>(streams[static_cast<size_t>(s)]->schedule->t.size()));
    top = std::max(top, position_[static_cast<size_t>(s)]);
  }
  if (top + 1 > rows_) throw std::runtime_error("VoxCPM2: a stream ran past its KV cache");
  const int cached = std::min(round_up(top + 1, kRound), rows_);
  StepInputs& in = *step_;
  const bool build = in.streams != n || in.cached != cached || in.evals != evals;
  if (build) {
    in.streams = n;
    in.cached = cached;
    in.evals = evals;
    const auto size = [n](size_t each) { return each * static_cast<size_t>(n); };
    in.lm.assign(size(kHidden), 0);
    in.residual.assign(size(kHidden), 0);
    in.cond.assign(size(kPatchValues), 0);
    in.noise.assign(size(kPatchValues), 0);
    in.time.assign(size(kSmall * static_cast<size_t>(evals)), 0);
    in.time0.assign(kSmall, 0);
    sinusoid(0.0f, in.time0.data());
    in.dt.assign(size(static_cast<size_t>(evals)), 0);
    in.cfg.assign(size(1), 0);
    in.positions.assign(size(1), 0);
    in.dit_positions.resize(kDitTokens);
    for (int i = 0; i < kDitTokens; ++i) in.dit_positions[static_cast<size_t>(i)] = i;
    in.encoder_positions = {0, 1, 2, 3, 4};
  }
  std::vector<int> start(static_cast<size_t>(n));
  for (int s = 0; s < n; ++s) {
    const StepStream& stream = *streams[static_cast<size_t>(s)];
    const auto at = static_cast<size_t>(s);
    std::copy_n(stream.head.lm.data(), kHidden, in.lm.data() + at * kHidden);
    std::copy_n(stream.head.residual.data(), kHidden, in.residual.data() + at * kHidden);
    std::copy_n(stream.head.patch.data(), kPatchValues, in.cond.data() + at * kPatchValues);
    std::copy_n(stream.noise.data(), kPatchValues, in.noise.data() + at * kPatchValues);
    const Schedule& schedule = *stream.schedule;
    for (int e = 0; e < evals; ++e) {
      const bool live = e < static_cast<int>(schedule.t.size());
      sinusoid(live ? schedule.t[static_cast<size_t>(e)] : 0.0f,
               in.time.data() + (static_cast<size_t>(e) * n + at) * kSmall);
      in.dt[static_cast<size_t>(e) * n + at] = live ? schedule.dt[static_cast<size_t>(e)] : 0.0f;
    }
    in.cfg[at] = stream.cfg;
    in.positions[at] = start[at] = position_[at];
  }
  causal_mask(in.mask, cached, 1, start);

  if (build) {
    // one graph holds every flow step: under 400 tensors each, on top of the LMs' few thousand
    ggml_context* c = step_graph_->begin(8192 + 512 * static_cast<size_t>(evals));
    Graph& g = *step_graph_;
    ggml_tensor* lm = g.input(GGML_TYPE_F32, {kHidden, n}, in.lm.data());
    ggml_tensor* res = g.input(GGML_TYPE_F32, {kHidden, n}, in.residual.data());
    ggml_tensor* cond = g.input(GGML_TYPE_F32, {kLatent, kPatch, n}, in.cond.data());
    ggml_tensor* x = g.input(GGML_TYPE_F32, {kLatent, kPatch, n}, in.noise.data());
    ggml_tensor* time = g.input(GGML_TYPE_F32, {kSmall, static_cast<int64_t>(n) * evals}, in.time.data());
    ggml_tensor* time0 = g.input(GGML_TYPE_F32, {kSmall}, in.time0.data());
    ggml_tensor* dt = g.input(GGML_TYPE_F32, {1, n, evals}, in.dt.data());
    ggml_tensor* cfg = g.input(GGML_TYPE_F32, {1, n}, in.cfg.data());
    ggml_tensor* positions = g.input(GGML_TYPE_I32, {n}, in.positions.data());
    ggml_tensor* dit_positions = g.input(GGML_TYPE_I32, {kDitTokens}, in.dit_positions.data());
    ggml_tensor* encoder_positions = g.input(GGML_TYPE_I32, {5}, in.encoder_positions.data());
    ggml_tensor* mask = g.input(GGML_TYPE_F16, {cached, 1, 1, n}, in.mask.data());

    ggml_tensor* stop = linear(c, "stop.head", ggml_silu(c, linear(c, "stop.proj", lm)));

    // the flow-matching solve: sequence [mu (LM), mu (residual), time, previous patch, noisy patch]
    const auto time_mlp = [&](const char* name, ggml_tensor* e) {
      return linear(c, (std::string("dit.") + name + "2").c_str(),
                    ggml_silu(c, linear(c, (std::string("dit.") + name + "1").c_str(), e)));
    };
    ggml_tensor* emb = time_mlp("time", time);
    emb = ggml_add(c, emb, time_mlp("delta", time0));
    ggml_tensor* mu = ggml_concat(c, ggml_reshape_3d(c, linear(c, "proj.lm_dit", lm), kSmall, 1, n),
                                  ggml_reshape_3d(c, linear(c, "proj.res_dit", res), kSmall, 1, n), 1);
    ggml_tensor* none = ggml_scale(c, mu, 0.0f);
    ggml_tensor* prefix = ggml_reshape_3d(c, linear(c, "dit.cond", ggml_reshape_2d(c, cond, kLatent, kPatch * n)),
                                          kSmall, kPatch, n);
    for (int e = 0; e < evals; ++e) {
      ggml_tensor* noisy = ggml_reshape_3d(c, linear(c, "dit.in", ggml_reshape_2d(c, x, kLatent, kPatch * n)), kSmall,
                                           kPatch, n);
      ggml_tensor* t = ggml_view_3d(c, emb, kSmall, 1, n, emb->nb[1], emb->nb[1],
                                    static_cast<size_t>(e) * n * emb->nb[1]);
      const auto branch = [&](ggml_tensor* condition) {
        return ggml_concat(c, ggml_concat(c, ggml_concat(c, condition, t, 1), prefix, 1), noisy, 1);
      };
      ggml_tensor* h = ggml_concat(c, branch(mu), branch(none), 2);  // [1024, 11, 2n]: with and without mu
      for (const Layer& l : dit_) h = block(c, l, h, dit_positions);
      h = norm(c, h, pack_.at("dit.norm.weight"));
      h = ggml_cont(c, view3(c, h, kSmall, kPatch, 2 * n, (kDitTokens - kPatch) * h->nb[1]));
      h = linear(c, "dit.out", ggml_reshape_2d(c, h, kSmall, kPatch * 2 * n));
      h = ggml_reshape_2d(c, h, kPatchValues, 2 * n);
      // CFG-Zero*: scale the unconditional velocity by its projection of the conditional one
      ggml_tensor* yes = ggml_view_2d(c, h, kPatchValues, n, h->nb[1], 0);
      ggml_tensor* no = ggml_cont(c, ggml_view_2d(c, h, kPatchValues, n, h->nb[1], static_cast<size_t>(n) * h->nb[1]));
      ggml_tensor* dot = ggml_sum_rows(c, ggml_mul(c, no, yes));
      ggml_tensor* square = ggml_scale_bias(c, ggml_sum_rows(c, ggml_sqr(c, no)), 1.0f, 1e-8f);
      ggml_tensor* scale = ggml_div(c, dot, square);  // [1, n]
      ggml_tensor* base = ggml_mul(c, no, scale);
      ggml_tensor* v = ggml_add(c, base, ggml_mul(c, ggml_sub(c, yes, base), cfg));
      ggml_tensor* step = ggml_view_2d(c, dt, 1, n, dt->nb[1], static_cast<size_t>(e) * dt->nb[2]);
      x = ggml_sub(c, ggml_reshape_2d(c, x, kPatchValues, n), ggml_mul(c, v, step));
      x = ggml_reshape_3d(c, x, kLatent, kPatch, n);
    }

    // the LM step over the new patch
    ggml_tensor* curr = encode_patches(c, x, encoder_positions);  // [2048, n]
    std::vector<ggml_tensor*> writes;
    ggml_tensor* h = decoder(c, base_, base_cache_, curr, positions, mask, 0, n, 1, cached, writes);
    h = fsq(c, norm(c, h, pack_.at("base.norm.weight")));
    ggml_tensor* r = linear(c, "proj.fusion", ggml_concat(c, h, curr, 0));
    r = decoder(c, residual_, residual_cache_, r, positions, mask, 0, n, 1, cached, writes);
    r = norm(c, r, pack_.at("res.norm.weight"));
    for (ggml_tensor* w : writes) g.keep(w);
    g.output(x, &in.patch);
    g.output(stop, &in.stop);
    g.output(h, &in.next_lm);
    g.output(r, &in.next_residual);
    g.build();
  }
  step_graph_->compute();

  for (int s = 0; s < n; ++s) {
    StepStream& stream = *streams[static_cast<size_t>(s)];
    const auto at = static_cast<size_t>(s);
    stream.patch.assign(in.patch.begin() + at * kPatchValues, in.patch.begin() + (at + 1) * kPatchValues);
    stream.stop = in.stop[2 * at + 1] > in.stop[2 * at];
    stream.head.patch = stream.patch;
    stream.head.lm.assign(in.next_lm.begin() + at * kHidden, in.next_lm.begin() + (at + 1) * kHidden);
    stream.head.residual.assign(in.next_residual.begin() + at * kHidden,
                                in.next_residual.begin() + (at + 1) * kHidden);
    ++position_[at];
  }
}

}  // namespace mm_voxcpm2
