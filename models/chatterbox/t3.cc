// T3 (chatterbox/models/t3): the conditioning tokens, a 30-layer Llama with llama3-scaled rotary positions, and the
// publisher's sampling loop with classifier-free guidance. Columns of the hidden states are (batch, position) with the
// batch fastest, so one row of the KV cache holds both guidance branches and their heads are heads 0..15 and 16..31.
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "model.h"

namespace mm_chatterbox {
namespace {

constexpr int kVocab = 8194;
constexpr int kRound = 256;  // a step graph spans a multiple of this many cached positions

int round_up(int n) { return (n + kRound - 1) / kRound * kRound; }

}  // namespace

struct T3::Step {
  int32_t token = 0, speech_position = 0, position = 0;
  std::vector<float> mask;
  std::vector<float> logits;
};

T3::T3(const Pack& pack, ggml_backend_t backend, bool f32_cache, bool exact_attention)
    : pack_(pack), backend_(backend), f32_cache_(f32_cache), exact_(exact_attention) {}

T3::~T3() {
  if (cache_buffer_) ggml_backend_buffer_free(cache_buffer_);
  if (cache_ctx_) ggml_free(cache_ctx_);
}

// The cache holds what a request has reached, in steps of kRound positions: the 1000 new tokens a request may draw
// would take 630 MB of F32 keys and values, and a few seconds of speech use a fifth of that.
void T3::reserve(int positions, int used) {
  if (positions <= positions_) return;
  ggml_context* ctx = ggml_init({2 * kLayers * ggml_tensor_overhead(), nullptr, true});
  const ggml_type type = f32_cache_ ? GGML_TYPE_F32 : GGML_TYPE_F16;
  std::vector<std::pair<ggml_tensor*, ggml_tensor*>> cache;
  for (int l = 0; l < kLayers; ++l) {
    cache.emplace_back(ggml_new_tensor_2d(ctx, type, kDim * batch_, positions),
                       ggml_new_tensor_2d(ctx, type, kDim * batch_, positions));
  }
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend_);
  if (!buffer) {
    ggml_free(ctx);
    throw std::bad_alloc();
  }
  try {
    if (used > 0) {
      ggml_context* c = graph_->begin();
      const auto keep = [&](ggml_tensor* from, ggml_tensor* to) {
        graph_->keep(ggml_cpy(c, ggml_view_2d(c, from, from->ne[0], used, from->nb[1], 0),
                              ggml_view_2d(c, to, to->ne[0], used, to->nb[1], 0)));
      };
      for (int l = 0; l < kLayers; ++l) {
        keep(cache_[l].first, cache[l].first);
        keep(cache_[l].second, cache[l].second);
      }
      graph_->run();
    }
  } catch (...) {
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    throw;
  }
  if (cache_buffer_) ggml_backend_buffer_free(cache_buffer_);
  if (cache_ctx_) ggml_free(cache_ctx_);
  cache_ = std::move(cache);
  cache_ctx_ = ctx;
  cache_buffer_ = buffer;
  positions_ = positions;
}

ggml_tensor* T3::backbone(const Net& net, ggml_tensor* x, ggml_tensor* positions, ggml_tensor* rows,
                          ggml_tensor* mask, int span) {
  ggml_context* c = net.c;
  const int64_t n = x->ne[1] / batch_;
  const int heads = kHeads * batch_;
  ggml_tensor* freqs = net.w("t3.rope_freqs");
  const auto norm = [&](ggml_tensor* v, const std::string& name) {
    return ggml_mul(c, ggml_rms_norm(c, v, 1e-5f), net.w(name));
  };
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "t3.tfmr.layers." + std::to_string(l) + ".";
    ggml_tensor* h = norm(x, p + "input_layernorm.weight");
    const auto project = [&](const char* name) {  // [head, heads * batch, n], rotated
      ggml_tensor* v = net.linear(h, p + "self_attn." + name);
      v = ggml_reshape_3d(c, v, kHeadDim, heads, n);
      return ggml_rope_ext(c, v, positions, freqs, kHeadDim, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1.0f, 0.0f, 1.0f,
                           0.0f, 0.0f);
    };
    ggml_tensor* q = ggml_cont(c, ggml_permute(c, project("q_proj"), 0, 2, 1, 3));  // [head, n, heads]
    ggml_tensor* k = ggml_reshape_2d(c, project("k_proj"), kDim * batch_, n);
    ggml_tensor* v = ggml_reshape_2d(c, ggml_reshape_3d(c, net.linear(h, p + "self_attn.v_proj"), kHeadDim, heads, n),
                                     kDim * batch_, n);
    const auto cached = [&](ggml_tensor* cache, ggml_tensor* fresh) {  // [head, span, heads]
      ggml_tensor* written = ggml_set_rows(c, cache, fresh, rows);
      return ggml_view_3d(c, written, kHeadDim, span, heads, cache->nb[1], kHeadDim * ggml_element_size(cache), 0);
    };
    ggml_tensor* keys = cached(cache_[l].first, k);
    ggml_tensor* values = cached(cache_[l].second, v);
    ggml_tensor* out = ggml_flash_attn_ext(c, q, keys, values, mask, 0.125f, 0.0f, 0.0f);
    if (exact_) {
      ggml_prec_set_acc(out, GGML_PREC_F32);
      ggml_prec_set_src(out, GGML_PREC_F32, 1);
      ggml_prec_set_src(out, GGML_PREC_F32, 2);
    }
    out = ggml_reshape_2d(c, out, kDim, batch_ * n);  // [head, heads * batch, n] already
    x = ggml_add(c, x, net.linear(out, p + "self_attn.o_proj"));
    h = norm(x, p + "post_attention_layernorm.weight");
    ggml_tensor* gated = ggml_mul(c, ggml_silu(c, net.linear(h, p + "mlp.gate_proj")), net.linear(h, p + "mlp.up_proj"));
    x = ggml_add(c, x, net.linear(gated, p + "mlp.down_proj"));
  }
  ggml_tensor* last = ggml_view_2d(c, x, kDim, batch_, x->nb[1], (n - 1) * batch_ * x->nb[1]);
  return net.linear(norm(last, "t3.tfmr.norm.weight"), "t3.speech_head");
}

std::vector<int32_t> T3::generate(const Voice& voice, const std::vector<int32_t>& text, const Sampling& sampling,
                                  std::mt19937_64& rng, const std::function<bool()>& stop) {
  const int length = static_cast<int>(text.size()) + 2;  // with the start and stop ids
  if (length > kMaxTextTokens) throw std::invalid_argument("the input is too long");
  for (const int32_t id : text)
    if (id < 0 || id >= pack_.at("t3.text_emb.weight")->ne[1])
      throw std::invalid_argument("the input has a character this model cannot read");
  const int batch = sampling.cfg_weight > 0 ? 2 : 1;
  if (batch != batch_) positions_ = 0;
  batch_ = batch;
  const int64_t prompt = static_cast<int64_t>(voice.cond_tokens.size());
  const int n = 1 + 32 + 1 + length + 2;  // speaker, perceiver queries, emotion, text, twice the speech start
  const int max_new = std::min(sampling.max_new_tokens, kMaxSpeechTokens);

  // ------------------------------------------------------------------------------------- prefill
  std::vector<int32_t> ids;
  ids.reserve(length);
  ids.push_back(kStartText);
  ids.insert(ids.end(), text.begin(), text.end());
  ids.push_back(kStopText);
  std::vector<int32_t> count(static_cast<size_t>(std::max<int64_t>(n, prompt)));  // positions of every input
  std::iota(count.begin(), count.end(), 0);
  const std::vector<int32_t> starts{kStartSpeech, kStartSpeech}, zeros{0, 0};
  std::vector<float> mask(static_cast<size_t>(n) * n, -std::numeric_limits<float>::infinity());
  for (int q = 0; q < n; ++q) std::fill_n(mask.begin() + static_cast<size_t>(q) * n, q + 1, 0.0f);

  if (!graph_) graph_ = std::make_unique<Graph>(backend_);
  reserve(round_up(n), 0);
  ggml_context* c = graph_->begin();
  const Net net{pack_, c};
  const auto both = [&](ggml_tensor* v) {  // [dim, m] -> [dim, batch * m], the same for both branches
    if (batch == 1) return v;
    const int64_t m = v->ne[1];
    v = ggml_repeat_4d(c, ggml_reshape_3d(c, v, kDim, 1, m), kDim, batch, m, 1);
    return ggml_reshape_2d(c, v, kDim, batch * m);
  };
  ggml_tensor* speaker = graph_->input(GGML_TYPE_F32, {256, 1}, voice.speaker.data());
  ggml_tensor* tokens = graph_->input(GGML_TYPE_I32, {prompt}, voice.cond_tokens.data());
  ggml_tensor* first = graph_->input(GGML_TYPE_I32, {prompt}, count.data());
  ggml_tensor* cond_speech = ggml_add(c, net.rows(net.w("t3.speech_emb.weight"), tokens),
                                      net.rows(net.w("t3.speech_pos_emb.emb.weight"), first));
  // the perceiver resampler: 32 learned queries attend to the prompt, then to themselves
  const auto block = [&](ggml_tensor* query, ggml_tensor* source) {
    const std::string p = "t3.cond_enc.perceiver.attn.";
    ggml_tensor* a = net.layer_norm(query, p + "norm");
    ggml_tensor* b = net.layer_norm(source, p + "norm");
    ggml_tensor* h = net.attention(net.linear(a, p + "to_q"), net.linear(b, p + "to_k"), net.linear(b, p + "to_v"), 4,
                                   0.0625f, exact_);
    return ggml_add(c, query, net.linear(h, p + "proj_out"));
  };
  ggml_tensor* queries = net.f32(net.w("t3.cond_enc.perceiver.pre_attention_query"));
  ggml_tensor* resampled = block(queries, cond_speech);
  resampled = block(resampled, resampled);
  ggml_tensor* emotion = ggml_scale(c, net.f32(net.w("t3.cond_enc.emotion_adv_fc.weight")), sampling.exaggeration);
  ggml_tensor* cond = ggml_concat(c, net.linear(speaker, "t3.cond_enc.spkr_enc"), resampled, 1);
  cond = ggml_concat(c, cond, ggml_reshape_2d(c, emotion, kDim, 1), 1);

  ggml_tensor* text_ids = graph_->input(GGML_TYPE_I32, {length}, ids.data());
  ggml_tensor* text_at = graph_->input(GGML_TYPE_I32, {length}, count.data());
  ggml_tensor* text_pos = net.rows(net.w("t3.text_pos_emb.emb.weight"), text_at);
  ggml_tensor* words = ggml_add(c, net.rows(net.w("t3.text_emb.weight"), text_ids), text_pos);
  if (batch == 2) {  // the unconditional branch keeps the positions and drops the words
    words = ggml_concat(c, ggml_reshape_3d(c, words, kDim, 1, length), ggml_reshape_3d(c, text_pos, kDim, 1, length), 1);
    words = ggml_reshape_2d(c, words, kDim, 2 * length);
  }
  ggml_tensor* start_ids = graph_->input(GGML_TYPE_I32, {2}, starts.data());
  ggml_tensor* start_at = graph_->input(GGML_TYPE_I32, {2}, zeros.data());
  ggml_tensor* start = ggml_add(c, net.rows(net.w("t3.speech_emb.weight"), start_ids),
                                net.rows(net.w("t3.speech_pos_emb.emb.weight"), start_at));
  ggml_tensor* x = ggml_concat(c, ggml_concat(c, both(cond), words, 1), both(start), 1);

  ggml_tensor* positions = graph_->input(GGML_TYPE_I32, {n}, count.data());
  ggml_tensor* rows = graph_->input(GGML_TYPE_I32, {n}, count.data());
  ggml_tensor* causal = ggml_cast(c, graph_->input(GGML_TYPE_F32, {n, n}, mask.data()), GGML_TYPE_F16);  // flash_attn takes F16 masks
  std::vector<float> logits;
  graph_->output(backbone(net, x, positions, rows, causal, n), &logits);
  graph_->run();

  // ------------------------------------------------------------------------------------- decode
  if (!step_) step_ = std::make_unique<Step>();
  Step& step = *step_;
  std::vector<int32_t> out;
  std::vector<bool> seen(kVocab, false);  // the publisher penalises the start marker and every earlier token
  seen[kStartSpeech] = true;
  int past = n, span = 0;
  std::vector<float> score(kVocab);
  std::vector<std::pair<float, int>> order;
  for (int i = 0; i < max_new; ++i) {
    for (int v = 0; v < kVocab; ++v) {
      float value = logits[v];
      if (batch == 2) value += sampling.cfg_weight * (value - logits[kVocab + v]);
      if (seen[v]) value = value < 0 ? value * sampling.repetition_penalty : value / sampling.repetition_penalty;
      if (sampling.temperature != 1.0f && sampling.temperature > 0) value /= sampling.temperature;
      score[v] = value;
    }
    int next = static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
    if (sampling.temperature > 0) {
      const float top = score[next];
      float total = 0;
      for (float& v : score) v = std::exp(v - top), total += v;  // the best token is 1
      const float floor = sampling.min_p;                        // p < min_p * p(best) is dropped
      total = 0;
      for (float& v : score) {
        if (v < floor) v = 0;
        total += v;
      }
      if (sampling.top_p < 1.0f) {
        order.clear();
        for (int v = 0; v < kVocab; ++v)
          if (score[v] > 0) order.emplace_back(score[v], v);
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        float before = 0, kept = 0;
        for (const auto& [p, v] : order) {
          if (kept > 0 && before >= sampling.top_p * total) score[v] = 0;
          else kept += p;
          before += p;
        }
        total = kept;
      }
      float draw = static_cast<float>(static_cast<double>(rng() >> 11) * 0x1.0p-53) * total;
      for (int v = 0; v < kVocab; ++v) {
        if (score[v] <= 0) continue;
        next = v;
        draw -= score[v];
        if (draw < 0) break;
      }
    }
    if (next == kStopSpeech) break;
    seen[next] = true;
    if (next < kSpeechVocab) out.push_back(next);
    if (i + 1 == max_new || stop()) break;

    step.token = next;
    step.speech_position = i + 1;
    step.position = past;
    const int wanted = round_up(past + 1);
    if (wanted != span) {
      span = wanted;
      reserve(span, past);
      step.mask.assign(span, -std::numeric_limits<float>::infinity());
      std::fill_n(step.mask.begin(), past + 1, 0.0f);
      if (!step_graph_) step_graph_ = std::make_unique<Graph>(backend_);
      ggml_context* s = step_graph_->begin();
      const Net net_step{pack_, s};
      ggml_tensor* token = step_graph_->input(GGML_TYPE_I32, {1}, &step.token);
      ggml_tensor* at = step_graph_->input(GGML_TYPE_I32, {1}, &step.speech_position);
      ggml_tensor* row = ggml_add(s, net_step.rows(net_step.w("t3.speech_emb.weight"), token),
                                  net_step.rows(net_step.w("t3.speech_pos_emb.emb.weight"), at));
      if (batch == 2) row = ggml_repeat_4d(s, row, kDim, 2, 1, 1);
      ggml_tensor* position = step_graph_->input(GGML_TYPE_I32, {1}, &step.position);
      ggml_tensor* index = step_graph_->input(GGML_TYPE_I32, {1}, &step.position);
      ggml_tensor* visible = ggml_cast(s, step_graph_->input(GGML_TYPE_F32, {span, 1}, step.mask.data()), GGML_TYPE_F16);
      step_graph_->output(backbone(net_step, row, position, index, visible, span), &step.logits);
      step_graph_->build();
    } else {
      step.mask[past] = 0.0f;
    }
    step_graph_->compute();
    logits.swap(step.logits);
    ++past;
  }
  return out;
}

}  // namespace mm_chatterbox
