// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/model.rs).
#include "decode.h"

#include "host.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace tinyasr {
namespace {

constexpr int kHeadFrames = 50;  // the end-of-turn head reads the last 2 s of encoder output
constexpr int kMaxSymbols = 3;   // RNN-T greedy: tokens per 40 ms frame
constexpr int kTdtMaxSym = 5;    // TDT: zero-duration tokens on one frame before it is forced on

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("tinyasr: " + what); }

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

void gelu(std::vector<float>& x) {
  for (float& v : x) {
    const float z = v * 0.70710678f, t = 1.f / (1.f + 0.3275911f * std::fabs(z));
    const float y = 1.f - (((((1.0614054f * t - 1.4531521f) * t) + 1.4214137f) * t - 0.28449674f) * t + 0.2548296f) * t * std::exp(-z * z);
    v = 0.5f * v * (1.f + (z < 0 ? -y : y));
  }
}

float log_sum_exp(const std::vector<float>& x, float max) {
  return max + std::log(exp_sum(x.data(), x.size(), max));
}

float maximum(const std::vector<float>& x) { return *std::max_element(x.begin(), x.end()); }

struct Hyp {
  DecoderState dec;
  float logp = 0;
  std::vector<Token> tokens{};
  bool pending = false;  // the last token is not yet in `dec`
  uint16_t context = 0;  // where the context graph is after the tokens
};

bool same_text(const Hyp& a, const Hyp& b) {
  return a.tokens.size() == b.tokens.size() &&
         std::equal(a.tokens.begin(), a.tokens.end(), b.tokens.begin(), [](const Token& x, const Token& y) { return x.id == y.id; });
}

// Into `list`, adding the probabilities of hypotheses with the same text.
void merge(std::vector<Hyp>& list, Hyp hyp) {
  for (Hyp& o : list) {
    if (!same_text(o, hyp)) continue;
    const float a = std::max(o.logp, hyp.logp), b = std::min(o.logp, hyp.logp);
    o.logp = a + std::log(1.f + std::exp(b - a));
    return;
  }
  list.push_back(std::move(hyp));
}

// Every pending hypothesis of `list` takes its last token, all in one batch.
template <typename Advance>
void advance_pending(std::vector<Hyp>& list, Advance&& advance) {
  std::vector<DecoderState*> decs;
  std::vector<uint32_t> ids;
  for (Hyp& hy : list) {
    if (!hy.pending) continue;
    decs.push_back(&hy.dec);
    ids.push_back(hy.tokens.back().id);
    hy.pending = false;
  }
  if (!decs.empty()) advance(decs.data(), ids.data(), decs.size());
}

// The end of a segment: unfinished phrases give their bonus back.
void finalize(std::vector<Hyp>& list, const ContextGraph* context) {
  if (!context) return;
  for (Hyp& h : list) h.logp += context->finalize(h.context);
}

std::vector<Token> best(const std::vector<Hyp>& list) {
  const Hyp* out = nullptr;
  for (const Hyp& h : list) {
    if (!out || h.logp >= out->logp) out = &h;
  }
  return out ? out->tokens : std::vector<Token>{};
}

// Keeps `list` sorted by score, at most `keep` long; a tie goes behind.
template <typename T>
void keep_best(std::vector<T>& list, size_t keep, const T& item) {
  if (list.size() >= keep && !(item.score > list.back().score)) return;
  const auto at = std::find_if(list.begin(), list.end(), [&](const T& o) { return item.score > o.score; });
  list.insert(at, item);
  if (list.size() > keep) list.pop_back();
}

}  // namespace

void Decoder::Matrix::apply(const float* const* x, int m, std::vector<float>* const* y) const {
  float* out[4];
  const size_t pad = panel_rows(static_cast<size_t>(rows));
  for (int j = 0; j < m; ++j) {
    y[j]->resize(pad);
    out[j] = y[j]->data();
  }
  if (wide.rows) {
    wide.mm(x, m, out);
  } else if (!q.empty()) {
    panel_mm(q.data(), pad / kPanel, static_cast<size_t>(cols), x, m, out);
  } else {
    panel_mm(w.data(), pad / kPanel, static_cast<size_t>(cols), x, m, out);
  }
  for (int j = 0; j < m; ++j) {
    if (!scale.empty()) {
      for (size_t r = 0; r < pad; ++r) out[j][r] *= scale[r];
    }
    if (!bias.empty()) {
      for (size_t r = 0; r < pad; ++r) out[j][r] += bias[r];
    }
    y[j]->resize(static_cast<size_t>(rows));
  }
}

Decoder::Matrix Decoder::matrix(const std::string& name, bool bias, const std::vector<uint32_t>* ids) const {
  const std::string weight = w_.has(name + ".w") ? name + ".w" : name;  // the LSTM's tensors have no suffix
  const auto shape = w_.shape(weight);
  Matrix m;
  m.cols = static_cast<int>(shape[0]);
  const size_t all = static_cast<size_t>(shape[1]), n = ids ? ids->size() : all, k = static_cast<size_t>(m.cols);
  m.rows = static_cast<int>(n);
  const size_t pad = panel_rows(n);
  const Int8Matrix* codes = w_.int8(weight);
  const float* f = codes ? nullptr : w_.host(weight).data();
  const float* b = nullptr;
  if (bias) {
    const auto& v = w_.host(name + ".b");
    if (v.size() != all) fail("bad shape of " + name);
    b = v.data();
    m.bias.assign(pad, 0.f);
  }
  if (codes && Wide8::usable(k)) {
    for (size_t i = 0; i < n; ++i) {
      if ((ids ? (*ids)[i] : i) >= all) fail("bad shape of " + name);
    }
    m.wide = Wide8::pack(codes->q.data(), codes->scale.data(), n, k, ids ? ids->data() : nullptr);
    if (b) {
      for (size_t i = 0; i < n; ++i) m.bias[i] = b[ids ? (*ids)[i] : i];
    }
    return m;
  }
  if (codes) {
    m.q.assign(pad * k, 0);
    m.scale.assign(pad, 0.f);
  } else {
    m.w.assign(pad * k, 0.f);
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t r = ids ? (*ids)[i] : i;
    if (r >= all) fail("bad shape of " + name);
    for (size_t c = 0; c < k; ++c) {
      const size_t at = i / kPanel * kPanel * k + c * kPanel + i % kPanel;
      if (codes) m.q[at] = codes->q[r * k + c];
      else m.w[at] = f[r * k + c];
    }
    if (codes) m.scale[i] = codes->scale[r];
    if (b) m.bias[i] = b[r];
  }
  return m;
}

void Decoder::embedding(uint32_t id, float* out) const {
  const size_t at = static_cast<size_t>(id) * dim_;
  if (emb_q_) {
    for (int i = 0; i < dim_; ++i) out[i] = static_cast<float>(emb_q_[at + i]) * emb_scale_[id];
  } else {
    std::copy_n(emb_w_ + at, dim_, out);
  }
}

Decoder::Decoder(const Weights& w) : w_(w) {
  const Config& cfg = w.cfg;
  const auto need = [](bool ok, const char* what) {
    if (!ok) fail(std::string("bad shape of ") + what);
  };
  const auto emb = w.shape("dec.emb");
  dim_ = static_cast<int>(emb[0]);
  vocab_ = static_cast<int>(emb[1]);
  if (const Int8Matrix* i = w.int8("dec.emb")) {
    emb_q_ = i->q.data();
    emb_scale_ = i->scale.data();
  } else {
    emb_w_ = w.host("dec.emb").data();
  }
  proj_dec_ = matrix("join.dec");
  const auto out = w.shape("join.out.w");
  joint_dim_ = static_cast<int>(out[0]);
  const int n_out = static_cast<int>(out[1]);
  need(proj_dec_.cols == dim_ && proj_dec_.rows == joint_dim_, "join.dec");
  if (w.has("join.dur.w")) {
    dur_ = matrix("join.dur");
    need(dur_.cols == joint_dim_ && dur_.rows >= 2, "join.dur");
  }
  if (w.has("dec.lstm.ih")) {
    ih_ = matrix("dec.lstm.ih", false);
    hh_ = matrix("dec.lstm.hh", false);
    lstm_proj_ = matrix("dec.lstm.proj", false);
    hidden_ = hh_.cols;
    need(ih_.rows == 4 * hidden_ && ih_.cols == dim_ && hh_.rows == 4 * hidden_ && lstm_proj_.rows == dim_ && lstm_proj_.cols == hidden_, "dec.lstm");
    need(static_cast<int>(w.host("dec.lstm.b").size()) == 4 * hidden_, "dec.lstm.b");
    const auto& lb = w.host("dec.lstm.b");
    ih_.bias.assign(panel_rows(lb.size()), 0.f);
    std::copy(lb.begin(), lb.end(), ih_.bias.begin());
    lstm_gate_ = w.host("dec.lstm.gate")[0];
  }
  const int k1 = cfg.conv2_k > 1 ? cfg.context + 1 - cfg.conv2_k : cfg.context;
  need(k1 >= 1 && dim_ % 4 == 0 && static_cast<int>(w.host("dec.conv.w").size()) == dim_ * 4 * k1, "dec.conv");
  if (cfg.conv2_k > 1) {
    need(static_cast<int>(w.host("dec.conv2.dw.w").size()) == dim_ * cfg.conv2_k, "dec.conv2.dw");
    c2_in_ = matrix("dec.conv2.in");
    c2_out_ = matrix("dec.conv2.out", false);
    need(c2_in_.cols == dim_ && c2_in_.rows == dim_ && c2_out_.cols == dim_ / 2 && c2_out_.rows == dim_, "dec.conv2");
    c2_gate_ = w.host("dec.conv2.gate")[0];
  }
  enc_dim_ = cfg.zap ? cfg.dim[0] * cfg.out_ds : *std::max_element(cfg.dim.begin(), cfg.dim.end());
  if (w.has("head.e.w")) {
    he_ = matrix("head.e");
    hd_ = matrix("head.d");
    out0_ = matrix("head.out0");
    out2_ = matrix("head.out2");
    att_ = matrix("head.att");
    head_dim_ = he_.rows;
    need(he_.cols == enc_dim_ && hd_.cols == dim_ && att_.cols == head_dim_ && att_.rows == 1 &&
             out0_.cols == 2 * head_dim_ + hd_.rows && out2_.cols == out0_.rows,
         "the end-of-turn head");
    need(static_cast<int>(w.host("head.pos").size()) == kHeadFrames * head_dim_, "head.pos");
    head_pos_ = w.host("head.pos").data();
  }
  // A language writes the shared block, the first language's block (unless that block is only its own) and its own,
  // without the pieces holding a letter only other languages may write.
  const int shared = cfg.shared, size = cfg.lang_size, n = cfg.n_langs;
  need(shared + size > 0 && shared + n * size <= n_out && n_out <= vocab_, "join.out");
  for (int k = 0; k < n; ++k) {
    const std::set<char32_t> mine(w.langs[k].own.begin(), w.langs[k].own.end());
    std::set<char32_t> theirs;
    for (const Lang& l : w.langs) {
      for (const char32_t c : l.own) {
        if (!mine.count(c)) theirs.insert(c);
      }
    }
    std::vector<uint32_t> ids;
    const int first = cfg.first_block_all || k == 0 ? shared + size : shared;
    for (int i = 0; i < first; ++i) ids.push_back(i);
    if (k != 0) {
      for (int i = shared + k * size; i < shared + (k + 1) * size; ++i) ids.push_back(i);
    }
    if (!theirs.empty()) {
      std::erase_if(ids, [&](uint32_t i) {
        if (i >= w.pieces.size()) return false;
        const std::u32string p = from_utf8(w.pieces[i]);
        return std::any_of(p.begin(), p.end(), [&](char32_t c) { return theirs.count(c) != 0; });
      });
    }
    if (ids.empty() || ids[0] != 0) fail("a language without the blank");
    out_.push_back(matrix("join.out", true, &ids));
    ids_.push_back(std::move(ids));
  }
  w.drop_codes();
}

// The decoder output before the joiner's projection: the gated convolutions over the last `context` tokens.
void Decoder::decoder_y(const std::vector<uint32_t>& ctx, std::vector<float>& y) const {
  const int d = dim_, c = w_.cfg.context, k2 = w_.cfg.conv2_k;
  const float* conv = w_.host("dec.conv.w").data();
  std::vector<float> rows(static_cast<size_t>(c) * d);
  for (int i = 0; i < c; ++i) {
    const uint32_t id = ctx[ctx.size() - c + i];
    embedding(id, rows.data() + static_cast<size_t>(i) * d);
  }
  const int k1 = k2 > 1 ? c + 1 - k2 : c;
  // grouped (4 channels) convolution of `k1` rows from row t, with a ReLU
  const auto grouped = [&](int t, float* out) {
    for (int o = 0; o < d; ++o) {
      const int g = o / 4;
      float a = 0;
      for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < k1; ++k) a += conv[(o * 4 + i) * k1 + k] * rows[static_cast<size_t>(t + k) * d + g * 4 + i];
      }
      out[o] = std::max(a, 0.f);
    }
  };
  y.assign(d, 0.f);
  if (k2 <= 1) {
    grouped(0, y.data());
    return;
  }
  std::vector<float> h1(static_cast<size_t>(k2) * d), dw(d), vg(d), mid(d / 2), res(d);
  for (int t = 0; t < k2; ++t) grouped(t, h1.data() + static_cast<size_t>(t) * d);
  const float* dw_w = w_.host("dec.conv2.dw.w").data();
  const float* dw_b = w_.host("dec.conv2.dw.b").data();
  for (int o = 0; o < d; ++o) {
    float a = dw_b[o];
    for (int t = 0; t < k2; ++t) a += dw_w[o * k2 + t] * h1[static_cast<size_t>(t) * d + o];
    dw[o] = a;
  }
  c2_in_.apply(dw.data(), vg);
  for (int j = 0; j < d / 2; ++j) mid[j] = vg[j] * (vg[d / 2 + j] * sigmoid(vg[d / 2 + j]));
  c2_out_.apply(mid.data(), res);
  for (int o = 0; o < d; ++o) y[o] = h1[static_cast<size_t>(k2 - 1) * d + o] + c2_gate_ * res[o];
}

// One step of torch.nn.LSTM (gate order i, f, g, o).
void Decoder::lstm_step(const float* x, std::vector<float>& h, std::vector<float>& c) const {
  const int n = hidden_;
  std::vector<float> g, r;
  ih_.apply(x, g);
  hh_.apply(h.data(), r);
  for (int j = 0; j < 4 * n; ++j) g[j] += r[j];
  lstm_cell(g.data(), c.data(), h.data(), static_cast<size_t>(n));
}

namespace {
// Calls f(first, m) over n items four at a time: the matrices take up to four rows of x in one pass.
template <typename F>
void fours(size_t n, F&& f) {
  for (size_t at = 0; at < n; at += 4) f(at, static_cast<int>(std::min<size_t>(4, n - at)));
}
}  // namespace

void Decoder::output(DecoderState* const* decs, size_t n) const {
  std::vector<std::vector<float>> y(n), p(n);
  for (size_t k = 0; k < n; ++k) decoder_y(decs[k]->ctx, y[k]);
  if (hidden_) {
    fours(n, [&](size_t at, int m) {
      const float* x[4];
      std::vector<float>* out[4];
      for (int j = 0; j < m; ++j) x[j] = decs[at + j]->h.data(), out[j] = &p[at + j];
      lstm_proj_.apply(x, m, out);
    });
    for (size_t k = 0; k < n; ++k) {
      for (int i = 0; i < dim_; ++i) y[k][i] += lstm_gate_ * p[k][i];
    }
  }
  if (w_.has("lang.dec")) {
    for (size_t k = 0; k < n; ++k) {
      const float* v = w_.host("lang.dec").data() + static_cast<size_t>(decs[k]->lang) * dim_;
      for (int i = 0; i < dim_; ++i) y[k][i] += v[i];
    }
  }
  fours(n, [&](size_t at, int m) {
    const float* x[4];
    std::vector<float>* out[4];
    for (int j = 0; j < m; ++j) x[j] = y[at + j].data(), out[j] = &decs[at + j]->out;
    proj_dec_.apply(x, m, out);
  });
}

const std::vector<float>* Decoder::InputCache::find(uint32_t id) const {
  for (const auto& [i, v] : at) {
    if (i == id) return &v;
  }
  return nullptr;
}

void Decoder::advance(DecoderState* const* decs, const uint32_t* ids, size_t n, InputCache& cache) const {
  for (size_t k = 0; k < n; ++k) {
    decs[k]->ctx.erase(decs[k]->ctx.begin());
    decs[k]->ctx.push_back(ids[k]);
  }
  if (hidden_) {
    // the input part of each token once: from the cache, or computed for the tokens not there
    std::vector<uint32_t> miss;
    for (size_t k = 0; k < n; ++k) {
      if (!cache.find(ids[k]) && std::find(miss.begin(), miss.end(), ids[k]) == miss.end()) miss.push_back(ids[k]);
    }
    std::vector<std::vector<float>> in(miss.size()), emb(miss.size(), std::vector<float>(dim_));
    fours(miss.size(), [&](size_t at, int m) {
      const float* x[4];
      std::vector<float>* out[4];
      for (int j = 0; j < m; ++j) {
        embedding(miss[at + j], emb[at + j].data());
        x[j] = emb[at + j].data(), out[j] = &in[at + j];
      }
      ih_.apply(x, m, out);
    });
    std::vector<std::vector<float>> g(n), r(n);
    for (size_t k = 0; k < n; ++k) {
      if (const std::vector<float>* c = cache.find(ids[k])) g[k] = *c;
      else g[k] = in[static_cast<size_t>(std::find(miss.begin(), miss.end(), ids[k]) - miss.begin())];
    }
    for (size_t i = 0; i < miss.size(); ++i) cache.at.emplace_back(miss[i], std::move(in[i]));
    if (cache.at.size() > 64) cache.at.erase(cache.at.begin(), cache.at.end() - 64);
    fours(n, [&](size_t at, int m) {
      const float* x[4];
      std::vector<float>* out[4];
      for (int j = 0; j < m; ++j) x[j] = decs[at + j]->h.data(), out[j] = &r[at + j];
      hh_.apply(x, m, out);
    });
    for (size_t k = 0; k < n; ++k) {
      for (int j = 0; j < 4 * hidden_; ++j) g[k][j] += r[k][j];
      lstm_cell(g[k].data(), decs[k]->c.data(), decs[k]->h.data(), static_cast<size_t>(hidden_));
    }
  }
  output(decs, n);
}

DecoderState Decoder::start(int lang) const {
  DecoderState dec;
  dec.lang = lang;
  dec.ctx.assign(w_.cfg.context, 0);
  dec.h.assign(hidden_, 0.f);
  dec.c.assign(hidden_, 0.f);
  if (hidden_) {  // training runs the LSTM over [blank] + labels
    std::vector<float> x(dim_);
    embedding(0, x.data());
    lstm_step(x.data(), dec.h, dec.c);
  }
  output(dec);
  return dec;
}

void Decoder::joint(const float* ep, const DecoderState& dec, std::vector<float>& h) const {
  h.resize(joint_dim_);
  tanh_add(ep, dec.out.data(), h.data(), joint_dim_);
}

void Decoder::logits(int lang, const std::vector<std::vector<float>>& h, size_t n, std::vector<std::vector<float>>& out) const {
  if (out.size() < n) out.resize(n);
  for (size_t at = 0; at < n; at += 4) {  // up to four hypotheses share each pass over the weights
    const int m = static_cast<int>(std::min<size_t>(4, n - at));
    const float* x[4];
    std::vector<float>* y[4];
    for (int j = 0; j < m; ++j) {
      x[j] = h[at + j].data();
      y[j] = &out[at + j];
    }
    out_[static_cast<size_t>(lang)].apply(x, m, y);
  }
}

std::vector<Token> Decoder::greedy(const Encoded& e, int lang, DecoderState& dec, uint32_t frame0) const {
  if (dec.lang != lang) {
    dec.lang = lang;
    output(dec);
  }
  if (dur_.rows) return greedy_tdt(e, lang, dec, frame0);
  std::vector<Token> tokens;
  std::vector<std::vector<float>> h(1), out(1);
  InputCache cache;
  for (int i = 0; i < e.t; ++i) {
    for (int sym = 0; sym < kMaxSymbols; ++sym) {
      joint(e.ep.data() + static_cast<size_t>(i) * joint_dim_, dec, h[0]);
      logits(lang, h, 1, out);
      const std::vector<float>& logit = out[0];
      size_t at = 0;
      for (size_t k = 1; k < logit.size(); ++k) {
        if (logit[k] > logit[at]) at = k;
      }
      const uint32_t id = ids_[lang][at];
      if (id == 0) break;
      tokens.push_back({id, frame0 + i, logit[at] - log_sum_exp(logit, logit[at])});
      advance(dec, id, cache);
    }
  }
  return tokens;
}

std::vector<Token> Decoder::greedy_tdt(const Encoded& e, int lang, DecoderState& dec, uint32_t frame0) const {
  std::vector<Token> tokens;
  std::vector<std::vector<float>> h(1), out(1);
  std::vector<float> dl;
  InputCache cache;
  const auto argmax = [](const std::vector<float>& v, size_t from) {
    size_t a = from;
    for (size_t j = from; j < v.size(); ++j) {
      if (v[j] > v[a]) a = j;
    }
    return a;
  };
  int i = dec.skip;
  while (i < e.t) {
    joint(e.ep.data() + static_cast<size_t>(i) * joint_dim_, dec, h[0]);
    logits(lang, h, 1, out);
    const std::vector<float>& logit = out[0];
    dur_.apply(h[0].data(), dl);
    const size_t at = argmax(logit, 0);
    const uint32_t id = ids_[lang][at];
    int d;
    if (id == 0) {
      d = static_cast<int>(argmax(dl, 1));  // a blank always moves on
      dec.run = 0;
    } else {
      d = static_cast<int>(argmax(dl, 0));
      tokens.push_back({id, frame0 + i, logit[at] - log_sum_exp(logit, logit[at])});
      advance(dec, id, cache);
      dec.run = d == 0 ? dec.run + 1 : 0;
      if (dec.run >= kTdtMaxSym) {
        d = 1;
        dec.run = 0;
      }
    }
    i += d;
  }
  dec.skip = i - e.t;
  return tokens;
}

// icefall's modified_beam_search: at most one token per frame; hypotheses with the same text are merged.
std::vector<Token> Decoder::beam_rnnt(const Encoded& e, int lang, int beam, const ContextGraph* context) const {
  struct Cand {
    float score;
    size_t hyp, at;
    float logp;
  };
  std::vector<Hyp> hyps{{start(lang)}};
  InputCache cache;
  const auto step = [&](DecoderState* const* d, const uint32_t* id, size_t n) { advance(d, id, n, cache); };
  std::vector<std::vector<float>> h, out;
  std::vector<Cand> cand;
  const auto& ids = ids_[lang];
  for (int i = 0; i < e.t; ++i) {
    cand.clear();
    h.resize(hyps.size());
    for (size_t n = 0; n < hyps.size(); ++n) joint(e.ep.data() + static_cast<size_t>(i) * joint_dim_, hyps[n].dec, h[n]);
    logits(lang, h, hyps.size(), out);
    for (size_t n = 0; n < hyps.size(); ++n) {
      const std::vector<float>& logit = out[n];
      const float lse = log_sum_exp(logit, maximum(logit));
      for (size_t k = 0; k < logit.size(); ++k) {
        float score = hyps[n].logp + logit[k] - lse;
        if (context && ids[k] != 0) score += context->step(hyps[n].context, ids[k]).second;
        keep_best(cand, static_cast<size_t>(beam), Cand{score, n, k, logit[k] - lse});
      }
    }
    std::vector<Hyp> next;
    for (const Cand& c : cand) {
      Hyp hy = hyps[c.hyp];
      hy.logp = c.score;
      if (const uint32_t id = ids[c.at]; id != 0) {
        if (context) hy.context = context->step(hy.context, id).first;
        hy.tokens.push_back({id, static_cast<uint32_t>(i), c.logp});
        hy.pending = true;
      }
      merge(next, std::move(hy));
    }
    advance_pending(next, step);
    hyps = std::move(next);
  }
  finalize(hyps, context);
  return best(hyps);
}

std::vector<Token> Decoder::beam_tdt(const Encoded& e, int lang, int beam, const ContextGraph* context) const {
  struct Top {
    float score;
    size_t at;
  };
  struct Cand {
    float score;
    size_t at;
    int d;
  };
  if (e.t == 0) return {};
  const auto& ids = ids_[lang];
  std::vector<std::vector<Hyp>> buckets(e.t);
  std::vector<Hyp> done;
  buckets[0] = {{start(lang)}};
  InputCache cache;
  const auto step = [&](DecoderState* const* d, const uint32_t* id, size_t n) { advance(d, id, n, cache); };
  std::vector<std::vector<float>> h, out;
  std::vector<float> ld;
  std::vector<Top> top;
  std::vector<Cand> cand;
  const auto log_softmax = [](std::vector<float>& v) {
    const float lse = log_sum_exp(v, maximum(v));
    for (float& x : v) x -= lse;
  };
  for (int i = 0; i < e.t; ++i) {
    std::vector<Hyp> cur = std::move(buckets[i]);
    for (int round = 0; round <= kTdtMaxSym && !cur.empty(); ++round) {
      const size_t keep = std::min<size_t>(beam, cur.size());
      for (size_t j = 0; j < keep; ++j) {  // the best `keep` to the front
        size_t at = j;
        for (size_t m = j + 1; m < cur.size(); ++m) {
          if (cur[m].logp > cur[at].logp) at = m;
        }
        std::swap(cur[j], cur[at]);
      }
      cur.resize(keep);
      advance_pending(cur, step);  // the decoder step, for the survivors only
      std::vector<Hyp> stay;  // zero-duration tokens: the same frame, next round
      h.resize(cur.size());
      for (size_t j = 0; j < cur.size(); ++j) joint(e.ep.data() + static_cast<size_t>(i) * joint_dim_, cur[j].dec, h[j]);
      logits(lang, h, cur.size(), out);
      for (size_t j = 0; j < cur.size(); ++j) {
        const Hyp& hy = cur[j];
        std::vector<float>& lt = out[j];
        log_softmax(lt);
        dur_.apply(h[j].data(), ld);
        log_softmax(ld);
        top.clear();
        for (size_t k = 0; k < lt.size(); ++k) {
          const float bonus = context && ids[k] != 0 ? context->step(hy.context, ids[k]).second : 0.f;
          keep_best(top, std::min<size_t>(beam, lt.size()), Top{lt[k] + bonus, k});
        }
        cand.clear();
        for (const Top& t : top) {
          for (int d = 0; d < static_cast<int>(ld.size()); ++d) {
            if (ids[t.at] == 0 && d == 0) continue;
            keep_best(cand, static_cast<size_t>(beam), Cand{hy.logp + t.score + ld[d], t.at, d});
          }
        }
        for (const Cand& c : cand) {
          Hyp nh = hy;
          nh.logp = c.score;
          if (const uint32_t id = ids[c.at]; id != 0) {
            if (context) nh.context = context->step(nh.context, id).first;
            nh.tokens.push_back({id, static_cast<uint32_t>(i), lt[c.at]});
            nh.pending = true;
          }
          if (c.d == 0) merge(stay, std::move(nh));
          else if (i + c.d >= e.t) merge(done, std::move(nh));
          else merge(buckets[i + c.d], std::move(nh));
        }
      }
      cur = std::move(stay);
    }
    advance_pending(cur, step);
    for (Hyp& hy : cur) {  // still on this frame after the zero-duration rounds: forced on by one
      merge(i + 1 >= e.t ? done : buckets[i + 1], std::move(hy));
    }
  }
  finalize(done, context);
  return best(done);
}

std::vector<Token> Decoder::search(const Encoded& e, int lang, int beam, const ContextGraph* context) const {
  if (beam > 1) return dur_.rows ? beam_tdt(e, lang, beam, context) : beam_rnnt(e, lang, beam, context);
  DecoderState dec = start(lang);
  return greedy(e, lang, dec, 0);
}

float Decoder::head(const Encoded& e, const std::vector<Token>& tokens) const {
  const int d = enc_dim_, hd = head_dim_, valid = std::clamp(e.t, 1, kHeadFrames);
  // the decoder output after the text tokens (without <eou>), and the LSTM over [blank] + them
  std::vector<uint32_t> ids;
  for (const Token& t : tokens) {
    if (t.id != kEouToken) ids.push_back(t.id);
  }
  std::vector<uint32_t> ctx(w_.cfg.context, 0);
  ctx.insert(ctx.end(), ids.begin(), ids.end());
  std::vector<float> y;
  decoder_y(ctx, y);
  if (hidden_) {
    std::vector<float> h(hidden_, 0.f), c(hidden_, 0.f), p;
    std::vector<float> in(dim_);
    embedding(0, in.data());
    lstm_step(in.data(), h, c);
    for (const uint32_t i : ids) {
      embedding(i, in.data());
      lstm_step(in.data(), h, c);
    }
    lstm_proj_.apply(h.data(), p);
    for (int i = 0; i < dim_; ++i) y[i] += lstm_gate_ * p[i];
  }
  std::vector<float> h(static_cast<size_t>(valid) * hd), sc(valid), row, one;
  for (int i = 0; i < valid; ++i) {
    he_.apply(e.enc.data() + static_cast<size_t>(e.t - valid + i) * d, row);
    gelu(row);
    const float* pos = head_pos_ + static_cast<size_t>(kHeadFrames - valid + i) * hd;
    for (int j = 0; j < hd; ++j) h[static_cast<size_t>(i) * hd + j] = row[j] + pos[j];
    att_.apply(h.data() + static_cast<size_t>(i) * hd, one);
    sc[i] = one[0];
  }
  const float m = maximum(sc);
  float z = 0;
  for (float& v : sc) z += (v = std::exp(v - m));
  std::vector<float> x(2 * hd, 0.f), dd, o0, o2;
  for (int i = 0; i < valid; ++i) {
    for (int j = 0; j < hd; ++j) x[j] += sc[i] / z * h[static_cast<size_t>(i) * hd + j];
  }
  std::copy_n(h.data() + static_cast<size_t>(valid - 1) * hd, hd, x.data() + hd);
  hd_.apply(y.data(), dd);
  gelu(dd);
  x.insert(x.end(), dd.begin(), dd.end());
  out0_.apply(x.data(), o0);
  gelu(o0);
  out2_.apply(o0.data(), o2);
  return sigmoid(o2[0]);
}

}  // namespace tinyasr
