#include "lm.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../../../../kernels/cpu/kyutai/gemv_bf16_avx2.h"

namespace mm_kyutai {

namespace vk = mm_kyutai_cpu;

void bf16_to_f32(const uint16_t* src, int64_t n, float* dst) {
  for (int64_t i = 0; i < n; ++i) {
    const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &u, 4);
  }
}

std::vector<float> bf16_vec(const TensorView& t) {
  std::vector<float> v(t.numel());
  if (t.dtype == "BF16") bf16_to_f32(t.bf16(), t.numel(), v.data());
  else if (t.dtype == "F32") std::memcpy(v.data(), t.f32(), v.size() * 4);
  else throw std::runtime_error("expected BF16/F32 tensor");
  return v;
}

namespace {
Lin lin_of(const TensorView& t, int64_t row0 = 0, int64_t rows = -1) {
  if (t.shape.size() != 2) throw std::runtime_error("linear weight must be 2-D");
  Lin l;
  l.k = t.shape[1];
  l.n = rows < 0 ? t.shape[0] - row0 : rows;
  if (row0 + l.n > t.shape[0]) throw std::runtime_error("linear row slice out of range");
  if (l.k % 16) throw std::runtime_error("K must be a multiple of 16");
  l.w = t.bf16() + row0 * l.k;
  return l;
}
}  // namespace

Lm::Lm(const SafeTensors& st, LmGeometry g, Pool* pool) : g_(std::move(g)), pool_(pool) {
  if (const char* v = std::getenv("MM_KYUTAI_GEMV")) gemv_v2_ = std::string(v) != "1";
  const int64_t D = g_.D;
  for (int64_t i = 0; i < g_.NL; ++i) {
    const std::string p = "transformer.layers." + std::to_string(i) + ".";
    BLayer l{};
    l.n1 = bf16_vec(st.get(p + "norm1.alpha"));
    l.n2 = bf16_vec(st.get(p + "norm2.alpha"));
    l.ncw = bf16_vec(st.get(p + "norm_cross.weight"));
    l.ncb = bf16_vec(st.get(p + "norm_cross.bias"));
    l.in_proj = lin_of(st.get(p + "self_attn.in_proj_weight"));
    l.out_proj = lin_of(st.get(p + "self_attn.out_proj.weight"));
    l.cq = lin_of(st.get(p + "cross_attention.in_proj_weight"), 0, D);  // query third; K/V from the voice
    l.co = lin_of(st.get(p + "cross_attention.out_proj.weight"));
    l.lin_in = lin_of(st.get(p + "gating.linear_in.weight"));
    l.lin_out = lin_of(st.get(p + "gating.linear_out.weight"));
    if (l.in_proj.n != 3 * D || l.lin_in.n != 2 * g_.FF || l.lin_out.k != g_.FF) throw std::runtime_error("backbone shapes");
    L_.push_back(std::move(l));
  }
  out_norm_ = bf16_vec(st.get("out_norm.alpha"));
  text_linear_ = lin_of(st.get("text_linear.weight"));
  g_.NTEXT = text_linear_.n;
  for (int64_t i = 0; i < g_.NDL; ++i) {
    const std::string p = "depformer.layers." + std::to_string(i) + ".";
    DLayer l;
    l.n1 = bf16_vec(st.get(p + "norm1.alpha"));
    l.n2 = bf16_vec(st.get(p + "norm2.alpha"));
    const auto& ip = st.get(p + "self_attn.in_proj_weight");
    const auto& op = st.get(p + "self_attn.out_proj.weight");
    for (int64_t s = 0; s < g_.NSETS; ++s) {
      l.in_proj.push_back(lin_of(ip, s * 3 * g_.DD, 3 * g_.DD));
      l.out_proj.push_back(lin_of(op, s * g_.DD, g_.DD));
      l.lin_in.push_back(lin_of(st.get(p + "gating." + std::to_string(s) + ".linear_in.weight")));
      l.lin_out.push_back(lin_of(st.get(p + "gating." + std::to_string(s) + ".linear_out.weight")));
    }
    if (ip.shape[0] != g_.NSETS * 3 * g_.DD) throw std::runtime_error("depformer in_proj sets");
    DL_.push_back(std::move(l));
  }
  for (int64_t s = 0; s < g_.NSETS; ++s) dep_in_.push_back(lin_of(st.get("depformer_in." + std::to_string(s) + ".weight")));
  for (int64_t q = 0; q < g_.NQ; ++q) heads_.push_back(lin_of(st.get("linears." + std::to_string(q) + ".weight")));
  g_.CARD = heads_[0].n;
  // embeddings
  for (int64_t q = 0; q < g_.NQ; ++q) {
    const auto& t = st.get("emb." + std::to_string(q) + ".weight");
    if (t.shape[1] != D) throw std::runtime_error("audio emb dim");
    audio_emb_.push_back(t.bf16());
  }
  const auto& te = st.get("text_emb.weight");
  text_vocab_ = te.shape[0];
  text_emb_ = te.bf16();
  text_out1_ = lin_of(st.get("text_emb.out1.weight"));
  text_out2_ = lin_of(st.get("text_emb.out2.weight"));
  for (int64_t q = 0; q + 1 < g_.NQ; ++q) {
    const auto& t = st.get("depformer_emb." + std::to_string(q) + ".weight");
    emb_rank_ = t.shape[1];
    dep_emb_.push_back(t.bf16());
    dep_low_rank_.push_back(lin_of(st.get("depformer_emb." + std::to_string(q) + ".low_rank.weight")));
  }
  dep_text_emb_ = st.get("depformer_text_emb.weight").bf16();
  dep_text_out1_ = lin_of(st.get("depformer_text_emb.out1.weight"));
  dep_text_out2_ = lin_of(st.get("depformer_text_emb.out2.weight"));
  // RoPE: freqs = exp(arange(HD/2) * (-log(max_period) * 2 / HD)), fp32 as in moshi apply_rope
  rope_freq_.resize(g_.HD / 2);
  const float c = static_cast<float>(-std::log(static_cast<double>(g_.max_period)) * 2.0 / static_cast<double>(g_.HD));
  for (int64_t i = 0; i < g_.HD / 2; ++i) rope_freq_[i] = std::exp(static_cast<float>(i) * c);
}

int64_t Lm::quantize(int bb, int dep) {
  int64_t total = 0;
  auto q = [&](Lin& l, int bits) {
    if (!bits) return;
    if (l.k % 32) throw std::runtime_error("quantize: K % 32 != 0");
    const int64_t rb = vk::pq::row_bytes(bits, l.k);
    qstore_.emplace_back(static_cast<size_t>(rb * l.n));
    auto& buf = qstore_.back();
    pool_->run([&](int tid, int nt) {
      int64_t n0, n1;
      split(l.n, tid, nt, 1, n0, n1);
      for (int64_t n = n0; n < n1; ++n) vk::pq::quantize_row(l.w + n * l.k, l.k, bits, buf.data() + n * rb);
    });
    l.q = buf.data();
    l.qbits = bits;
    total += static_cast<int64_t>(buf.size());
  };
  for (auto& L : L_) { q(L.in_proj, bb); q(L.out_proj, bb); q(L.cq, bb); q(L.co, bb); q(L.lin_in, bb); q(L.lin_out, bb); }
  q(text_linear_, bb);
  for (auto& L : DL_)
    for (int64_t s = 0; s < g_.NSETS; ++s) { q(L.in_proj[s], dep); q(L.out_proj[s], dep); q(L.lin_in[s], dep); q(L.lin_out[s], dep); }
  for (auto& l : dep_in_) q(l, dep);
  for (auto& l : heads_) q(l, dep);
  return total;
}

void Lm::gemv(const Lin& l, const float* X, int64_t M, float* Y) {
  const int64_t N = l.n, K = l.k;
  const uint16_t* W = l.w;
  if (l.q) {
    pool_->run([&](int tid, int nt) {
      int64_t n0, n1;
      split(N, tid, nt, 4, n0, n1);
      if (n0 < n1) vk::pq::gemv_range(l.q, l.qbits, K, X, K, M, Y, N, n0, n1);
    });
    return;
  }
  if (gemv_v2_) {
    pool_->run([&](int tid, int nt) {
      int64_t n0, n1;
      split(N, tid, nt, 4, n0, n1);
      if (n0 < n1) vk::v2::gemv_bf16_range(W, K, X, K, M, Y, N, n0, n1);
    });
    return;
  }
  pool_->run([&](int tid, int nt) {
    int64_t n0, n1;
    split(N, tid, nt, 4, n0, n1);
    if (n0 < n1) vk::gemv_bf16_range(W, K, X, K, M, Y, N, n0, n1);
  });
}

void Lm::alloc_slots(int64_t nslots) {
  nslots_ = nslots;
  pos_.assign(nslots, 0);
  kcache_.assign(L_.size(), {});
  vcache_.assign(L_.size(), {});
  for (size_t l = 0; l < L_.size(); ++l) {
    // Only positions written by the current request are ever read, so slots are reused without zeroing.
    kcache_[l].resize(static_cast<size_t>(nslots * g_.CTX * g_.D));
    vcache_[l].resize(static_cast<size_t>(nslots * g_.CTX * g_.D));
  }
}

// ScaledEmbedding(input) for the backbone: audio = plain lookup (zero_idx -1 -> zeros); text = demuxed
// (left = in % V, right = in // V - 1) through out1/out2. The sum order follows LMModel.forward_text.
void Lm::embed_row(const int64_t* seq, const Voice& v, float* x) const {
  const int64_t D = g_.D;
  std::vector<float> e(D);
  bool first = true;
  for (int64_t cb = 0; cb < g_.NQ; ++cb) {
    const int64_t t = seq[cb + 1];
    if (t == -1) std::fill(e.begin(), e.end(), 0.f);
    else bf16_to_f32(audio_emb_[cb] + std::max<int64_t>(t, 0) * D, D, e.data());
    if (first) { std::memcpy(x, e.data(), D * 4); first = false; }
    else for (int64_t i = 0; i < D; ++i) x[i] += e[i];
  }
  // text (demux)
  const int64_t tok = seq[0];
  std::vector<float> te(D, 0.f);
  if (tok != -1) {
    const int64_t in = std::max<int64_t>(tok, 0);
    const int64_t left = in % text_vocab_;
    const int64_t right = in / text_vocab_ - 1;
    std::vector<float> le(D), y1(D);
    bf16_to_f32(text_emb_ + left * D, D, le.data());
    vk::gemv_bf16_range(text_out1_.w, text_out1_.k, le.data(), D, 1, y1.data(), D, 0, D);
    if (right >= 0) {
      std::vector<float> re(D), y2(D);
      bf16_to_f32(text_emb_ + right * D, D, re.data());
      vk::gemv_bf16_range(text_out2_.w, text_out2_.k, re.data(), D, 1, y2.data(), D, 0, D);
      for (int64_t i = 0; i < D; ++i) te[i] = y1[i] + y2[i];
    } else {
      for (int64_t i = 0; i < D; ++i) te[i] = y1[i] + 0.0f;
    }
  }
  for (int64_t i = 0; i < D; ++i) x[i] += te[i];
  for (int64_t i = 0; i < D; ++i) x[i] += v.cond_sum[i];
}


void Lm::embed_rows(const int64_t* seqs, int64_t ns, int64_t n, const Voice* const* voices, float* x) {
  const int64_t D = g_.D;
  std::vector<float> e(D), le(n * D), re(n * D), y1(n * D), y2(n * D);
  std::vector<int64_t> rrow;  // rows with a second text stream
  int64_t nr = 0;
  std::vector<int64_t> lrow;
  int64_t nl = 0;
  for (int64_t b = 0; b < n; ++b) {
    const int64_t* seq = seqs + b * ns;
    float* xb = x + b * D;
    for (int64_t cb = 0; cb < g_.NQ; ++cb) {
      const int64_t t = seq[cb + 1];
      if (t == -1) std::fill(e.begin(), e.end(), 0.f);
      else bf16_to_f32(audio_emb_[cb] + std::max<int64_t>(t, 0) * D, D, e.data());
      if (cb == 0) std::memcpy(xb, e.data(), D * 4);
      else for (int64_t i = 0; i < D; ++i) xb[i] += e[i];
    }
    const int64_t tok = seq[0];
    if (tok != -1) {
      const int64_t in = std::max<int64_t>(tok, 0);
      bf16_to_f32(text_emb_ + (in % text_vocab_) * D, D, le.data() + nl * D);
      lrow.push_back(b);
      ++nl;
      const int64_t right = in / text_vocab_ - 1;
      if (right >= 0) {
        bf16_to_f32(text_emb_ + right * D, D, re.data() + nr * D);
        rrow.push_back(b);
        ++nr;
      }
    }
  }
  if (nl) gemv(text_out1_, le.data(), nl, y1.data());
  if (nr) gemv(text_out2_, re.data(), nr, y2.data());
  std::vector<float> te(D);
  int64_t li = 0, ri = 0;
  for (int64_t b = 0; b < n; ++b) {
    float* xb = x + b * D;
    std::fill(te.begin(), te.end(), 0.f);
    if (li < nl && lrow[li] == b) {
      const float* a = y1.data() + li * D;
      if (ri < nr && rrow[ri] == b) {
        const float* c = y2.data() + ri * D;
        for (int64_t i = 0; i < D; ++i) te[i] = a[i] + c[i];
        ++ri;
      } else {
        for (int64_t i = 0; i < D; ++i) te[i] = a[i] + 0.0f;
      }
      ++li;
    }
    for (int64_t i = 0; i < D; ++i) xb[i] += te[i];
    const float* cs = voices[b]->cond_sum.data();
    for (int64_t i = 0; i < D; ++i) xb[i] += cs[i];
  }
}

void Lm::dep_embed_rows(int64_t cb, const int64_t* tokens, int64_t n, float* out) {
  const int64_t R = emb_rank_, DD = g_.DD;
  std::vector<float> le(n * R), re(n * R), y2(n * DD);
  std::vector<int64_t> rows_l, rows_r;
  for (int64_t b = 0; b < n; ++b) {
    const int64_t token = tokens[b];
    if (token == -1) continue;
    const int64_t in = std::max<int64_t>(token, 0);
    if (cb == 0) {
      bf16_to_f32(dep_text_emb_ + (in % text_vocab_) * R, R, le.data() + rows_l.size() * R);
      rows_l.push_back(b);
      const int64_t right = in / text_vocab_ - 1;
      if (right >= 0) {
        bf16_to_f32(dep_text_emb_ + right * R, R, re.data() + rows_r.size() * R);
        rows_r.push_back(b);
      }
    } else {
      bf16_to_f32(dep_emb_[cb - 1] + in * R, R, le.data() + rows_l.size() * R);
      rows_l.push_back(b);
    }
  }
  std::vector<float> y1(n * DD);
  const Lin& l1 = cb == 0 ? dep_text_out1_ : dep_low_rank_[cb - 1];
  if (!rows_l.empty()) gemv(l1, le.data(), static_cast<int64_t>(rows_l.size()), y1.data());
  if (!rows_r.empty()) gemv(dep_text_out2_, re.data(), static_cast<int64_t>(rows_r.size()), y2.data());
  std::fill(out, out + n * DD, 0.f);
  size_t ri = 0;
  for (size_t j = 0; j < rows_l.size(); ++j) {
    const int64_t b = rows_l[j];
    float* o = out + b * DD;
    std::memcpy(o, y1.data() + j * DD, DD * 4);
    if (cb == 0 && ri < rows_r.size() && rows_r[ri] == b) {
      for (int64_t i = 0; i < DD; ++i) o[i] += y2[ri * DD + i];
      ++ri;
    }
  }
}

void Lm::dep_embed(int64_t cb, int64_t token, float* out) const {
  const int64_t R = emb_rank_, DD = g_.DD;
  if (token == -1) {
    std::fill(out, out + DD, 0.f);
    return;
  }
  const int64_t in = std::max<int64_t>(token, 0);
  std::vector<float> le(R);
  if (cb == 0) {  // depformer_text_emb: demuxed, out1/out2 (rank 128 -> DD)
    const int64_t left = in % text_vocab_, right = in / text_vocab_ - 1;
    bf16_to_f32(dep_text_emb_ + left * R, R, le.data());
    vk::gemv_bf16_range(dep_text_out1_.w, R, le.data(), R, 1, out, DD, 0, DD);
    if (right >= 0) {
      std::vector<float> re(R), y2(DD);
      bf16_to_f32(dep_text_emb_ + right * R, R, re.data());
      vk::gemv_bf16_range(dep_text_out2_.w, R, re.data(), R, 1, y2.data(), DD, 0, DD);
      for (int64_t i = 0; i < DD; ++i) out[i] += y2[i];
    }
  } else {        // depformer_emb[cb-1]: lookup (rank 128) then low_rank linear
    bf16_to_f32(dep_emb_[cb - 1] + in * R, R, le.data());
    vk::gemv_bf16_range(dep_low_rank_[cb - 1].w, R, le.data(), R, 1, out, DD, 0, DD);
  }
}

void Lm::backbone(float* x, const int64_t* slots, const Voice* const* voices, int64_t B, float* hid, float* logits) {
  const int64_t D = g_.D, H = g_.H, HD = g_.HD, CTX = g_.CTX, FF = g_.FF;
  std::vector<float> h(B * D), qkv(B * 3 * D), att(B * D), y(B * D), u(B * 2 * FF), gg(B * FF);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  for (size_t li = 0; li < L_.size(); ++li) {
    auto& l = L_[li];
    for (int64_t b = 0; b < B; ++b) rms_norm(x + b * D, l.n1.data(), 1e-8f, D, h.data() + b * D);
    gemv(l.in_proj, h.data(), B, qkv.data());
    for (int64_t b = 0; b < B; ++b) {
      float* q = qkv.data() + b * 3 * D;
      float* k = q + D;
      const float* v = q + 2 * D;
      const float t = static_cast<float>(pos_[slots[b]]);
      for (int64_t hh = 0; hh < H; ++hh) {
        for (int64_t i = 0; i < HD / 2; ++i) {
          const float ang = rope_freq_[i] * t;
          const float cr = std::cos(ang), ci = std::sin(ang);
          float* qp = q + hh * HD + 2 * i;
          float* kp = k + hh * HD + 2 * i;
          const float qr = qp[0], qi = qp[1], kr = kp[0], ki = kp[1];
          qp[0] = qr * cr - qi * ci;
          qp[1] = qr * ci + qi * cr;
          kp[0] = kr * cr - ki * ci;
          kp[1] = kr * ci + ki * cr;
        }
      }
      const int64_t ring = pos_[slots[b]] % CTX;
      std::memcpy(kcache_[li].data() + (slots[b] * CTX + ring) * D, k, D * sizeof(float));
      std::memcpy(vcache_[li].data() + (slots[b] * CTX + ring) * D, v, D * sizeof(float));
    }
    par_blocks(*pool_, B * H, [&](int64_t t0, int64_t t1) {
      std::vector<float> s;
      std::vector<int32_t> idx;
      for (int64_t t = t0; t < t1; ++t) {
        const int64_t b = t / H, hh = t % H;
        const int64_t p = pos_[slots[b]];
        const int64_t first = std::max<int64_t>(0, p - CTX + 1);
        idx.clear();
        for (int64_t j = first; j <= p; ++j) idx.push_back(static_cast<int32_t>(j % CTX));
        attend(qkv.data() + b * 3 * D + hh * HD, kcache_[li].data() + slots[b] * CTX * D + hh * HD,
               vcache_[li].data() + slots[b] * CTX * D + hh * HD, D, idx.data(), static_cast<int64_t>(idx.size()), HD,
               scale, att.data() + b * D + hh * HD, s);
      }
    });
    gemv(l.out_proj, att.data(), B, y.data());
    for (int64_t i = 0; i < B * D; ++i) x[i] += y[i];
    // cross-attention (LayerNorm, query projection, the row's voice K/V)
    for (int64_t b = 0; b < B; ++b) layer_norm(x + b * D, l.ncw.data(), l.ncb.data(), 1e-5f, D, h.data() + b * D);
    gemv(l.cq, h.data(), B, qkv.data());
    par_blocks(*pool_, B * H, [&](int64_t t0, int64_t t1) {
      std::vector<float> s;
      std::vector<int32_t> idx;
      for (int64_t t = t0; t < t1; ++t) {
        const int64_t hh = t / B, b = t % B;  // head-major: one head's voice K/V is reused across rows in cache
        const Voice& v = *voices[b];
        idx.resize(v.tc);
        for (int64_t j = 0; j < v.tc; ++j) idx[j] = static_cast<int32_t>(j);
        attend(qkv.data() + b * D + hh * HD, v.ck.data() + li * v.tc * D + hh * HD, v.cv.data() + li * v.tc * D + hh * HD,
               D, idx.data(), v.tc, HD, scale, att.data() + b * D + hh * HD, s);
      }
    });
    gemv(l.co, att.data(), B, y.data());
    for (int64_t i = 0; i < B * D; ++i) x[i] += y[i];
    // gated FFN
    for (int64_t b = 0; b < B; ++b) rms_norm(x + b * D, l.n2.data(), 1e-8f, D, h.data() + b * D);
    gemv(l.lin_in, h.data(), B, u.data());
    for (int64_t b = 0; b < B; ++b)
      for (int64_t i = 0; i < FF; ++i) gg[b * FF + i] = silu(u[b * 2 * FF + i]) * u[b * 2 * FF + FF + i];
    gemv(l.lin_out, gg.data(), B, y.data());
    for (int64_t i = 0; i < B * D; ++i) x[i] += y[i];
  }
  for (int64_t b = 0; b < B; ++b) pos_[slots[b]] += 1;
  for (int64_t b = 0; b < B; ++b) rms_norm(x + b * D, out_norm_.data(), 1e-8f, D, hid + b * D);
  gemv(text_linear_, hid, B, logits);
}

void Lm::depformer_substep(int64_t cb, const float* hid, const float* tok, int64_t Bd, DepFrame& fr, float* logits) {
  const int64_t DD = g_.DD, DH = g_.DH, DHD = g_.DHD, DFF = g_.DFF, NQ = g_.NQ;
  const int64_t nl = static_cast<int64_t>(DL_.size());
  if (cb == 0) {
    fr.rows = Bd;
    fr.dk.assign(static_cast<size_t>(nl * Bd * NQ * DD), 0.f);
    fr.dv.assign(static_cast<size_t>(nl * Bd * NQ * DD), 0.f);
    fr.depin.assign(dep_in_.size(), std::vector<float>());
    fr.depin_valid.assign(dep_in_.size(), 0);
  }
  const int64_t s = g_.sched[cb];
  // depformer_in[s](hidden) is identical for every codebook sharing weight set s within a frame: compute once.
  if (!fr.depin_valid[s]) {
    fr.depin[s].resize(Bd * DD);
    gemv(dep_in_[s], hid, Bd, fr.depin[s].data());
    fr.depin_valid[s] = 1;
  }
  std::vector<float> x(Bd * DD), h(Bd * DD), qkv(Bd * 3 * DD), att(Bd * DD), y(Bd * DD), u(Bd * 2 * DFF), gg(Bd * DFF);
  for (int64_t i = 0; i < Bd * DD; ++i) x[i] = fr.depin[s][i] + tok[i];
  const float scale = 1.0f / std::sqrt(static_cast<float>(DHD));
  for (int64_t li = 0; li < nl; ++li) {
    auto& l = DL_[li];
    for (int64_t b = 0; b < Bd; ++b) rms_norm(x.data() + b * DD, l.n1.data(), 1e-8f, DD, h.data() + b * DD);
    gemv(l.in_proj[s], h.data(), Bd, qkv.data());
    float* kbase = fr.dk.data() + li * Bd * NQ * DD;
    float* vbase = fr.dv.data() + li * Bd * NQ * DD;
    for (int64_t b = 0; b < Bd; ++b) {
      std::memcpy(kbase + (b * NQ + cb) * DD, qkv.data() + b * 3 * DD + DD, DD * sizeof(float));
      std::memcpy(vbase + (b * NQ + cb) * DD, qkv.data() + b * 3 * DD + 2 * DD, DD * sizeof(float));
    }
    std::vector<int32_t> idx(cb + 1);
    for (int64_t j = 0; j <= cb; ++j) idx[j] = static_cast<int32_t>(j);
    par_blocks(*pool_, Bd * DH, [&](int64_t t0, int64_t t1) {
      std::vector<float> sc;
      for (int64_t t = t0; t < t1; ++t) {
        const int64_t b = t / DH, hh = t % DH;
        attend(qkv.data() + b * 3 * DD + hh * DHD, kbase + b * NQ * DD + hh * DHD, vbase + b * NQ * DD + hh * DHD, DD,
               idx.data(), cb + 1, DHD, scale, att.data() + b * DD + hh * DHD, sc);
      }
    });
    gemv(l.out_proj[s], att.data(), Bd, y.data());
    for (int64_t i = 0; i < Bd * DD; ++i) x[i] += y[i];
    for (int64_t b = 0; b < Bd; ++b) rms_norm(x.data() + b * DD, l.n2.data(), 1e-8f, DD, h.data() + b * DD);
    gemv(l.lin_in[s], h.data(), Bd, u.data());
    for (int64_t b = 0; b < Bd; ++b)
      for (int64_t i = 0; i < DFF; ++i) gg[b * DFF + i] = silu(u[b * 2 * DFF + i]) * u[b * 2 * DFF + DFF + i];
    gemv(l.lin_out[s], gg.data(), Bd, y.data());
    for (int64_t i = 0; i < Bd * DD; ++i) x[i] += y[i];
  }
  gemv(heads_[cb], x.data(), Bd, logits);
}

}  // namespace mm_kyutai
