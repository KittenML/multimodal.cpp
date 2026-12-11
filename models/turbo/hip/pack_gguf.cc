// GGUF -> turbo.vcpack tensors for the HIP route: rebuilds every tensor tools/make_pack.py writes, from the GGML route's
// Chatterbox Turbo GGUF (audio.cpp logical names + Perth tensors). Checked tensor by tensor against a make_pack.py pack
// (tools/gguf_pack_check.cc): all 1500 numeric tensors present with the same shapes, Q8_0 ones within quantisation
// error, the rest bit-exact.
#include <cmath>
#include <cstring>
#include <functional>

#include "../../../core/src/registry/json_lite.h"
#include "../gguf_read.h"
#include "pack.h"

namespace tth {

void Pack::put(const std::string& name, std::vector<uint8_t> bytes, int dtype, std::vector<int64_t> dims) {
  owned_.push_back(std::move(bytes));
  PackTensor t;
  t.dtype = dtype;
  t.dims = std::move(dims);
  t.data = owned_.back().data();
  t.nbytes = owned_.back().size();
  t_[name] = std::move(t);
}

void Pack::view(const std::string& name, const void* data, uint64_t nbytes, int dtype, std::vector<int64_t> dims) {
  PackTensor t;
  t.dtype = dtype;
  t.dims = std::move(dims);
  t.data = data;
  t.nbytes = nbytes;
  t_[name] = std::move(t);
}

namespace {
using turbo_gguf::dequant;
using F = std::vector<float>;
using Dims = std::vector<int64_t>;

std::vector<uint8_t> bytes_of(const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  return std::vector<uint8_t>(b, b + n);
}
F conv_w(const turbo_gguf::Tensor& t, Dims* dims) {  // torch [Co][Ci][K] -> [Co][K][Ci]
  if (t.shape.size() != 3) throw std::runtime_error("conv weight is not rank 3");
  const int64_t Co = t.shape[0], Ci = t.shape[1], K = t.shape[2];
  const F a = dequant(t);
  F o(a.size());
  for (int64_t c = 0; c < Co; ++c)
    for (int64_t i = 0; i < Ci; ++i)
      for (int64_t k = 0; k < K; ++k) o[(size_t)((c * K + k) * Ci + i)] = a[(size_t)((c * Ci + i) * K + k)];
  *dims = {Co, K, Ci};
  return o;
}
F matvec(const F& w, int64_t O, int64_t I, const F& x, const F* b) {
  F y((size_t)O);
  for (int64_t o = 0; o < O; ++o) {
    float acc = 0;
    for (int64_t i = 0; i < I; ++i) acc += w[(size_t)(o * I + i)] * x[(size_t)i];
    y[(size_t)o] = acc + (b ? (*b)[(size_t)o] : 0.f);
  }
  return y;
}
F hann(int n) {  // periodic
  F w((size_t)n);
  for (int i = 0; i < n; ++i) w[(size_t)i] = (float)(0.5 - 0.5 * std::cos(2 * M_PI * i / n));
  return w;
}
}  // namespace

bool Pack::load_gguf(std::string* err) {
  try {
    const turbo_gguf::File g = turbo_gguf::parse(static_cast<const uint8_t*>(map_), size_);
    auto f32 = [&](const std::string& name, const F& v, Dims d) { put(name, bytes_of(v.data(), v.size() * 4), 0, std::move(d)); };
    auto copy = [&](const std::string& name, const std::string& src) {  // same layout
      const turbo_gguf::Tensor& t = g.at(src);
      if (t.type == 26) put(name, bytes_of(t.data, (size_t)t.numel() * 4), 1, t.shape);
      // render linears stay Q8_0 (s3gen.cu dequantises each into scratch before its GEMM)
      else if (t.type == 8 && t.shape.size() == 2 && name.rfind("t3.", 0) != 0) view(name, t.data, (uint64_t)t.numel() / 32 * 34, 3, t.shape);
      else f32(name, dequant(t), t.shape);
    };
    auto conv = [&](const std::string& name, const std::string& src) {
      Dims d;
      const F v = conv_w(g.at(src), &d);
      f32(name, v, d);
    };
    auto k1 = [&](const std::string& name, const std::string& src) {  // [Co][Ci][1] -> [Co][Ci]
      const auto& t = g.at(src);
      f32(name, dequant(t), {t.shape[0], t.shape[1]});
    };
    auto trans = [&](const std::string& name, const std::string& src) {  // [out][in] -> [in][out]
      const auto& t = g.at(src);
      const int64_t O = t.shape[0], I = t.shape[1];
      const F a = dequant(t);
      F o(a.size());
      for (int64_t r = 0; r < O; ++r)
        for (int64_t c = 0; c < I; ++c) o[(size_t)(c * O + r)] = a[(size_t)(r * I + c)];
      f32(name, o, {I, O});
    };
    auto cat0 = [&](const std::string& name, const std::vector<std::string>& srcs) {  // concatenate along dim 0
      bool q8 = true;
      for (const auto& s : srcs) q8 = q8 && g.at(s).type == 8 && g.at(s).shape.size() == 2 && g.at(s).shape[1] == g.at(srcs[0]).shape[1];
      if (q8) {  // Q8_0 rows concatenate as bytes
        std::vector<uint8_t> o;
        Dims d;
        for (const auto& s : srcs) {
          const auto& t = g.at(s);
          o.insert(o.end(), t.data, t.data + t.numel() / 32 * 34);
          if (d.empty()) d = t.shape;
          else d[0] += t.shape[0];
        }
        put(name, std::move(o), 3, d);
        return;
      }
      F o;
      Dims d;
      for (const auto& s : srcs) {
        const auto& t = g.at(s);
        const F a = dequant(t);
        o.insert(o.end(), a.begin(), a.end());
        if (d.empty()) d = t.shape;
        else d[0] += t.shape[0];
      }
      f32(name, o, d);
    };
    // ---------------- T3 ----------------
    // Q8_0 matrices and tables stay Q8_0 (views into the mapping; t3_pack.cc keeps them Q8_0 on the device).
    auto q8 = [&](const std::string& name, const std::string& src) {
      const auto& t = g.at(src);
      if (t.type != 8 || t.shape.size() != 2) return false;
      view(name, t.data, (uint64_t)t.numel() / 32 * 34, 3, t.shape);
      return true;
    };
    if (!q8("t3.wpe_q8", "t3/wpe.weight")) copy("t3.wpe", "t3/wpe.weight");
    if (!q8("t3.text_emb_q8", "t3/text_emb.weight")) copy("t3.text_emb", "t3/text_emb.weight");
    if (!q8("t3.speech_emb_q8", "t3/speech_emb.weight")) copy("t3.speech_emb", "t3/speech_emb.weight");
    copy("t3.ln_f.w", "t3/output_norm.weight");
    copy("t3.ln_f.b", "t3/output_norm.bias");
    if (q8("t3.head_q8", "t3/speech_head.weight")) {  // [V][D]; t3_pack.cc pads to 6592 rows
      const auto& W = g.at("t3/speech_head.weight");
      const int64_t Vp = (W.shape[0] + 63) / 64 * 64;
      F hb((size_t)Vp, 0.f);
      const F b = dequant(g.at("t3/speech_head.bias"));
      std::copy(b.begin(), b.end(), hb.begin());
      f32("t3.head_b", hb, {Vp});
    } else {
      const auto& W = g.at("t3/speech_head.weight");  // [V][D] -> head_t [D][Vpad], Vpad = multiple of 64
      const int64_t V = W.shape[0], D = W.shape[1], Vp = (V + 63) / 64 * 64;
      const F w = dequant(W), b = dequant(g.at("t3/speech_head.bias"));
      F ht((size_t)(D * Vp), 0.f), hb((size_t)Vp, 0.f);
      for (int64_t v = 0; v < V; ++v)
        for (int64_t d = 0; d < D; ++d) ht[(size_t)(d * Vp + v)] = w[(size_t)(v * D + d)];
      std::copy(b.begin(), b.end(), hb.begin());
      f32("t3.head_t", ht, {D, Vp});
      f32("t3.head_b", hb, {Vp});
    }
    auto mat = [&](const std::string& name, const std::string& src) {
      if (!q8(name + "_q8", src)) trans(name, src);
    };
    for (int l = 0; g.has("t3/blk." + std::to_string(l) + ".attn_qkv.weight"); ++l) {
      const std::string p = "t3.h" + std::to_string(l) + ".", b = "t3/blk." + std::to_string(l) + ".";
      copy(p + "ln1_w", b + "attn_norm.weight");
      copy(p + "ln1_b", b + "attn_norm.bias");
      mat(p + "attn_w", b + "attn_qkv.weight");
      copy(p + "attn_b", b + "attn_qkv.bias");
      mat(p + "proj_w", b + "attn_output.weight");
      copy(p + "proj_b", b + "attn_output.bias");
      copy(p + "ln2_w", b + "ffn_norm.weight");
      copy(p + "ln2_b", b + "ffn_norm.bias");
      mat(p + "fc_w", b + "ffn_fc.weight");
      copy(p + "fc_b", b + "ffn_fc.bias");
      mat(p + "fcp_w", b + "ffn_proj.weight");
      copy(p + "fcp_b", b + "ffn_proj.bias");
    }
    {
      int64_t P = 0, D = 0;
      const F pre = turbo_gguf::t3_prefix(g, &P, &D);
      f32("t3.prefix", pre, {P, D});
    }
    // ---------------- flow (S3Gen token-to-mel) ----------------
    const std::string FL = "s3gen/flow.", E = FL + "encoder.", S = FL + "decoder.estimator.";
    copy("flow.input_embedding", FL + "input_embedding.weight");
    copy("flow.prompt_token", "conds/gen.prompt_token");
    copy("flow.prompt_feat", "conds/gen.prompt_feat");
    {
      const F spk = turbo_gguf::spk_cond(g);
      f32("flow.spks", spk, {(int64_t)spk.size()});
    }
    copy("flow.encoder_proj.w", FL + "encoder_proj.weight");
    copy("flow.encoder_proj.b", FL + "encoder_proj.bias");
    copy("enc.embed.lin.w", E + "embed.out.0.weight");
    copy("enc.embed.lin.b", E + "embed.out.0.bias");
    copy("enc.embed.ln.w", E + "embed.out.1.weight");
    copy("enc.embed.ln.b", E + "embed.out.1.bias");
    {  // EspnetRelPositionalEncoding table: [pe_positive reversed; pe_negative[1:]], d_model 512, max_len 5000
      const int d = 512, L = 5000;
      F pe((size_t)(2 * L - 1) * d);
      for (int j = 0; j < d; j += 2) {
        const float div = std::exp((float)j * (float)(-(std::log(10000.0) / d)));
        for (int pos = 0; pos < L; ++pos) {
          const float a = (float)pos * div, na = (float)(-pos) * div;
          float* rp = &pe[(size_t)(L - 1 - pos) * d];
          rp[j] = std::sin(a);
          rp[j + 1] = std::cos(a);
          if (pos > 0) {
            float* rn = &pe[(size_t)(L - 1 + pos) * d];
            rn[j] = std::sin(na);
            rn[j + 1] = std::cos(na);
          }
        }
      }
      f32("enc.pe", pe, {2 * L - 1, d});
    }
    conv("enc.pre.c1.w", E + "pre_lookahead_layer.conv1.weight");
    copy("enc.pre.c1.b", E + "pre_lookahead_layer.conv1.bias");
    conv("enc.pre.c2.w", E + "pre_lookahead_layer.conv2.weight");
    copy("enc.pre.c2.b", E + "pre_lookahead_layer.conv2.bias");
    auto conformer = [&](const std::string& p, const std::string& s) {
      copy(p + "nm.w", s + "norm_mha.weight");
      copy(p + "nm.b", s + "norm_mha.bias");
      cat0(p + "qkv.w", {s + "self_attn.linear_q.weight", s + "self_attn.linear_k.weight", s + "self_attn.linear_v.weight"});
      cat0(p + "qkv.b", {s + "self_attn.linear_q.bias", s + "self_attn.linear_k.bias", s + "self_attn.linear_v.bias"});
      copy(p + "out.w", s + "self_attn.linear_out.weight");
      copy(p + "out.b", s + "self_attn.linear_out.bias");
      copy(p + "pos.w", s + "self_attn.linear_pos.weight");
      copy(p + "pbu", s + "self_attn.pos_bias_u");
      copy(p + "pbv", s + "self_attn.pos_bias_v");
      copy(p + "nf.w", s + "norm_ff.weight");
      copy(p + "nf.b", s + "norm_ff.bias");
      copy(p + "w1.w", s + "feed_forward.w_1.weight");
      copy(p + "w1.b", s + "feed_forward.w_1.bias");
      copy(p + "w2.w", s + "feed_forward.w_2.weight");
      copy(p + "w2.b", s + "feed_forward.w_2.bias");
    };
    for (int i = 0; i < 6; ++i) conformer("enc.L" + std::to_string(i) + ".", E + "encoders." + std::to_string(i) + ".");
    conv("enc.up.w", E + "up_layer.conv.weight");
    copy("enc.up.b", E + "up_layer.conv.bias");
    copy("enc.up_embed.lin.w", E + "up_embed.out.0.weight");
    copy("enc.up_embed.lin.b", E + "up_embed.out.0.bias");
    copy("enc.up_embed.ln.w", E + "up_embed.out.1.weight");
    copy("enc.up_embed.ln.b", E + "up_embed.out.1.bias");
    for (int i = 0; i < 4; ++i) conformer("enc.U" + std::to_string(i) + ".", E + "up_encoders." + std::to_string(i) + ".");
    copy("enc.after_norm.w", E + "after_norm.weight");
    copy("enc.after_norm.b", E + "after_norm.bias");
    // ---------------- estimator ----------------
    std::vector<std::string> resnets;
    auto resnet = [&](const std::string& p, const std::string& s) {
      conv(p + "c1.w", S + s + "block1.block.0.weight");
      copy(p + "c1.b", S + s + "block1.block.0.bias");
      copy(p + "ln1.w", S + s + "block1.block.2.weight");
      copy(p + "ln1.b", S + s + "block1.block.2.bias");
      conv(p + "c2.w", S + s + "block2.block.0.weight");
      copy(p + "c2.b", S + s + "block2.block.0.bias");
      copy(p + "ln2.w", S + s + "block2.block.2.weight");
      copy(p + "ln2.b", S + s + "block2.block.2.bias");
      k1(p + "res.w", S + s + "res_conv.weight");
      copy(p + "res.b", S + s + "res_conv.bias");
      resnets.push_back(S + s);
    };
    auto tblocks = [&](const std::string& p, const std::string& s) {
      for (int j = 0; g.has(S + s + std::to_string(j) + ".norm1.weight"); ++j) {
        const std::string q = p + "tb" + std::to_string(j) + ".", r = S + s + std::to_string(j) + ".";
        copy(q + "n1.w", r + "norm1.weight");
        copy(q + "n1.b", r + "norm1.bias");
        cat0(q + "qkv.w", {r + "attn1.to_q.weight", r + "attn1.to_k.weight", r + "attn1.to_v.weight"});
        copy(q + "out.w", r + "attn1.to_out.0.weight");
        copy(q + "out.b", r + "attn1.to_out.0.bias");
        copy(q + "n3.w", r + "norm3.weight");
        copy(q + "n3.b", r + "norm3.bias");
        copy(q + "ff1.w", r + "ff.net.0.proj.weight");
        copy(q + "ff1.b", r + "ff.net.0.proj.bias");
        copy(q + "ff2.w", r + "ff.net.2.weight");
        copy(q + "ff2.b", r + "ff.net.2.bias");
      }
    };
    resnet("est.down.rn.", "down_blocks.0.0.");
    tblocks("est.down.", "down_blocks.0.1.");
    conv("est.down.ds.w", S + "down_blocks.0.2.weight");
    copy("est.down.ds.b", S + "down_blocks.0.2.bias");
    for (int i = 0; g.has(S + "mid_blocks." + std::to_string(i) + ".0.res_conv.weight"); ++i) {
      const std::string p = "est.mid" + std::to_string(i) + ".", s = "mid_blocks." + std::to_string(i) + ".";
      resnet(p + "rn.", s + "0.");
      tblocks(p, s + "1.");
    }
    resnet("est.up.rn.", "up_blocks.0.0.");
    tblocks("est.up.", "up_blocks.0.1.");
    conv("est.up.us.w", S + "up_blocks.0.2.weight");
    copy("est.up.us.b", S + "up_blocks.0.2.bias");
    conv("est.final.c.w", S + "final_block.block.0.weight");
    copy("est.final.c.b", S + "final_block.block.0.bias");
    copy("est.final.ln.w", S + "final_block.block.2.weight");
    copy("est.final.ln.b", S + "final_block.block.2.bias");
    k1("est.proj.w", S + "final_proj.weight");
    copy("est.proj.b", S + "final_proj.bias");
    {  // per-step time vectors for the 2 meanflow steps (t = 0, 0.5, 1): every resnet's mlp(mish(mixer([e(t), e(r)])))
      const auto& L1 = g.at(S + "time_mlp.linear_1.weight");
      const auto& L2 = g.at(S + "time_mlp.linear_2.weight");
      const auto& MX = g.at(S + "time_embed_mixer.weight");
      const F l1 = dequant(L1), b1 = dequant(g.at(S + "time_mlp.linear_1.bias")), l2 = dequant(L2),
              b2 = dequant(g.at(S + "time_mlp.linear_2.bias")), mx = dequant(MX);
      const int64_t in = L1.shape[1], hid = L1.shape[0], out = L2.shape[0], half = in / 2;
      auto temb = [&](float t) {  // SinusoidalPosEmb(scale 1000) -> linear_1 -> silu -> linear_2
        const float k = (float)(std::log(10000.0) / (half - 1));
        F x((size_t)in);
        for (int64_t i = 0; i < half; ++i) {
          const float e = 1000.f * t * std::exp((float)i * -k);
          x[(size_t)i] = std::sin(e);
          x[(size_t)(i + half)] = std::cos(e);
        }
        F h = matvec(l1, hid, in, x, &b1);
        for (auto& v : h) v = v / (1.f + std::exp(-v));
        return matvec(l2, out, hid, h, &b2);
      };
      const float ts[3] = {0.f, 0.5f, 1.f};
      for (int s = 0; s < 2; ++s) {
        F cat = temb(ts[s]);
        const F r = temb(ts[s + 1]);
        cat.insert(cat.end(), r.begin(), r.end());
        F m = matvec(mx, MX.shape[0], MX.shape[1], cat, nullptr);
        for (auto& v : m) v = v * std::tanh(std::log1p(std::exp(v)));  // mish
        F tv;
        for (const auto& rn : resnets) {
          const auto& W = g.at(rn + "mlp.1.weight");
          const F w = dequant(W), b = dequant(g.at(rn + "mlp.1.bias"));
          const F y = matvec(w, W.shape[0], W.shape[1], m, &b);
          tv.insert(tv.end(), y.begin(), y.end());
        }
        f32("est.tv" + std::to_string(s), tv, {(int64_t)tv.size()});
      }
    }
    // ---------------- HiFT vocoder (weight norm folded in the GGUF) ----------------
    const std::string V = "s3gen/v.";
    for (int i = 0, k = 0; g.has(V + "f0_predictor.condnet." + std::to_string(i) + ".weight"); i += 2, ++k) {
      conv("hift.f0.c" + std::to_string(k) + ".w", V + "f0_predictor.condnet." + std::to_string(i) + ".weight");
      copy("hift.f0.c" + std::to_string(k) + ".b", V + "f0_predictor.condnet." + std::to_string(i) + ".bias");
    }
    copy("hift.f0.cls.w", V + "f0_predictor.classifier.weight");
    copy("hift.f0.cls.b", V + "f0_predictor.classifier.bias");
    copy("hift.src.lin.w", V + "m_source.l_linear.weight");
    copy("hift.src.lin.b", V + "m_source.l_linear.bias");
    conv("hift.conv_pre.w", V + "conv_pre.weight");
    copy("hift.conv_pre.b", V + "conv_pre.bias");
    for (int i = 0; g.has(V + "ups." + std::to_string(i) + ".weight"); ++i) {
      const std::string n = std::to_string(i);
      copy("hift.ups" + n + ".w", V + "ups." + n + ".weight");
      copy("hift.ups" + n + ".b", V + "ups." + n + ".bias");
      conv("hift.sd" + n + ".w", V + "source_downs." + n + ".weight");
      copy("hift.sd" + n + ".b", V + "source_downs." + n + ".bias");
    }
    auto resblock = [&](const std::string& p, const std::string& s) {
      for (int d = 0; g.has(V + s + "convs1." + std::to_string(d) + ".weight"); ++d) {
        const std::string q = p + "d" + std::to_string(d) + ".", n = std::to_string(d);
        conv(q + "c1.w", V + s + "convs1." + n + ".weight");
        copy(q + "c1.b", V + s + "convs1." + n + ".bias");
        conv(q + "c2.w", V + s + "convs2." + n + ".weight");
        copy(q + "c2.b", V + s + "convs2." + n + ".bias");
        copy(q + "a1", V + s + "activations1." + n + ".alpha");
        copy(q + "a2", V + s + "activations2." + n + ".alpha");
      }
    };
    for (int i = 0; g.has(V + "source_resblocks." + std::to_string(i) + ".convs1.0.weight"); ++i)
      resblock("hift.srb" + std::to_string(i) + ".", "source_resblocks." + std::to_string(i) + ".");
    for (int j = 0; g.has(V + "resblocks." + std::to_string(j) + ".convs1.0.weight"); ++j)
      resblock("hift.rb" + std::to_string(j) + ".", "resblocks." + std::to_string(j) + ".");
    conv("hift.conv_post.w", V + "conv_post.weight");
    copy("hift.conv_post.b", V + "conv_post.bias");
    f32("hift.window", hann(16), {16});
    {
      const F tf = turbo_gguf::trim_fade();
      f32("s3.trim_fade", tf, {(int64_t)tf.size()});
    }
    // ---------------- Perth (appended by models/ggml_tts/tools/turbo_gguf_perth.py, already [Co][K][Ci]) ----------------
    for (int i = 0; g.has("perth.c" + std::to_string(i) + "_w"); ++i) {
      copy("perth.c" + std::to_string(i) + ".w", "perth.c" + std::to_string(i) + "_w");
      copy("perth.c" + std::to_string(i) + ".b", "perth.c" + std::to_string(i) + "_b");
    }
    if (g.has("perth.c0_w")) f32("perth.window", hann(2048), {2048});
    // ---------------- tokenizer tables (make_pack.py format) ----------------
    vc::json::Value vocab, special;
    std::string jerr;
    if (!vc::json::parse(g.file("_vocab.json"), &vocab, &jerr) || !vocab.is_object())
      throw std::runtime_error("GGUF vocab.json: " + jerr);
    if (!vc::json::parse(g.file("_special_tokens.json"), &special, &jerr) || !special.is_array())
      throw std::runtime_error("GGUF special_tokens.json: " + jerr);
    std::vector<std::pair<int, std::string>> added;
    for (const auto& m : vocab.obj)
      if (m.first == "<|endoftext|>") added.emplace_back((int)m.second.num, m.first);
    for (const auto& a : special.arr) added.emplace_back((int)a.number_or("id", -1), a.string_or("token", ""));
    std::vector<std::string> inv;
    auto set = [&](int id, const std::string& s) {
      if (id < 0 || id > 1000000) throw std::runtime_error("bad token id");
      if ((size_t)id >= inv.size()) inv.resize((size_t)id + 1);
      inv[(size_t)id] = s;
    };
    for (const auto& m : vocab.obj) set((int)m.second.num, m.first);
    for (const auto& a : added) set(a.first, a.second);
    std::string tv, tm, ta;
    for (size_t i = 0; i < inv.size(); ++i) tv += (i ? "\n" : "") + inv[i];
    const std::string& merges = g.file("_merges.txt");
    for (size_t s = 0; s < merges.size();) {
      size_t e = merges.find('\n', s);
      if (e == std::string::npos) e = merges.size();
      std::string line = merges.substr(s, e - s);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty() && line.rfind("#version", 0) != 0) tm += (tm.empty() ? "" : "\n") + line;
      s = e + 1;
    }
    for (size_t i = 0; i < added.size(); ++i) ta += (i ? "\n" : "") + std::to_string(added[i].first) + "\t" + added[i].second;
    put("tok.vocab", bytes_of(tv.data(), tv.size()), 2, {(int64_t)tv.size()});
    put("tok.merges", bytes_of(tm.data(), tm.size()), 2, {(int64_t)tm.size()});
    put("tok.added", bytes_of(ta.data(), ta.size()), 2, {(int64_t)ta.size()});
    const std::string meta = "{\"format\":\"multimodal-turbo-gguf\"}";
    put("meta.json", bytes_of(meta.data(), meta.size()), 2, {(int64_t)meta.size()});
    return true;
  } catch (const std::exception& e) {
    *err = std::string("GGUF: ") + e.what();
    return false;
  }
}

}  // namespace tth
