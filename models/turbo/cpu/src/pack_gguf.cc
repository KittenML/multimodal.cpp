// GGUF -> turbo-cpu pack tensors: rebuilds every render-stage tensor tools/make_pack.py writes (flow, estimator, HiFT,
// Perth, tokenizer, metadata) from the Chatterbox Turbo GGUF (audio.cpp logical names + the Perth tensors that
// models/ggml_tts/tools/turbo_gguf_perth.py appends). Same mapping as models/turbo/hip/pack_gguf.cc, CPU pack names.
// T3 is not rebuilt here: Engine::load_t3_gguf reads its tensors straight from the GGUF (matrices stay Q8_0).
// Q8_0 / F16 tensors are dequantised (d * q, exact); F32 / I32 ones are copied, so tools/gguf_pack_check.py finds
// every non-quantised tensor bit-exact against a make_pack.py pack.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "models/turbo/gguf_read.h"
#include "pack.h"

namespace vc::turbo_cpu {

namespace {
#include "uni_tables.inc"

using turbo_gguf::dequant;
using F = std::vector<float>;
using Dims = std::vector<int64_t>;

F matvec(const F& w, int64_t O, int64_t I, const F& x, const F* b) {  // same op order as hip/pack_gguf.cc
  F y(static_cast<size_t>(O));
  for (int64_t o = 0; o < O; ++o) {
    float acc = 0;
    for (int64_t i = 0; i < I; ++i) acc += w[static_cast<size_t>(o * I + i)] * x[static_cast<size_t>(i)];
    y[static_cast<size_t>(o)] = acc + (b ? (*b)[static_cast<size_t>(o)] : 0.f);
  }
  return y;
}
}  // namespace

void Pack::put(const std::string& name, const void* p, size_t bytes, const char* dtype, std::vector<int64_t> shape) {
  std::vector<uint8_t> v(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
  Tensor t;
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.data = v.data();
  owned_[t.data] = std::move(v);
  t.bytes = bytes;
  t_[name] = std::move(t);
}

void Pack::put_ref(const std::string& name, const void* p, size_t bytes, const char* dtype, std::vector<int64_t> shape) {
  Tensor t;  // points into the mapping (not owned); release() drops its file pages
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.data = p;
  t.bytes = bytes;
  t_[name] = std::move(t);
}

bool Pack::load_gguf(std::string* err) {
  try {
    const turbo_gguf::File g = turbo_gguf::parse(static_cast<const uint8_t*>(base_), size_);
    auto f32 = [&](const std::string& name, const F& v, Dims d) { put(name, v.data(), v.size() * 4, "F32", std::move(d)); };
    auto i32 = [&](const std::string& name, const std::vector<int32_t>& v) {
      put(name, v.data(), v.size() * 4, "I32", {static_cast<int64_t>(v.size())});
    };
    // Q8_0 2-D tensors are linear weights [N][K] (make_lin): they stay Q8_0 (dtype "Q8_0", GGUF blocks), so the
    // render kernels stream 1.0625 B/weight and no FP32 copy of them exists, not even transiently at load.
    auto q8_2d = [](const turbo_gguf::Tensor& t) { return t.type == 8 && t.shape.size() == 2 && t.shape[1] % 32 == 0; };
    auto copy = [&](const std::string& name, const std::string& src) {  // same layout
      const turbo_gguf::Tensor& t = g.at(src);
      if (t.type == 26) put(name, t.data, static_cast<size_t>(t.numel()) * 4, "I32", t.shape);
      else if (q8_2d(t) && name.rfind("hift.", 0) != 0)  // HiFT reads its F0 classifier as F32 directly
        put_ref(name, t.data, static_cast<size_t>(t.numel()) / 32 * 34, "Q8_0", t.shape);
      else f32(name, dequant(t), t.shape);
    };
    auto k1 = [&](const std::string& name, const std::string& src) {  // [Co][Ci][1] -> [Co][Ci]
      const auto& t = g.at(src);
      f32(name, dequant(t), {t.shape[0], t.shape[1]});
    };
    auto cat0 = [&](const std::string& name, const std::vector<std::string>& srcs) {  // concatenate along dim 0
      bool q8 = true;
      for (const auto& s : srcs) q8 = q8 && q8_2d(g.at(s)) && g.at(s).shape[1] == g.at(srcs[0]).shape[1];
      if (q8) {  // rows of Q8_0 blocks concatenate byte-wise
        std::vector<uint8_t> o;
        Dims d;
        for (const auto& s : srcs) {
          const auto& t = g.at(s);
          o.insert(o.end(), t.data, t.data + static_cast<size_t>(t.numel()) / 32 * 34);
          if (d.empty()) d = t.shape;
          else d[0] += t.shape[0];
        }
        put(name, o.data(), o.size(), "Q8_0", d);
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
    // torch Conv1d [Co][Ci][K] -> [Co][K][Ci] (im2col order) + geometry {K, Ci, Co, stride, pad, dil} when g_name given
    auto conv = [&](const std::string& name, const std::string& src, int stride = 1, int pad = -1, int dil = 1,
                    bool geom = false) {
      const turbo_gguf::Tensor& t = g.at(src);
      if (t.shape.size() != 3) throw std::runtime_error(src + " is not a conv weight");
      const int64_t Co = t.shape[0], Ci = t.shape[1], K = t.shape[2];
      const F a = dequant(t);
      F o(a.size());
      for (int64_t c = 0; c < Co; ++c)
        for (int64_t i = 0; i < Ci; ++i)
          for (int64_t k = 0; k < K; ++k) o[static_cast<size_t>((c * K + k) * Ci + i)] = a[static_cast<size_t>((c * Ci + i) * K + k)];
      f32(name + "_w", o, {Co, K, Ci});
      copy(name + "_b", src.substr(0, src.size() - 6) + "bias");
      if (geom)
        i32(name + "_g", {static_cast<int32_t>(K), static_cast<int32_t>(Ci), static_cast<int32_t>(Co), stride,
                          pad >= 0 ? pad : static_cast<int32_t>(dil * (K - 1) / 2), dil});
    };

    // ---------------- metadata (model constants; make_pack.py writes the same values) ----------------
    int n_layer = 0;
    while (g.has("t3/blk." + std::to_string(n_layer) + ".attn_qkv.weight")) ++n_layer;
    const int64_t d_model = g.at("t3/blk.0.attn_norm.weight").numel(), d_ff = g.at("t3/blk.0.ffn_fc.bias").numel();
    const int64_t n_pos = g.at("t3/wpe.weight").shape[0], n_sv = g.at("t3/speech_head.weight").shape[0];
    const int64_t prefix_rows = 1 + g.at("conds/t3.speech_prompt_tokens").numel();
    auto set_meta = [&](const std::string& key, const std::string& js) {
      Json j;
      std::string e;
      if (!Json::parse(js.data(), js.size(), &j, &e)) throw std::runtime_error("meta " + key + ": " + e);
      meta_[key] = j;
    };
    set_meta("format", "\"multimodal-turbo-gguf\"");
    set_meta("t3", "{\"n_layer\":" + std::to_string(n_layer) + ",\"d_model\":" + std::to_string(d_model) +
                       ",\"n_head\":" + std::to_string(d_model / 64) + ",\"d_ff\":" + std::to_string(d_ff) +
                       ",\"n_pos\":" + std::to_string(n_pos) + ",\"start_token\":6561,\"stop_token\":6562,"
                       "\"n_speech_vocab\":" + std::to_string(n_sv) + ",\"prefix_rows\":" + std::to_string(prefix_rows) +
                       ",\"max_gen_len\":1000,\"speech_oov\":6561}");
    set_meta("flow", "{\"n_enc\":6,\"n_up\":4,\"vocab\":6561,\"token_mel_ratio\":2,\"pre_lookahead\":3,\"sil_token\":4299,"
                     "\"sample_rate\":24000,\"n_cfm_steps\":2}");
    set_meta("hift", "{\"n_ups\":3,\"num_kernels\":3,\"lrelu_slope\":0.1,\"audio_limit\":0.99,\"n_fft\":16,\"hop\":4,"
                     "\"f0_upsample\":480,\"harmonic_num\":8,\"sine_amp\":0.1,\"noise_std\":0.003,\"voiced_threshold\":10,"
                     "\"sampling_rate\":24000,\"n_res_per_block\":3,\"trim_fade\":960}");
    set_meta("tok", "{\"model_max_length\":1024,\"n_base\":50257,\"eos\":50256,\"unicode\":\"14.0.0\"}");
    // Upstream GGUF without the Perth tensors: the engine serves unmarked audio, as the GGML route does.
    if (!g.perth_meta.empty()) set_meta("perth", g.perth_meta);

    // ---------------- flow (S3Gen token-to-mel) ----------------
    const std::string FL = "s3gen/flow.", E = FL + "encoder.", S = FL + "decoder.estimator.";
    copy("flow.input_embedding", FL + "input_embedding.weight");
    copy("flow.prompt_token", "conds/gen.prompt_token");
    copy("flow.prompt_feat", "conds/gen.prompt_feat");
    {
      const F spk = turbo_gguf::spk_cond(g);
      f32("flow.spks", spk, {static_cast<int64_t>(spk.size())});
    }
    copy("flow.proj_w", FL + "encoder_proj.weight");
    copy("flow.proj_b", FL + "encoder_proj.bias");
    auto embed = [&](const std::string& p, const std::string& s) {
      copy(p + ".lin_w", s + "out.0.weight");
      copy(p + ".lin_b", s + "out.0.bias");
      copy(p + ".ln_w", s + "out.1.weight");
      copy(p + ".ln_b", s + "out.1.bias");
    };
    auto conformer = [&](const std::string& p, const std::string& s) {
      copy(p + ".nmha_w", s + "norm_mha.weight");
      copy(p + ".nmha_b", s + "norm_mha.bias");
      cat0(p + ".qkv_w", {s + "self_attn.linear_q.weight", s + "self_attn.linear_k.weight", s + "self_attn.linear_v.weight"});
      cat0(p + ".qkv_b", {s + "self_attn.linear_q.bias", s + "self_attn.linear_k.bias", s + "self_attn.linear_v.bias"});
      copy(p + ".pos_w", s + "self_attn.linear_pos.weight");
      copy(p + ".pbu", s + "self_attn.pos_bias_u");
      copy(p + ".pbv", s + "self_attn.pos_bias_v");
      copy(p + ".out_w", s + "self_attn.linear_out.weight");
      copy(p + ".out_b", s + "self_attn.linear_out.bias");
      copy(p + ".nff_w", s + "norm_ff.weight");
      copy(p + ".nff_b", s + "norm_ff.bias");
      copy(p + ".w1_w", s + "feed_forward.w_1.weight");
      copy(p + ".w1_b", s + "feed_forward.w_1.bias");
      copy(p + ".w2_w", s + "feed_forward.w_2.weight");
      copy(p + ".w2_b", s + "feed_forward.w_2.bias");
    };
    embed("enc.embed", E + "embed.");
    conv("enc.pre.c1", E + "pre_lookahead_layer.conv1.weight");
    conv("enc.pre.c2", E + "pre_lookahead_layer.conv2.weight");
    for (int i = 0; i < 6; ++i) conformer("enc.e" + std::to_string(i), E + "encoders." + std::to_string(i) + ".");
    conv("enc.up.conv", E + "up_layer.conv.weight");
    embed("enc.upembed", E + "up_embed.");
    for (int i = 0; i < 4; ++i) conformer("enc.u" + std::to_string(i), E + "up_encoders." + std::to_string(i) + ".");
    copy("enc.after_w", E + "after_norm.weight");
    copy("enc.after_b", E + "after_norm.bias");
    {  // EspnetRelPositionalEncoding table: [pe_positive reversed; pe_negative[1:]], d_model 512, max_len 5000
      const int d = 512, L = 5000;
      F pe(static_cast<size_t>(2 * L - 1) * d);
      for (int j = 0; j < d; j += 2) {
        const float div = std::exp(static_cast<float>(j) * static_cast<float>(-(std::log(10000.0) / d)));
        for (int pos = 0; pos < L; ++pos) {
          const float a = static_cast<float>(pos) * div, na = static_cast<float>(-pos) * div;
          float* rp = &pe[static_cast<size_t>(L - 1 - pos) * d];
          rp[j] = std::sin(a);
          rp[j + 1] = std::cos(a);
          if (pos > 0) {
            float* rn = &pe[static_cast<size_t>(L - 1 + pos) * d];
            rn[j] = std::sin(na);
            rn[j + 1] = std::cos(na);
          }
        }
      }
      f32("enc.pe", pe, {2 * L - 1, d});
    }
    // ---------------- estimator ----------------
    std::vector<std::string> resnets;
    auto resnet = [&](const std::string& p, const std::string& s) {
      conv(p + ".c1", S + s + "block1.block.0.weight");
      copy(p + ".ln1_w", S + s + "block1.block.2.weight");
      copy(p + ".ln1_b", S + s + "block1.block.2.bias");
      conv(p + ".c2", S + s + "block2.block.0.weight");
      copy(p + ".ln2_w", S + s + "block2.block.2.weight");
      copy(p + ".ln2_b", S + s + "block2.block.2.bias");
      k1(p + ".res_w", S + s + "res_conv.weight");
      copy(p + ".res_b", S + s + "res_conv.bias");
      resnets.push_back(S + s);
    };
    int n_t = 0;
    auto tblocks = [&](const std::string& p, const std::string& s) {
      int j = 0;
      for (; g.has(S + s + std::to_string(j) + ".norm1.weight"); ++j) {
        const std::string q = p + ".t" + std::to_string(j), r = S + s + std::to_string(j) + ".";
        copy(q + ".n1_w", r + "norm1.weight");
        copy(q + ".n1_b", r + "norm1.bias");
        cat0(q + ".qkv_w", {r + "attn1.to_q.weight", r + "attn1.to_k.weight", r + "attn1.to_v.weight"});
        copy(q + ".out_w", r + "attn1.to_out.0.weight");
        copy(q + ".out_b", r + "attn1.to_out.0.bias");
        copy(q + ".n3_w", r + "norm3.weight");
        copy(q + ".n3_b", r + "norm3.bias");
        copy(q + ".ff1_w", r + "ff.net.0.proj.weight");
        copy(q + ".ff1_b", r + "ff.net.0.proj.bias");
        copy(q + ".ff2_w", r + "ff.net.2.weight");
        copy(q + ".ff2_b", r + "ff.net.2.bias");
      }
      n_t = j;
    };
    resnet("est.down.res", "down_blocks.0.0.");
    tblocks("est.down", "down_blocks.0.1.");
    conv("est.down.ds", S + "down_blocks.0.2.weight");
    int n_mid = 0;
    for (; g.has(S + "mid_blocks." + std::to_string(n_mid) + ".0.res_conv.weight"); ++n_mid) {
      const std::string p = "est.mid" + std::to_string(n_mid), s = "mid_blocks." + std::to_string(n_mid) + ".";
      resnet(p + ".res", s + "0.");
      tblocks(p, s + "1.");
    }
    resnet("est.up.res", "up_blocks.0.0.");
    tblocks("est.up", "up_blocks.0.1.");
    conv("est.up.us", S + "up_blocks.0.2.weight");
    conv("est.final.c", S + "final_block.block.0.weight");
    copy("est.final.ln_w", S + "final_block.block.2.weight");
    copy("est.final.ln_b", S + "final_block.block.2.bias");
    k1("est.proj_w", S + "final_proj.weight");
    copy("est.proj_b", S + "final_proj.bias");
    std::string tv_sizes;
    {  // per-step time vectors for the 2 meanflow steps (t = 0, 0.5, 1): every resnet's mlp(mish(mixer([e(t), e(r)])))
      const auto& L1 = g.at(S + "time_mlp.linear_1.weight");
      const auto& L2 = g.at(S + "time_mlp.linear_2.weight");
      const auto& MX = g.at(S + "time_embed_mixer.weight");
      const F l1 = dequant(L1), b1 = dequant(g.at(S + "time_mlp.linear_1.bias")), l2 = dequant(L2),
              b2 = dequant(g.at(S + "time_mlp.linear_2.bias")), mx = dequant(MX);
      const int64_t in = L1.shape[1], hid = L1.shape[0], out = L2.shape[0], half = in / 2;
      auto temb = [&](float t) {  // SinusoidalPosEmb(scale 1000) -> linear_1 -> silu -> linear_2
        const float k = static_cast<float>(std::log(10000.0) / (half - 1));
        F x(static_cast<size_t>(in));
        for (int64_t i = 0; i < half; ++i) {
          const float e = 1000.f * t * std::exp(static_cast<float>(i) * -k);
          x[static_cast<size_t>(i)] = std::sin(e);
          x[static_cast<size_t>(i + half)] = std::cos(e);
        }
        F h = matvec(l1, hid, in, x, &b1);
        for (auto& v : h) v = v / (1.f + std::exp(-v));
        return matvec(l2, out, hid, h, &b2);
      };
      const float ts[3] = {0.f, 0.5f, 1.f};
      F tv;
      for (int s = 0; s < 2; ++s) {
        F cat = temb(ts[s]);
        const F r = temb(ts[s + 1]);
        cat.insert(cat.end(), r.begin(), r.end());
        F m = matvec(mx, MX.shape[0], MX.shape[1], cat, nullptr);
        for (auto& v : m) v = v * std::tanh(std::log1p(std::exp(v)));  // mish
        for (const auto& rn : resnets) {
          const auto& W = g.at(rn + "mlp.1.weight");
          const F w = dequant(W), b = dequant(g.at(rn + "mlp.1.bias"));
          const F y = matvec(w, W.shape[0], W.shape[1], m, &b);
          tv.insert(tv.end(), y.begin(), y.end());
          if (s == 0) tv_sizes += (tv_sizes.empty() ? "" : ",") + std::to_string(y.size());
        }
      }
      f32("est.tv", tv, {2, static_cast<int64_t>(tv.size() / 2)});
    }
    set_meta("est", "{\"n_mid\":" + std::to_string(n_mid) + ",\"n_t\":" + std::to_string(n_t) + ",\"tv_sizes\":[" + tv_sizes +
                        "],\"t_span\":[0.0,0.5,1.0]}");

    // ---------------- HiFT vocoder (weight norm folded in the GGUF) ----------------
    // Geometry the GGUF does not carry: HiFTGenerator(upsample_rates [8,5,3], resblock dilations [1,3,5]), "same"
    // padding elsewhere; source_downs Conv1d(k = 2u, stride u, pad u/2) or k = 1.
    const std::string V = "s3gen/v.";
    for (int i = 0, k = 0; g.has(V + "f0_predictor.condnet." + std::to_string(i) + ".weight"); i += 2, ++k)
      conv("hift.f0.c" + std::to_string(k), V + "f0_predictor.condnet." + std::to_string(i) + ".weight", 1, -1, 1, true);
    copy("hift.f0.cls_w", V + "f0_predictor.classifier.weight");
    copy("hift.f0.cls_b", V + "f0_predictor.classifier.bias");
    copy("hift.src.lin_w", V + "m_source.l_linear.weight");
    copy("hift.src.lin_b", V + "m_source.l_linear.bias");
    conv("hift.pre", V + "conv_pre.weight", 1, -1, 1, true);
    const int ups[3] = {8, 5, 3};
    for (int i = 0; g.has(V + "ups." + std::to_string(i) + ".weight"); ++i) {
      if (i >= 3) throw std::runtime_error("unexpected HiFT upsample count");
      const std::string n = std::to_string(i);
      const turbo_gguf::Tensor& t = g.at(V + "ups." + n + ".weight");  // ConvTranspose1d [Ci][Co][K]
      const int64_t ci = t.shape[0], co = t.shape[1], k = t.shape[2];
      const F a = dequant(t);
      F o(a.size());  // transpose(1, 2, 0).reshape(co * k, ci)
      for (int64_t c = 0; c < co; ++c)
        for (int64_t kk = 0; kk < k; ++kk)
          for (int64_t x = 0; x < ci; ++x) o[static_cast<size_t>((c * k + kk) * ci + x)] = a[static_cast<size_t>((x * co + c) * k + kk)];
      f32("hift.up" + n + "_w", o, {co * k, ci});
      copy("hift.up" + n + "_b", V + "ups." + n + ".bias");
      i32("hift.up" + n + "_g", {static_cast<int32_t>(k), static_cast<int32_t>(ci), static_cast<int32_t>(co), ups[i],
                                 static_cast<int32_t>((k - ups[i]) / 2), 1});
      const int64_t ks = g.at(V + "source_downs." + n + ".weight").shape[2];
      conv("hift.sd" + n, V + "source_downs." + n + ".weight", ks == 1 ? 1 : static_cast<int>(ks / 2),
           ks == 1 ? 0 : static_cast<int>(ks / 4), 1, true);
    }
    auto resblock = [&](const std::string& p, const std::string& s) {
      static const int dil[3] = {1, 3, 5};
      for (int d = 0; g.has(V + s + "convs1." + std::to_string(d) + ".weight"); ++d) {
        if (d >= 3) throw std::runtime_error("unexpected HiFT resblock depth");
        const std::string q = p + "." + std::to_string(d), n = std::to_string(d);
        conv(q + ".c1", V + s + "convs1." + n + ".weight", 1, -1, dil[d], true);
        conv(q + ".c2", V + s + "convs2." + n + ".weight", 1, -1, 1, true);
        for (int a = 1; a <= 2; ++a) {  // Snake alpha and 1 / (alpha + 1e-9), as make_pack.py computes in float32
          const F al = dequant(g.at(V + s + "activations" + std::to_string(a) + "." + n + ".alpha"));
          F inv(al.size());
          for (size_t i = 0; i < al.size(); ++i) inv[i] = 1.0f / (al[i] + 1e-9f);
          f32(q + ".a" + std::to_string(a), al, {static_cast<int64_t>(al.size())});
          f32(q + ".i" + std::to_string(a), inv, {static_cast<int64_t>(inv.size())});
        }
      }
    };
    for (int i = 0; g.has(V + "source_resblocks." + std::to_string(i) + ".convs1.0.weight"); ++i)
      resblock("hift.srb" + std::to_string(i), "source_resblocks." + std::to_string(i) + ".");
    for (int j = 0; g.has(V + "resblocks." + std::to_string(j) + ".convs1.0.weight"); ++j)
      resblock("hift.rb" + std::to_string(j), "resblocks." + std::to_string(j) + ".");
    conv("hift.post", V + "conv_post.weight", 1, -1, 1, true);
    {
      F w(16);  // scipy get_window("hann", 16, fftbins=True), float64 -> float32
      for (int i = 0; i < 16; ++i) w[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * M_PI * i / 16));
      f32("hift.stft_window", w, {16});
      const F tf = turbo_gguf::trim_fade();
      f32("s3.trim_fade", tf, {static_cast<int64_t>(tf.size())});
    }
    // ---------------- Perth (appended by turbo_gguf_perth.py: [Co][K][Ci] + geometry, the CPU pack layout) ----------------
    for (int i = 0; g.has("perth.c" + std::to_string(i) + "_w"); ++i)
      for (const char* x : {"_w", "_b", "_g"}) copy("perth.c" + std::to_string(i) + x, "perth.c" + std::to_string(i) + x);

    // ---------------- tokenizer (make_pack.py blobs) ----------------
    Json vocab, special;
    std::string jerr;
    const std::string& vj = g.file("_vocab.json");
    const std::string& sj = g.file("_special_tokens.json");
    if (!Json::parse(vj.data(), vj.size(), &vocab, &jerr) || vocab.kind != Json::Obj) throw std::runtime_error("vocab.json: " + jerr);
    if (!Json::parse(sj.data(), sj.size(), &special, &jerr) || special.kind != Json::Arr)
      throw std::runtime_error("special_tokens.json: " + jerr);
    const int n_base = 50257;
    std::vector<std::string> base(n_base);
    std::vector<bool> have(n_base, false);
    for (const auto& [s, id] : vocab.o) {
      const int i = static_cast<int>(id.n);
      if (i >= 0 && i < n_base) { base[i] = s; have[i] = true; }
    }
    for (int i = 0; i < n_base; ++i)
      if (!have[i]) throw std::runtime_error("vocab.json lacks id " + std::to_string(i));
    std::string blob;
    std::vector<int32_t> off{0};
    for (const auto& s : base) { blob += s; off.push_back(static_cast<int32_t>(blob.size())); }
    put("tok.vocab_blob", blob.data(), blob.size(), "U8", {static_cast<int64_t>(blob.size())});
    i32("tok.vocab_off", off);
    std::vector<std::string> ml;
    const std::string& mt = g.file("_merges.txt");
    for (size_t s = 0; s < mt.size();) {
      size_t e = mt.find('\n', s);
      if (e == std::string::npos) e = mt.size();
      std::string line = mt.substr(s, e - s);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty() && line.rfind("#version", 0) != 0) ml.push_back(line);
      s = e + 1;
    }
    // The upstream GGUF's embedded merges.txt lost every merge line starting with '#' (its converter took them for
    // comments). Put the publisher's 8 back at their ranks so tokenisation of '#' runs matches the reference.
    static const std::pair<int, const char*> kHashMerges[] = {{1979, "# #"}, {3986, "## ##"}, {7548, "#### ####"},
        {14212, "######## ########"}, {20761, "## #"}, {28857, "################ ################"}, {29697, "# $"},
        {33950, "#$ #$"}};
    if (ml.size() == 49992 && ml[1979] != "# #")
      for (const auto& [rank, m] : kHashMerges) ml.insert(ml.begin() + rank, m);
    std::string merges;
    for (const auto& l : ml) merges += (merges.empty() ? "" : "\n") + l;
    put("tok.merges_blob", merges.data(), merges.size(), "U8", {static_cast<int64_t>(merges.size())});
    std::vector<std::pair<int, std::string>> added;  // added_tokens.json order: by id
    for (const auto& a : special.a) {
      const Json* id = a.get("id");
      const Json* tk = a.get("token");
      if (!id || !tk || tk->kind != Json::Str) throw std::runtime_error("special_tokens.json entry");
      if (static_cast<int>(id->n) >= n_base) added.emplace_back(static_cast<int>(id->n), tk->s);
    }
    std::sort(added.begin(), added.end());
    std::string ab;
    std::vector<int32_t> aoff{0}, aids;
    for (const auto& [id, s] : added) { ab += s; aoff.push_back(static_cast<int32_t>(ab.size())); aids.push_back(id); }
    put("tok.added_blob", ab.data(), ab.size(), "U8", {static_cast<int64_t>(ab.size())});
    i32("tok.added_off", aoff);
    i32("tok.added_ids", aids);
    {  // Unicode tables (uni_tables.inc, generated from a make_pack.py pack)
      std::vector<uint8_t> cat(0x110000);
      const size_t nr = sizeof(kUniCatRuns) / sizeof(kUniCatRuns[0]);
      for (size_t r = 0; r < nr; ++r) {
        const uint32_t e = r + 1 < nr ? kUniCatRuns[r + 1][0] : 0x110000u;
        std::memset(cat.data() + kUniCatRuns[r][0], static_cast<int>(kUniCatRuns[r][1]), e - kUniCatRuns[r][0]);
      }
      put("uni.cat", cat.data(), cat.size(), "U8", {0x110000});
      const int64_t nu = sizeof(kUniUpper) / sizeof(kUniUpper[0]);
      put("uni.upper", kUniUpper, sizeof(kUniUpper), "I32", {nu, 2});
    }
    gguf_ = true;
    return true;
  } catch (const std::exception& e) {
    *err = std::string("GGUF: ") + e.what();
    return false;
  }
}

}  // namespace vc::turbo_cpu
