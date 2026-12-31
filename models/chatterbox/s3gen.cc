// S3Gen (chatterbox/models/s3gen): the upsampling conformer encoder (flow.py, transformer/), the conditional flow
// matching decoder solved in 10 Euler steps (flow_matching.py, decoder.py, matcha/) and the HiFT vocoder with its
// neural source filter and 16-point iSTFT head (hifigan.py, f0_predictor.py).
#include <algorithm>
#include <chrono>
#include <numbers>
#include <string_view>

#include "model.h"

namespace mm_chatterbox {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr int kEncoder = 512, kEncoderHeads = 8, kEncoderHead = 64;
constexpr int kSteps = 10;
constexpr float kGuidance = 0.7f;

// Box-Muller on the engine's bits, so a seed gives the same noise from every C++ library.
void gaussian(std::mt19937_64& rng, float* out, size_t n) {
  for (size_t i = 0; i < n; i += 2) {
    const double u = (static_cast<double>(rng() >> 11) + 1) * 0x1.0p-53, v = static_cast<double>(rng() >> 11) * 0x1.0p-53;
    const double r = std::sqrt(-2 * std::log(u)), a = 2 * kPi * v;
    out[i] = static_cast<float>(r * std::cos(a));
    if (i + 1 < n) out[i + 1] = static_cast<float>(r * std::sin(a));
  }
}

ggml_tensor* mish(ggml_context* c, ggml_tensor* x) { return ggml_mul(c, x, ggml_tanh(c, ggml_softplus(c, x))); }

double since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

S3Gen::S3Gen(const Pack& pack, ggml_backend_t backend, bool exact_attention)
    : pack_(pack), backend_(backend), exact_(exact_attention), graph_(backend) {}

std::vector<float> S3Gen::encode(const Voice& voice, const std::vector<int32_t>& tokens) {
  std::vector<int32_t> ids = voice.prompt_token;
  ids.insert(ids.end(), tokens.begin(), tokens.end());
  const int n = static_cast<int>(ids.size());

  // espnet relative positions for t and 2t frames: sinusoids of t-1 .. -(t-1)
  const auto relative = [](int t) {
    std::vector<float> pe(static_cast<size_t>(2 * t - 1) * kEncoder);
    for (int i = 0; i < 2 * t - 1; ++i) {
      const double position = t - 1 - i;
      for (int d = 0; d < kEncoder; d += 2) {
        const double angle = position * std::exp(d * -std::log(10000.0) / kEncoder);
        pe[static_cast<size_t>(i) * kEncoder + d] = static_cast<float>(std::sin(angle));
        pe[static_cast<size_t>(i) * kEncoder + d + 1] = static_cast<float>(std::cos(angle));
      }
    }
    return pe;
  };
  const std::vector<float> pe1 = relative(n), pe2 = relative(2 * n);

  ggml_context* c = graph_.begin();
  const Net net{pack_, c};
  const auto embed = [&](ggml_tensor* x, const std::string& name) {
    x = net.layer_norm(net.linear(x, name + ".out.0"), name + ".out.1");
    return ggml_scale(c, x, std::sqrt(static_cast<float>(kEncoder)));
  };
  // one layer: relative self-attention (Transformer-XL), then a swish feed-forward
  const auto layer = [&](ggml_tensor* x, ggml_tensor* positions, const std::string& name) {
    const int64_t t = x->ne[1], span = positions->ne[1];
    const std::string a = name + ".self_attn.";
    ggml_tensor* h = net.layer_norm(x, name + ".norm_mha", 1e-12f);
    const auto heads = [&](ggml_tensor* v) { return ggml_reshape_3d(c, v, kEncoderHead, kEncoderHeads, v->ne[1]); };
    const auto by_head = [&](ggml_tensor* v) { return ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3)); };
    ggml_tensor* q = heads(net.linear(h, a + "linear_q"));
    ggml_tensor* k = by_head(heads(net.linear(h, a + "linear_k")));                       // [head, t, heads]
    ggml_tensor* v = ggml_cont(c, ggml_permute(c, heads(net.linear(h, a + "linear_v")), 1, 2, 0, 3));  // [t, head, heads]
    ggml_tensor* p = by_head(heads(net.linear(positions, a + "linear_pos")));             // [head, span, heads]
    ggml_tensor* qu = by_head(ggml_add(c, q, net.f32(net.w(a + "pos_bias_u"))));
    ggml_tensor* qv = by_head(ggml_add(c, q, net.f32(net.w(a + "pos_bias_v"))));
    ggml_tensor* content = ggml_mul_mat(c, k, qu);    // [key, query, heads]
    ggml_tensor* position = ggml_mul_mat(c, p, qv);   // [span, query, heads]
    // rel_shift: a zero column, then read every query's row one position further left
    ggml_tensor* padded = ggml_pad_ext(c, position, 1, 0, 0, 0, 0, 0, 0, 0);
    ggml_tensor* shifted = ggml_view_3d(c, padded, t, t, kEncoderHeads, static_cast<size_t>(span) * sizeof(float),
                                        padded->nb[2], static_cast<size_t>(t) * sizeof(float));
    ggml_tensor* weights = ggml_soft_max(c, ggml_scale(c, ggml_add(c, content, ggml_cont(c, shifted)), 0.125f));
    ggml_tensor* out = ggml_mul_mat(c, v, weights);  // [head, query, heads]
    out = ggml_reshape_2d(c, by_head(out), kEncoder, t);
    x = ggml_add(c, x, net.linear(out, a + "linear_out"));
    h = net.layer_norm(x, name + ".norm_ff", 1e-12f);
    h = ggml_silu(c, net.linear(h, name + ".feed_forward.w_1"));
    return ggml_add(c, x, net.linear(h, name + ".feed_forward.w_2"));
  };

  ggml_tensor* token = graph_.input(GGML_TYPE_I32, {n}, ids.data());
  ggml_tensor* positions1 = graph_.input(GGML_TYPE_F32, {kEncoder, 2 * n - 1}, pe1.data());
  ggml_tensor* positions2 = graph_.input(GGML_TYPE_F32, {kEncoder, 4 * n - 1}, pe2.data());
  ggml_tensor* x = embed(net.rows(net.w("flow.input_embedding.weight"), token), "enc.embed");
  // the three tokens of look-ahead
  ggml_tensor* ahead = ggml_leaky_relu(c, net.conv(x, "enc.pre_lookahead_layer.conv1", 0, 3), 0.01f, false);
  x = ggml_add(c, x, net.conv(ahead, "enc.pre_lookahead_layer.conv2", 2, 0));
  for (int i = 0; i < 6; ++i) x = layer(x, positions1, "enc.encoders." + std::to_string(i));
  // nearest-neighbour upsampling to two mel frames per token
  x = ggml_reshape_3d(c, x, kEncoder, 1, n);
  x = ggml_reshape_2d(c, ggml_concat(c, x, x, 1), kEncoder, 2 * n);
  x = embed(net.conv(x, "enc.up_layer.conv", 4, 0), "enc.up_embed");
  for (int i = 0; i < 4; ++i) x = layer(x, positions2, "enc.up_encoders." + std::to_string(i));
  x = net.layer_norm(x, "enc.after_norm");
  std::vector<float> mu;
  graph_.output(net.linear(x, "flow.encoder_proj"), &mu);
  graph_.run();
  return mu;
}

std::vector<float> S3Gen::decode(const Voice& voice, const std::vector<float>& mu, std::mt19937_64& rng,
                                 const std::function<bool()>& stop) {
  const int t = static_cast<int>(mu.size()) / kMels;
  const int prompt = std::min(t, static_cast<int>(voice.prompt_feat.size()) / kMels);

  // the speaker: the x-vector, normalised and projected to 80
  const auto weight = pack_.f32("flow.spk_embed_affine_layer.weight"), bias = pack_.f32("flow.spk_embed_affine_layer.bias");
  double norm = 0;
  for (float v : voice.xvector) norm += static_cast<double>(v) * v;
  norm = std::max(std::sqrt(norm), 1e-12);
  std::vector<float> speaker(kMels);
  for (int i = 0; i < kMels; ++i) {
    double value = bias[i];
    for (size_t k = 0; k < voice.xvector.size(); ++k)
      value += weight[i * voice.xvector.size() + k] * (voice.xvector[k] / norm);
    speaker[i] = static_cast<float>(value);
  }

  // two branches: with and without the conditions
  constexpr int kChannels = 4 * kMels;
  std::vector<float> state(static_cast<size_t>(t) * kMels), in(static_cast<size_t>(kChannels) * t * 2, 0.0f);
  gaussian(rng, state.data(), state.size());
  for (int i = 0; i < t; ++i) {
    float* row = in.data() + static_cast<size_t>(i) * kChannels;
    std::copy_n(mu.data() + static_cast<size_t>(i) * kMels, kMels, row + kMels);
    std::copy_n(speaker.data(), kMels, row + 2 * kMels);
    if (i < prompt) std::copy_n(voice.prompt_feat.data() + static_cast<size_t>(i) * kMels, kMels, row + 3 * kMels);
  }
  std::vector<float> time(320), velocity;

  ggml_context* c = graph_.begin();
  const Net net{pack_, c, std::string_view(ggml_backend_name(backend_)).starts_with("ROCm")};
  ggml_tensor* input = graph_.input(GGML_TYPE_F32, {kChannels, t, 2}, in.data());
  ggml_tensor* sinusoid = graph_.input(GGML_TYPE_F32, {320, 1}, time.data());
  ggml_tensor* embedding = net.linear(ggml_silu(c, net.linear(sinusoid, "est.time_mlp.linear_1")), "est.time_mlp.linear_2");
  ggml_tensor* step = mish(c, embedding);

  const auto conv_block = [&](ggml_tensor* x, const std::string& name) {  // causal conv, layer norm, mish
    return mish(c, net.layer_norm(net.conv(x, name + ".block.0", 2, 0), name + ".block.2"));
  };
  const auto resnet = [&](ggml_tensor* x, const std::string& name) {
    ggml_tensor* h = conv_block(x, name + ".block1");
    h = ggml_add(c, h, net.linear(step, name + ".mlp.1"));
    h = conv_block(h, name + ".block2");
    return ggml_add(c, h, net.linear(x, name + ".res_conv"));
  };
  const auto transformers = [&](ggml_tensor* x, const std::string& name) {
    for (int i = 0; i < 4; ++i) {
      const std::string p = name + "." + std::to_string(i) + ".";
      ggml_tensor* h = net.layer_norm(x, p + "norm1");
      h = net.attention(net.linear(h, p + "attn1.to_q"), net.linear(h, p + "attn1.to_k"),
                        net.linear(h, p + "attn1.to_v"), 8, 0.125f, exact_);
      x = ggml_add(c, x, net.linear(h, p + "attn1.to_out.0"));
      h = ggml_gelu_erf(c, net.linear(net.layer_norm(x, p + "norm3"), p + "ff.net.0.proj"));
      x = ggml_add(c, x, net.linear(h, p + "ff.net.2"));
    }
    return x;
  };

  ggml_tensor* x = transformers(resnet(input, "est.down_blocks.0.0"), "est.down_blocks.0.1");
  ggml_tensor* skip = x;
  x = net.conv(x, "est.down_blocks.0.2", 2, 0);
  for (int i = 0; i < 12; ++i) {
    const std::string p = "est.mid_blocks." + std::to_string(i);
    x = transformers(resnet(x, p + ".0"), p + ".1");
  }
  x = transformers(resnet(ggml_concat(c, x, skip, 0), "est.up_blocks.0.0"), "est.up_blocks.0.1");
  x = net.conv(x, "est.up_blocks.0.2", 2, 0);
  x = conv_block(x, "est.final_block");
  graph_.output(net.linear(x, "est.final_proj"), &velocity);  // [80, t, 2]
  graph_.build();

  const auto at = [](int i) { return 1 - std::cos(static_cast<double>(i) / kSteps * 0.5 * kPi); };  // cosine schedule
  for (int s = 0; s < kSteps; ++s) {
    if (stop()) return {};
    const double now = at(s);
    for (int i = 0; i < 160; ++i) {
      const double angle = 1000 * now * std::exp(i * -std::log(10000.0) / 159);
      time[i] = static_cast<float>(std::sin(angle));
      time[160 + i] = static_cast<float>(std::cos(angle));
    }
    for (int i = 0; i < t; ++i)
      for (int branch = 0; branch < 2; ++branch)
        std::copy_n(state.data() + static_cast<size_t>(i) * kMels, kMels,
                    in.data() + static_cast<size_t>(branch * t + i) * kChannels);
    graph_.compute();
    const float dt = static_cast<float>(at(s + 1) - now);
    const float* conditional = velocity.data();
    const float* plain = velocity.data() + static_cast<size_t>(t) * kMels;
    for (size_t i = 0; i < state.size(); ++i)
      state[i] += dt * ((1 + kGuidance) * conditional[i] - kGuidance * plain[i]);
  }
  return {state.begin() + static_cast<size_t>(prompt) * kMels, state.end()};
}

std::vector<float> S3Gen::pitch(const std::vector<float>& mel) {
  ggml_context* c = graph_.begin();
  const Net net{pack_, c};
  ggml_tensor* x = graph_.input(GGML_TYPE_F32, {kMels, static_cast<int64_t>(mel.size()) / kMels}, mel.data());
  for (int i = 0; i < 5; ++i) x = ggml_elu(c, net.conv(x, "voc.f0_predictor.condnet." + std::to_string(2 * i), 1, 1));
  std::vector<float> f0;
  graph_.output(ggml_abs(c, net.linear(x, "voc.f0_predictor.classifier")), &f0);
  graph_.run();
  return f0;
}

// The source: nine harmonics of f0 (noise where unvoiced) mixed to one channel, 480 samples per mel frame.
std::vector<float> S3Gen::excite(const std::vector<float>& f0, std::mt19937_64& rng) const {
  const int samples = static_cast<int>(f0.size()) * 480;
  constexpr int kHarmonics = 9;
  const auto mix = pack_.f32("voc.m_source.l_linear.weight");
  const float offset = pack_.f32("voc.m_source.l_linear.bias")[0];
  // the sum of nine independent noises weighted by `mix` is one noise of the combined deviation
  double spread = 0;
  for (float w : mix) spread += static_cast<double>(w) * w;
  spread = std::sqrt(spread);
  std::vector<float> phase(kHarmonics, 0.0f);
  for (int h = 1; h < kHarmonics; ++h)
    phase[h] = static_cast<float>((static_cast<double>(rng() >> 11) * 0x1.0p-53 * 2 - 1) * kPi);
  std::vector<float> source(samples);
  gaussian(rng, source.data(), source.size());
  double cycles = 0;  // cumulative f0 / sample rate
  for (int i = 0; i < samples; ++i) {
    const float hz = f0[i / 480];
    cycles += hz / static_cast<double>(kSampleRate);
    cycles -= std::floor(cycles);  // harmonics are whole multiples, so whole cycles can be dropped
    const bool voiced = hz > 10;
    float value = offset + static_cast<float>(spread) * source[i] * (voiced ? 0.003f : 0.1f / 3);
    if (voiced) {
      const float theta = static_cast<float>(2 * kPi * cycles);
      for (int h = 0; h < kHarmonics; ++h) value += mix[h] * 0.1f * std::sin((h + 1) * theta + phase[h]);
    }
    source[i] = std::tanh(value);
  }
  return source;
}

std::vector<float> S3Gen::generate(const std::vector<float>& mel, const std::vector<float>& source) {
  const int t = static_cast<int>(mel.size()) / kMels;
  const int samples = static_cast<int>(source.size());

  // ---- torch.stft(source, 16, hop 4): [real 9, imaginary 9] per frame
  const int frames = samples / 4 + 1;
  float window[16], cosine[9][16], sine[9][16];
  for (int k = 0; k < 16; ++k) window[k] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * k / 16));
  for (int b = 0; b < 9; ++b)
    for (int k = 0; k < 16; ++k) {
      cosine[b][k] = static_cast<float>(std::cos(2 * kPi * b * k / 16));
      sine[b][k] = static_cast<float>(std::sin(2 * kPi * b * k / 16));
    }
  const auto reflect = [samples](int i) { return i < 0 ? -i : i >= samples ? 2 * (samples - 1) - i : i; };
  std::vector<float> spectrum(static_cast<size_t>(frames) * 18);
  for (int f = 0; f < frames; ++f) {
    float frame[16];
    for (int k = 0; k < 16; ++k) frame[k] = source[reflect(f * 4 - 8 + k)] * window[k];
    for (int b = 0; b < 9; ++b) {
      float re = 0, im = 0;
      for (int k = 0; k < 16; ++k) re += frame[k] * cosine[b][k], im -= frame[k] * sine[b][k];
      spectrum[static_cast<size_t>(f) * 18 + b] = re;
      spectrum[static_cast<size_t>(f) * 18 + 9 + b] = im;
    }
  }

  // ---- the generator
  std::vector<float> head;  // [18, frames]
  {
    ggml_context* c = graph_.begin();
    const Net net{pack_, c};
    const auto snake = [&](ggml_tensor* x, const std::string& name) {
      ggml_tensor* s = ggml_sin(c, ggml_mul(c, x, net.f32(net.w(name + ".alpha"))));
      return ggml_add(c, x, ggml_mul(c, ggml_mul(c, s, s), net.f32(net.w(name + ".inv_alpha"))));
    };
    const auto resblock = [&](ggml_tensor* x, const std::string& name) {
      const int taps = static_cast<int>(net.w(name + ".convs1.0.weight")->ne[2]);
      int dilation = 1;
      for (int i = 0; i < 3; ++i, dilation += 2) {
        const std::string n = std::to_string(i);
        const int pad = dilation * (taps - 1) / 2;
        ggml_tensor* h = net.conv(snake(x, name + ".activations1." + n), name + ".convs1." + n, pad, pad, 1, dilation);
        h = net.conv(snake(h, name + ".activations2." + n), name + ".convs2." + n, taps / 2, taps / 2);
        x = ggml_add(c, x, h);
      }
      return x;
    };
    constexpr int kStride[3] = {8, 5, 3}, kKernel[3] = {16, 11, 7};
    constexpr int kSourcePad[3] = {7, 1, 0}, kSourceStride[3] = {15, 3, 1};
    ggml_tensor* x = graph_.input(GGML_TYPE_F32, {kMels, t}, mel.data());
    ggml_tensor* s = graph_.input(GGML_TYPE_F32, {18, frames}, spectrum.data());
    x = net.conv(x, "voc.conv_pre", 3, 3);
    for (int i = 0; i < 3; ++i) {
      const std::string n = std::to_string(i);
      x = ggml_leaky_relu(c, x, 0.1f, false);
      // transposed convolution as one convolution whose channels are the output phases
      const int64_t length = x->ne[1], reach = net.w("voc.ups." + n + ".weight")->ne[2] - 1;
      x = net.conv(x, "voc.ups." + n, static_cast<int>(reach), static_cast<int>(reach));
      const int64_t channels = x->ne[0] / kStride[i];
      x = ggml_reshape_2d(c, x, channels, x->ne[1] * kStride[i]);
      const int cut = (kKernel[i] - kStride[i]) / 2;
      x = ggml_cont(c, ggml_view_2d(c, x, channels, length * kStride[i], x->nb[1], cut * x->nb[1]));
      if (i == 2) x = ggml_concat(c, ggml_cont(c, ggml_view_2d(c, x, channels, 1, x->nb[1], x->nb[1])), x, 1);
      ggml_tensor* side = net.conv(s, "voc.source_downs." + n, kSourcePad[i], kSourcePad[i], kSourceStride[i]);
      x = ggml_add(c, x, resblock(side, "voc.source_resblocks." + n));
      ggml_tensor* sum = nullptr;
      for (int j = 0; j < 3; ++j) {
        ggml_tensor* y = resblock(x, "voc.resblocks." + std::to_string(3 * i + j));
        sum = sum ? ggml_add(c, sum, y) : y;
      }
      x = ggml_scale(c, sum, 1.0f / 3);
    }
    x = ggml_leaky_relu(c, x, 0.01f, false);
    graph_.output(net.conv(x, "voc.conv_post", 3, 3), &head);
    graph_.run();
  }

  // ---- torch.istft of exp(magnitude) e^(i sin(phase))
  const int out_frames = static_cast<int>(head.size()) / 18;
  std::vector<float> wave(static_cast<size_t>(out_frames - 1) * 4 + 16, 0.0f), energy(wave.size(), 0.0f);
  for (int f = 0; f < out_frames; ++f) {
    float re[9], im[9];
    for (int b = 0; b < 9; ++b) {
      const float magnitude = std::min(std::exp(head[static_cast<size_t>(f) * 18 + b]), 100.0f);
      const float angle = std::sin(head[static_cast<size_t>(f) * 18 + 9 + b]);
      re[b] = magnitude * std::cos(angle);
      im[b] = magnitude * std::sin(angle);
    }
    for (int k = 0; k < 16; ++k) {
      float value = re[0] + re[8] * cosine[8][k];
      for (int b = 1; b < 8; ++b) value += 2 * (re[b] * cosine[b][k] - im[b] * sine[b][k]);
      wave[static_cast<size_t>(f) * 4 + k] += value / 16 * window[k];
      energy[static_cast<size_t>(f) * 4 + k] += window[k] * window[k];
    }
  }
  std::vector<float> out(static_cast<size_t>(out_frames - 1) * 4);
  for (size_t i = 0; i < out.size(); ++i) out[i] = std::clamp(wave[i + 8] / energy[i + 8], -0.99f, 0.99f);
  return out;
}

std::vector<float> S3Gen::synthesize(const Voice& voice, const std::vector<int32_t>& tokens, std::mt19937_64& rng,
                                     const std::function<bool()>& stop, double* flow_ms, double* vocoder_ms) {
  auto start = std::chrono::steady_clock::now();
  const std::vector<float> mu = encode(voice, tokens);
  if (stop()) return {};
  const std::vector<float> mel = decode(voice, mu, rng, stop);
  if (flow_ms) *flow_ms = since(start);
  if (mel.empty() || stop()) return {};
  start = std::chrono::steady_clock::now();
  std::vector<float> audio = generate(mel, excite(pitch(mel), rng));
  // the first 20 ms are silenced and the next 20 ms fade in (the reference's echo)
  constexpr int kFade = kSampleRate / 50;
  for (int i = 0; i < 2 * kFade && i < static_cast<int>(audio.size()); ++i)
    audio[i] *= i < kFade ? 0.0f : static_cast<float>((std::cos(kPi - kPi * (i - kFade) / (kFade - 1)) + 1) / 2);
  if (vocoder_ms) *vocoder_ms = since(start);
  return audio;
}

}  // namespace mm_chatterbox
