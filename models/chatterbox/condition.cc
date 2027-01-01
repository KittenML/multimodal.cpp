// A voice from reference audio: the front ends and the three encoders of the publisher's prepare_conditionals
// (chatterbox/tts.py, models/s3gen/{s3gen,xvector,utils/mel}.py, models/voice_encoder, s3tokenizer/model_v2.py).
#include <algorithm>
#include <numbers>
#include <numeric>
#include <stdexcept>

#include "../wespeaker/fbank.h"
#include "model.h"

namespace mm_chatterbox {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr int kHidden = 256;  // voice encoder LSTM

// Power spectra [frames][n_fft/2 + 1] of `frames` periodic-Hann frames of y, `hop` apart.
std::vector<float> power_frames(const std::vector<float>& y, int n_fft, int hop, int frames) {
  const int bins = n_fft / 2 + 1;
  std::vector<float> window(n_fft), re(n_fft), im(n_fft), out(static_cast<size_t>(frames) * bins);
  for (int i = 0; i < n_fft; ++i) window[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * i / n_fft));
  for (int f = 0; f < frames; ++f) {
    for (int i = 0; i < n_fft; ++i) re[i] = y[static_cast<size_t>(f) * hop + i] * window[i], im[i] = 0;
    dft(re, im, false);
    for (int k = 0; k < bins; ++k) out[static_cast<size_t>(f) * bins + k] = re[k] * re[k] + im[k] * im[k];
  }
  return out;
}

std::vector<float> reflect_pad(const std::vector<float>& x, int pad) {
  const int n = static_cast<int>(x.size());
  std::vector<float> out(static_cast<size_t>(n) + 2 * pad);
  for (int i = 0; i < n + 2 * pad; ++i) {
    int j = i - pad;
    while (j < 0 || j >= n) j = j < 0 ? -j : 2 * (n - 1) - j;
    out[i] = x[j];
  }
  return out;
}

// filters [mels][bins] applied to spectra [frames][bins]: [frames][mels].
std::vector<float> mel(const std::vector<float>& filters, const std::vector<float>& spectra, int bins) {
  const int mels = static_cast<int>(filters.size()) / bins;
  const int frames = static_cast<int>(spectra.size()) / bins;
  std::vector<float> out(static_cast<size_t>(frames) * mels);
  for (int m = 0; m < mels; ++m) {
    int first = 0, last = bins;
    while (first < last && filters[static_cast<size_t>(m) * bins + first] == 0) ++first;
    while (last > first && filters[static_cast<size_t>(m) * bins + last - 1] == 0) --last;
    const float* w = filters.data() + static_cast<size_t>(m) * bins;
    for (int f = 0; f < frames; ++f) {
      const float* s = spectra.data() + static_cast<size_t>(f) * bins;
      float sum = 0;
      for (int k = first; k < last; ++k) sum += w[k] * s[k];
      out[static_cast<size_t>(f) * mels + m] = sum;
    }
  }
  return out;
}

// S3Tokenizer.forward: 16 kHz audio to 25 Hz speech tokens, from at most `max_frames` log mel frames.
std::vector<int32_t> tokenize(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm,
                              int max_frames) {
  constexpr int kBins = 201, kWidth = 1280, kAttentionHeads = 20, kFsmn = 31;
  const int frames_all = static_cast<int>(pcm.size()) / 160;
  std::vector<float> spectra = power_frames(reflect_pad(pcm, 200), 400, 160, frames_all);
  std::vector<float> logmel = mel(pack.f32("fe.mel_16k_tok"), spectra, kBins);
  float top = -1e30f;
  for (float& v : logmel) v = std::log10(std::max(v, 1e-10f)), top = std::max(top, v);
  for (float& v : logmel) v = (std::max(v, top - 8.0f) + 4.0f) / 4.0f;
  const int frames = std::min(frames_all, max_frames);

  Graph graph(backend);
  ggml_context* c = graph.begin();
  const Net net{pack, c};
  ggml_tensor* x = graph.input(GGML_TYPE_F32, {128, frames}, logmel.data());
  x = ggml_gelu_erf(c, net.conv(x, "tok.encoder.conv1", 1, 1, 2));
  x = ggml_gelu_erf(c, net.conv(x, "tok.encoder.conv2", 1, 1, 2));
  const int64_t t = x->ne[1];
  std::vector<int32_t> steps(t);
  std::iota(steps.begin(), steps.end(), 0);
  ggml_tensor* positions = graph.input(GGML_TYPE_I32, {t}, steps.data());
  const auto rotate = [&](ggml_tensor* v) {
    v = ggml_reshape_3d(c, v, kHeadDim, kAttentionHeads, t);
    v = ggml_rope_ext(c, v, positions, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                      0.0f);
    return ggml_reshape_2d(c, v, kWidth, t);
  };
  for (int i = 0; i < 6; ++i) {
    const std::string p = "tok.encoder.blocks." + std::to_string(i) + ".";
    ggml_tensor* h = net.layer_norm(x, p + "attn_ln");
    ggml_tensor* q = rotate(net.linear(h, p + "attn.query"));
    ggml_tensor* k = rotate(net.linear(h, p + "attn.key"));
    ggml_tensor* v = net.linear(h, p + "attn.value");
    ggml_tensor* attn = net.linear(net.attention(q, k, v, kAttentionHeads, 0.125f, true), p + "attn.out");
    // the FSMN memory: a depthwise convolution of the values, plus the values
    ggml_tensor* weight = net.f32(net.w(p + "attn.fsmn_block.weight"));  // [1, 1280, 31]
    ggml_tensor* padded = ggml_pad_ext(c, v, 0, 0, kFsmn / 2, kFsmn / 2, 0, 0, 0, 0);
    ggml_tensor* memory = v;
    for (int j = 0; j < kFsmn; ++j) {
      ggml_tensor* tap = ggml_view_2d(c, padded, kWidth, t, padded->nb[1], j * padded->nb[1]);
      ggml_tensor* w = ggml_view_1d(c, weight, kWidth, static_cast<size_t>(j) * kWidth * sizeof(float));
      memory = ggml_add(c, memory, ggml_mul(c, tap, w));
    }
    x = ggml_add(c, x, ggml_add(c, attn, memory));
    h = net.linear(net.layer_norm(x, p + "mlp_ln"), p + "mlp.0");
    x = ggml_add(c, x, net.linear(ggml_gelu_erf(c, h), p + "mlp.2"));
  }
  std::vector<float> down;  // [8, t]
  graph.output(net.linear(x, "tok.quantizer._codebook.project_down"), &down);
  graph.run();
  std::vector<int32_t> tokens(t);
  for (int64_t i = 0; i < t; ++i) {
    int code = 0, power = 1;
    for (int d = 0; d < 8; ++d, power *= 3)
      code += (static_cast<int>(std::nearbyint(std::tanh(down[i * 8 + d]) * 0.999f)) + 1) * power;
    tokens[i] = code;
  }
  return tokens;
}

// VoiceEncoder.embeds_from_wavs: trim silence, cut into overlapping 1.6 s partials, 3-layer LSTM, average.
std::vector<float> voice_embedding(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm16) {
  // librosa.effects.trim(top_db=20): RMS over centred, zero-padded 2048-sample frames every 512 samples
  const int n = static_cast<int>(pcm16.size());
  const int windows = 1 + n / 512;
  std::vector<double> power(windows);
  for (int f = 0; f < windows; ++f) {
    double sum = 0;
    for (int i = std::max(0, f * 512 - 1024); i < std::min(n, f * 512 + 1024); ++i)
      sum += static_cast<double>(pcm16[i]) * pcm16[i];
    power[f] = sum / 2048;
  }
  const double reference = std::max(1e-10, *std::max_element(power.begin(), power.end()));
  int first = -1, last = -1;
  for (int f = 0; f < windows; ++f)
    if (10 * std::log10(std::max(1e-10, power[f])) - 10 * std::log10(reference) > -20) {
      if (first < 0) first = f;
      last = f;
    }
  std::vector<float> wav;
  if (first >= 0)
    wav.assign(pcm16.begin() + std::min(n, first * 512), pcm16.begin() + std::min(n, (last + 1) * 512));
  if (wav.size() < 400) throw std::invalid_argument("the reference audio has no speech");

  const int frames = 1 + static_cast<int>(wav.size()) / 160;
  std::vector<float> spectra = power_frames(reflect_pad(wav, 200), 400, 160, frames);
  const std::vector<float> mels = mel(pack.f32("fe.mel_16k_ve"), spectra, 201);
  constexpr int kPartial = 160, kStep = 77, kBands = 40;
  const int room = std::max(frames - kPartial + kStep, 0);
  int partials = room / kStep;
  if (partials == 0 || (room % kStep + (kPartial - kStep)) / static_cast<double>(kPartial) >= 0.8) ++partials;
  std::vector<float> batch(static_cast<size_t>(kBands) * partials * kPartial);  // [mel, partial, time]
  for (int p = 0; p < partials; ++p)
    for (int t = 0; t < kPartial; ++t)
      if (p * kStep + t < frames)
        std::copy_n(mels.data() + static_cast<size_t>(p * kStep + t) * kBands, kBands,
                    batch.data() + (static_cast<size_t>(t) * partials + p) * kBands);

  Graph graph(backend);
  ggml_context* c = graph.begin();
  const Net net{pack, c};
  ggml_tensor* x = graph.input(GGML_TYPE_F32, {kBands, partials, kPartial}, batch.data());
  ggml_tensor *in_w[3], *hidden_w[3], *bias[3], *h[3] = {}, *cell[3] = {};
  for (int l = 0; l < 3; ++l) {
    const std::string suffix = "_l" + std::to_string(l);
    in_w[l] = net.w("ve.lstm.weight_ih" + suffix);
    hidden_w[l] = net.w("ve.lstm.weight_hh" + suffix);
    bias[l] = ggml_add(c, net.f32(net.w("ve.lstm.bias_ih" + suffix)), net.f32(net.w("ve.lstm.bias_hh" + suffix)));
  }
  for (int t = 0; t < kPartial; ++t) {
    ggml_tensor* input = ggml_view_2d(c, x, kBands, partials, x->nb[1], t * x->nb[2]);
    for (int l = 0; l < 3; ++l) {
      ggml_tensor* gates = ggml_mul_mat(c, in_w[l], input);
      if (h[l]) gates = ggml_add(c, gates, ggml_mul_mat(c, hidden_w[l], h[l]));
      gates = ggml_add(c, gates, bias[l]);
      const auto gate = [&](int k) {  // PyTorch's order: input, forget, new value, output
        return ggml_cont(c, ggml_view_2d(c, gates, kHidden, partials, gates->nb[1], k * kHidden * sizeof(float)));
      };
      ggml_tensor* fresh = ggml_mul(c, ggml_sigmoid(c, gate(0)), ggml_tanh(c, gate(2)));
      cell[l] = cell[l] ? ggml_add(c, ggml_mul(c, ggml_sigmoid(c, gate(1)), cell[l]), fresh) : fresh;
      h[l] = ggml_mul(c, ggml_sigmoid(c, gate(3)), ggml_tanh(c, cell[l]));
      input = h[l];
    }
  }
  std::vector<float> last_hidden;
  graph.output(h[2], &last_hidden);
  graph.run();

  const auto weight = pack.f32("ve.proj.weight"), shift = pack.f32("ve.proj.bias");
  std::vector<float> sum(kHidden), embed(kHidden);
  const auto unit = [](std::vector<float>& v) {
    double norm = 0;
    for (float value : v) norm += static_cast<double>(value) * value;
    const float scale = static_cast<float>(1 / std::max(std::sqrt(norm), 1e-12));
    for (float& value : v) value *= scale;
  };
  for (int p = 0; p < partials; ++p) {
    for (int i = 0; i < kHidden; ++i) {
      float value = shift[i];
      for (int k = 0; k < kHidden; ++k) value += weight[i * kHidden + k] * last_hidden[p * kHidden + k];
      embed[i] = std::max(value, 0.0f);
    }
    unit(embed);
    for (int i = 0; i < kHidden; ++i) sum[i] += embed[i];
  }
  unit(sum);
  return sum;
}

// CAMPPlus (xvector.py) on the Kaldi fbank of the 16 kHz reference.
std::vector<float> campplus(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm16,
                            vc::platform::ThreadPool* pool) {
  std::vector<float> scaled(pcm16);
  for (float& v : scaled) v /= 32768.0f;  // the front end rescales to int16; the publisher does not
  const std::vector<float> features = mm_wespeaker::fbank(scaled, pool, true, true);  // [frames][80]
  const int frames = static_cast<int>(features.size()) / kMels;
  std::vector<float> image(features.size());  // [frames (width), 80 (height)]
  for (int t = 0; t < frames; ++t)
    for (int m = 0; m < kMels; ++m) image[static_cast<size_t>(m) * frames + t] = features[static_cast<size_t>(t) * kMels + m];

  Graph graph(backend);
  ggml_context* c = graph.begin();
  const Net net{pack, c};
  // conv and batch norm of an image [width, height, channels]; the result is [channels, width * height]
  const auto conv2d = [&](ggml_tensor* x, const std::string& conv, const std::string& norm, int stride_height) {
    ggml_tensor* w = net.w(conv + ".weight");  // [kw, kh, in, out]
    const int pad = static_cast<int>(w->ne[0]) / 2;
    ggml_tensor* cols = ggml_im2col(c, w, x, 1, stride_height, pad, pad, 1, 1, true, GGML_TYPE_F32);
    const int64_t size = w->ne[0] * w->ne[1] * w->ne[2];
    ggml_tensor* y = ggml_mul_mat(c, ggml_reshape_2d(c, w, size, w->ne[3]),
                                  ggml_reshape_2d(c, cols, size, cols->ne[1] * cols->ne[2]));
    return ggml_add(c, ggml_mul(c, y, net.w(norm + ".scale")), net.w(norm + ".shift"));
  };
  const auto to_image = [&](ggml_tensor* y, int64_t width) {
    y = ggml_reshape_3d(c, y, y->ne[0], width, y->ne[1] / width);
    return ggml_cont(c, ggml_permute(c, y, 2, 0, 1, 3));
  };
  ggml_tensor* x = graph.input(GGML_TYPE_F32, {frames, kMels, 1}, image.data());
  ggml_tensor* flat = ggml_relu(c, conv2d(x, "spk.head.conv1", "spk.head.bn1", 1));
  x = to_image(flat, frames);
  for (const char* block : {"layer1.0", "layer1.1", "layer2.0", "layer2.1"}) {
    const std::string p = std::string("spk.head.") + block + ".";
    const int stride = p.ends_with(".0.") ? 2 : 1;
    ggml_tensor* y = ggml_relu(c, conv2d(x, p + "conv1", p + "bn1", stride));
    y = conv2d(to_image(y, frames), p + "conv2", p + "bn2", 1);
    flat = ggml_relu(c, ggml_add(c, y, stride == 2 ? conv2d(x, p + "shortcut.0", p + "shortcut.1", 2) : flat));
    x = to_image(flat, frames);
  }
  flat = ggml_relu(c, conv2d(x, "spk.head.conv2", "spk.head.bn2", 2));  // [32, frames * 10]
  x = ggml_reshape_3d(c, flat, flat->ne[0], frames, flat->ne[1] / frames);
  x = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));                 // [10, 32, frames]
  x = ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], x->ne[2]);         // [320, frames]

  const auto norm = [&](ggml_tensor* v, const std::string& name) {
    return ggml_relu(c, ggml_add(c, ggml_mul(c, v, net.w(name + ".scale")), net.w(name + ".shift")));
  };
  x = norm(net.conv(x, "spk.xvector.tdnn.linear", 2, 2, 2), "spk.xvector.tdnn.nonlinear.batchnorm");
  const int64_t t = x->ne[1];
  // the context of a CAM layer: the mean of everything plus the mean of each 100-frame segment, as one matrix
  std::vector<float> context(static_cast<size_t>(t) * t, 1.0f / t);
  for (int64_t out = 0; out < t; ++out) {
    const int64_t first = out / 100 * 100, length = std::min<int64_t>(100, t - first);
    for (int64_t in = first; in < first + length; ++in) context[out * t + in] += 1.0f / length;
  }
  ggml_tensor* pool_matrix = graph.input(GGML_TYPE_F32, {t, t}, context.data());
  constexpr int kBlockLayers[3] = {12, 24, 16}, kDilation[3] = {1, 2, 2};
  for (int b = 0; b < 3; ++b) {
    for (int i = 1; i <= kBlockLayers[b]; ++i) {
      const std::string p = "spk.xvector.block" + std::to_string(b + 1) + ".tdnnd" + std::to_string(i) + ".";
      ggml_tensor* y = net.linear(norm(x, p + "nonlinear1.batchnorm"), p + "linear1");
      y = norm(y, p + "nonlinear2.batchnorm");
      ggml_tensor* local = net.conv(y, p + "cam_layer.linear_local", kDilation[b], kDilation[b], 1, kDilation[b]);
      ggml_tensor* h = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, y)), pool_matrix);
      h = ggml_relu(c, net.linear(h, p + "cam_layer.linear1"));
      h = ggml_sigmoid(c, net.linear(h, p + "cam_layer.linear2"));
      x = ggml_concat(c, x, ggml_mul(c, local, h), 0);
    }
    const std::string p = "spk.xvector.transit" + std::to_string(b + 1) + ".";
    x = net.linear(norm(x, p + "nonlinear.batchnorm"), p + "linear");
  }
  std::vector<float> frame_level;  // [512, t]
  graph.output(norm(x, "spk.xvector.out_nonlinear.batchnorm"), &frame_level);
  graph.run();

  const int channels = static_cast<int>(frame_level.size() / t);
  std::vector<float> stats(2 * channels);
  for (int ch = 0; ch < channels; ++ch) {
    double mean = 0, square = 0;
    for (int64_t i = 0; i < t; ++i) mean += frame_level[i * channels + ch];
    mean /= t;
    for (int64_t i = 0; i < t; ++i) square += std::pow(frame_level[i * channels + ch] - mean, 2);
    stats[ch] = static_cast<float>(mean);
    stats[channels + ch] = static_cast<float>(std::sqrt(square / std::max<int64_t>(1, t - 1)));
  }
  const auto weight = pack.f32("spk.xvector.dense.linear.weight");
  const auto scale = pack.f32("spk.xvector.dense.nonlinear.batchnorm.scale");
  const auto shift = pack.f32("spk.xvector.dense.nonlinear.batchnorm.shift");
  std::vector<float> out(scale.size());
  for (size_t i = 0; i < out.size(); ++i) {
    float value = 0;
    for (size_t k = 0; k < stats.size(); ++k) value += weight[i * stats.size() + k] * stats[k];
    out[i] = value * scale[i] + shift[i];
  }
  return out;
}

}  // namespace

Voice builtin_voice(const Pack& pack) {
  return {pack.f32("conds.speaker_emb"), pack.i32("conds.cond_tokens"), pack.i32("conds.prompt_token"),
          pack.f32("conds.prompt_feat"), pack.f32("conds.embedding")};
}

Voice encode_reference(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm, int rate,
                       vc::platform::ThreadPool* pool) {
  if (rate <= 0 || pcm.size() < static_cast<size_t>(rate) / 2)
    throw std::invalid_argument("the reference audio must be at least 0.5 s long");
  if (std::all_of(pcm.begin(), pcm.end(), [](float v) { return v == 0; }))
    throw std::invalid_argument("the reference audio is silent");
  // shortcut: the publisher loads and resamples with librosa (soxr); this uses torchaudio's windowed sinc for every
  // rate change. Port soxr if cloned voices ever need to match the publisher's sample for sample.
  const std::vector<float> full = resample(pcm, rate, kSampleRate);
  const std::vector<float> full16 = resample(full, kSampleRate, 16000);
  std::vector<float> clip(full.begin(), full.begin() + std::min<size_t>(full.size(), 10 * kSampleRate));
  const std::vector<float> clip16 = resample(clip, kSampleRate, 16000);

  Voice voice;
  // S3Gen's prompt: 24 kHz log mels and the speech tokens of the same 10 s, two frames per token
  const int frames = static_cast<int>(clip.size()) / 480;
  std::vector<float> spectra = power_frames(reflect_pad(clip, 720), 1920, 480, frames);
  for (float& v : spectra) v = std::sqrt(v + 1e-9f);
  voice.prompt_feat = mel(pack.f32("fe.mel_24k"), spectra, 961);
  for (float& v : voice.prompt_feat) v = std::log(std::max(v, 1e-5f));
  voice.prompt_token = tokenize(pack, backend, clip16, 1 << 20);
  voice.prompt_token.resize(std::min<size_t>(voice.prompt_token.size(), frames / 2));
  // T3's prompt: the speech tokens of the first 6 s
  const std::vector<float> head(full16.begin(), full16.begin() + std::min<size_t>(full16.size(), 6 * 16000));
  voice.cond_tokens = tokenize(pack, backend, head, 600);
  if (voice.cond_tokens.size() > 150) voice.cond_tokens.resize(150);
  voice.speaker = voice_embedding(pack, backend, full16);
  voice.xvector = campplus(pack, backend, clip16, pool);
  return voice;
}

}  // namespace mm_chatterbox
