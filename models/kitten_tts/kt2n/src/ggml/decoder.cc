#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>

#include "container.h"
#include "json.h"
#include "kt2n/bf16.h"
#include "kt2n/platform.h"
#include "philox.h"
#include "vector_ops.h"

namespace kt2n::gg {
namespace {

constexpr int kMel = render::kMel, kEnc = render::kEncDim, kHeads = render::kEncHeads, kHead = render::kEncHeadDim;
constexpr int kEst = render::kEstDim, kKeys = kHeads * kHead;
constexpr int kSteps = render::kFlowSteps, kEstLayers = render::kEstAttnLayers, kConvs = render::kEstCausalConvs;
constexpr int kStages = render::kEstMidBlocks + 2, kEncLayers = render::kEnc1Layers + render::kEnc2Layers;
constexpr int kFft = render::kIstftNfft, kHop = render::kIstftHop, kBins = kFft / 2 + 1, kHarmonics = render::kHarmonics;
constexpr int kFrame = render::kSamplesPerFrame, kSourceCache = render::kSourceCacheSamples;
constexpr int kUp[3] = {8, 5, 3}, kUpKernel[3] = {16, 11, 7}, kUpWidth[4] = {512, 256, 128, 64};
constexpr int kDown[3] = {15, 3, 1}, kDownKernel[3] = {30, 6, 1}, kDownPad[3] = {7, 1, 0};
constexpr int kBlockKernel[3] = {3, 7, 11}, kSourceBlockKernel[3] = {7, 7, 11}, kDilation[3] = {1, 3, 5};
// The vocoder looks at most 14 frames to either side (3 of conv_pre, 7.5 and 2 of the residual blocks), so frames
// rendered in windows with this much context equal the ones of a single pass, in a bounded amount of memory.
constexpr int kVocoderContext = 16, kVocoderWindow = 256;
constexpr float kScale = 22.627416997969522f;  // sqrt(512)
constexpr double kPi = 3.14159265358979323846;

struct Linear { ggml_tensor *w = nullptr, *b = nullptr; };
struct Norm { ggml_tensor *w = nullptr, *b = nullptr; };
struct EncoderLayer { Norm attention_norm, ff_norm; Linear qkv, out, ff1, ff2; ggml_tensor *u, *v, *position; };
struct Resnet { Linear conv1, conv2, shortcut; Norm norm1, norm2; ggml_tensor* time[kSteps]; };
struct Transformer { Norm norm1, norm3; Linear qkv, out, ff1, ff2; };
struct Residual { Linear conv1[3], conv2[3]; ggml_tensor *alpha1[3], *alpha2[3]; };

float rounded(float x) { return round_through_bf16(x); }

}  // namespace

struct Decoder::Impl {
  Impl(const Device& d, const std::string& path, ggml_type estimator);
  ~Impl() { platform::unmap_file(base, size); }

  // ---- weights
  const Device& device;
  const uint8_t* base = nullptr;
  uint64_t size = 0;
  Context weights;
  std::map<ggml_backend_buffer_type*, Context> matrices;  // by the layout their products run fastest in
  std::vector<Buffer> weight_buffers;
  const float *token_embedding = nullptr, *speaker_w = nullptr, *speaker_b = nullptr;  // in the mapped file
  Linear embed, pre1, pre2, up, up_embed, project;
  Norm embed_norm, up_norm, after_norm;
  std::vector<EncoderLayer> encoder;
  std::vector<Resnet> resnets;
  std::vector<Transformer> transformers;
  Linear est_down, est_up, est_final, est_project;
  Norm est_final_norm;
  Linear f0[5], f0_out, conv_pre, conv_post, ups[3], downs[3];
  Residual blocks[9], source_blocks[3];
  std::vector<float> source_w, window;
  float source_b = 0;

  // The relative-position rows of every encoder layer, for distances up to `reach` - 1.
  int reach = 0;
  Context position_context;
  Buffer position_buffer;
  std::vector<ggml_tensor*> positions;
  void reach_positions(int positions_needed);

  // ---- graphs
  GraphRunner run;
  ggml_context* c = nullptr;
  ggml_tensor* linear(ggml_tensor* x, const Linear& l) {
    x = ggml_mul_mat(c, l.w, x);
    return l.b ? ggml_add(c, x, l.b) : x;
  }
  ggml_tensor* norm(ggml_tensor* x, const Norm& n, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), n.w), n.b);
  }
  ggml_tensor* zeros(int64_t width, int64_t rows) {
    ggml_tensor* z = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
    ggml_set_input(z);
    zero_inputs.push_back(z);
    return z;
  }
  std::vector<ggml_tensor*> zero_inputs;
  ggml_tensor* rows(ggml_tensor* x, int64_t first, int64_t count) {
    return ggml_view_2d(c, x, x->ne[0], count, x->nb[1], size_t(first) * x->nb[1]);
  }
  // x [channels, time]; the weights take the kernel's taps side by side, so a convolution is a matrix product over
  // windows of x.
  ggml_tensor* conv(ggml_tensor* x, const Linear& l, int kernel, int left, int right, int dilation = 1, int stride = 1) {
    if (left > 0) x = ggml_concat(c, zeros(x->ne[0], left), x, 1);
    if (right > 0) x = ggml_concat(c, x, zeros(x->ne[0], right), 1);
    const int64_t steps = (x->ne[1] - dilation * (kernel - 1) - 1) / stride + 1;
    if (dilation == 1 && device.windows_in_place(l.w))
      x = ggml_view_2d(c, x, x->ne[0] * kernel, steps, size_t(stride) * x->nb[1], 0);
    else if (kernel > 1 || stride > 1)
      x = ggml_cont_2d(c, ggml_view_3d(c, x, x->ne[0], kernel, steps, size_t(dilation) * x->nb[1], size_t(stride) * x->nb[1], 0),
                       x->ne[0] * kernel, steps);
    return linear(x, l);
  }
  ggml_tensor* heads(ggml_tensor* store, int64_t seen) {  // [head width, positions, heads]
    return ggml_view_3d(c, store, kHead, seen, kHeads, store->nb[1], ggml_row_size(store->type, kHead), 0);
  }
  ggml_tensor* store(ggml_tensor* qkv, int part, ggml_tensor* cache, int64_t past);
  ggml_tensor* chunk_mask(int64_t past, int64_t fresh, int chunk, ggml_type type, int64_t padded = 0);
  ggml_tensor* conformer(ggml_tensor* x, size_t layer, FlowState* state, int64_t past, ggml_tensor* mask);
  ggml_tensor* residual(ggml_tensor* x, const Residual& r, int kernel);
  std::vector<std::pair<ggml_tensor*, std::vector<float>>> mask_inputs;
  void start();
  void compute(ggml_tensor* out);

  std::vector<float> flow(FlowState* state, const FlowInput& in);
  std::vector<float> pitch(const std::vector<float>& mel, int frames);
  std::vector<float> source(const std::vector<float>& f0, const std::vector<float>& cache, uint64_t seed) const;
  std::vector<float> spectrum(const std::vector<float>& wave) const;
  std::vector<float> synthesis(const std::vector<float>& mel, int frames, const std::vector<float>& spectrum);
};

Decoder::Impl::Impl(const Device& d, const std::string& path, ggml_type estimator)
    : device(d), run(d, 9216) {
  std::string reason;
  if (platform::map_file(path, &base, &size, &reason) != platform::MapResult::kOk) throw std::runtime_error("cannot read " + path + ": " + reason);
  const auto layout = container::layout(base, size, "KT2NS3G1");
  const json::Value meta = json::parse(std::string_view(reinterpret_cast<const char*>(base) + layout.meta_off, layout.meta_len));
  struct Source { std::vector<int64_t> shape; const uint8_t* data; bool bf16; };
  std::map<std::string, Source> file;
  for (const auto& t : meta.get("tensors")->items()) {
    const json::Value* data = t.get("data");
    Source s{{}, base + layout.data_off + data->get("off")->as_int(), t.get("dtype")->as_string() == "bf16"};
    int64_t n = s.bf16 ? 2 : 4;
    for (const auto& e : data->get("shape")->items()) s.shape.push_back(e.as_int()), n *= e.as_int();
    if (n != data->get("len")->as_int() || uint64_t(data->get("off")->as_int() + n) > layout.data_len)
      throw std::runtime_error("bad tensor in " + path);
    file.emplace(t.get("name")->as_string(), std::move(s));
  }
  const auto read = [&](const std::string& name, const std::vector<int64_t>& shape) {
    const auto it = file.find(name);
    if (it == file.end()) throw std::runtime_error("missing tensor " + name);
    if (it->second.shape != shape) throw std::runtime_error("unexpected shape of " + name);
    size_t n = 1;
    for (int64_t e : shape) n *= size_t(e);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
      if (it->second.bf16) out[i] = bf16_to_f32(reinterpret_cast<const uint16_t*>(it->second.data)[i]);
      else out[i] = reinterpret_cast<const float*>(it->second.data)[i];
    return out;
  };
  const auto mapped = [&](const std::string& name, const std::vector<int64_t>& shape) {
    const auto it = file.find(name);
    if (it == file.end() || it->second.shape != shape || it->second.bf16) throw std::runtime_error("bad tensor " + name);
    return reinterpret_cast<const float*>(it->second.data);
  };

  // Tensors first, then one buffer for all, then their values one at a time.
  weights.reset(ggml_init({ggml_tensor_overhead() * 2048, nullptr, true}));
  std::vector<std::pair<ggml_tensor*, std::function<std::vector<float>()>>> fill;
  const auto tensor = [&](ggml_type type, int64_t ne0, int64_t ne1, std::function<std::vector<float>()> values) {
    ggml_tensor* t = ne1 ? ggml_new_tensor_2d(weights.get(), type, ne0, ne1) : ggml_new_tensor_1d(weights.get(), type, ne0);
    fill.emplace_back(t, std::move(values));
    return t;
  };
  const auto matrix = [&](ggml_type type, int64_t in, int64_t out, std::function<std::vector<float>()> values) {
    ggml_backend_buffer_type* layout = device.weight_buffer_type(type, in, out);
    if (layout == ggml_backend_get_default_buffer_type(device.backend())) return tensor(type, in, out, std::move(values));
    Context& held = matrices[layout];
    if (!held) held.reset(ggml_init({ggml_tensor_overhead() * 1024, nullptr, true}));
    fill.emplace_back(ggml_new_tensor_2d(held.get(), type, in, out), std::move(values));
    return fill.back().first;
  };
  const auto vec = [&](const std::string& name, int64_t n) { return tensor(GGML_TYPE_F32, n, 0, [=] { return read(name, {n}); }); };
  const auto lin = [&](const std::string& name, int64_t out, int64_t in, bool bias = true, ggml_type type = GGML_TYPE_F32) {
    return Linear{matrix(type, in, out, [=] { return read(name + ".weight", {out, in}); }), bias ? vec(name + ".bias", out) : nullptr};
  };
  const auto con = [&](const std::string& name, int64_t out, int64_t in, int64_t kernel, ggml_type type = GGML_TYPE_F32) {
    return Linear{matrix(type, in * kernel, out, [=] {
                    const auto w = read(name + ".weight", {out, in, kernel});
                    std::vector<float> t(w.size());
                    for (int64_t o = 0; o < out; ++o)
                      for (int64_t i = 0; i < in; ++i)
                        for (int64_t k = 0; k < kernel; ++k) t[size_t((o * kernel + k) * in + i)] = w[size_t((o * in + i) * kernel + k)];
                    return t;
                  }),
                  vec(name + ".bias", out)};
  };
  const auto nor = [&](const std::string& name, int64_t n) { return Norm{vec(name + ".weight", n), vec(name + ".bias", n)}; };
  const auto fused = [&](const std::array<std::string, 3>& names, int64_t in, bool bias, ggml_type type) {
    const auto join = [=](const char* kind, std::vector<int64_t> shape) {
      std::vector<float> all;
      for (const auto& n : names) {
        const auto one = read(n + kind, shape);
        all.insert(all.end(), one.begin(), one.end());
      }
      return all;
    };
    return Linear{matrix(type, in, 3 * kKeys, [=] { return join(".weight", {kKeys, in}); }),
                  bias ? tensor(GGML_TYPE_F32, 3 * kKeys, 0, [=] { return join(".bias", {kKeys}); }) : nullptr};
  };

  const std::string enc = "flow.encoder.", est = "flow.decoder.estimator.", voc = "mel2wav.";
  token_embedding = mapped("flow.input_embedding.weight", {render::kVocab, kEnc});
  speaker_w = mapped("flow.spk_embed_affine_layer.weight", {kMel, render::kSpkDim});
  speaker_b = mapped("flow.spk_embed_affine_layer.bias", {kMel});
  embed = lin(enc + "embed.out.0", kEnc, kEnc), embed_norm = nor(enc + "embed.out.1", kEnc);
  pre1 = con(enc + "pre_lookahead_layer.conv1", kEnc, kEnc, 4), pre2 = con(enc + "pre_lookahead_layer.conv2", kEnc, kEnc, 3);
  up = con(enc + "up_layer.conv", kEnc, kEnc, 5);
  up_embed = lin(enc + "up_embed.out.0", kEnc, kEnc), up_norm = nor(enc + "up_embed.out.1", kEnc);
  after_norm = nor(enc + "after_norm", kEnc), project = lin("flow.encoder_proj", kMel, kEnc);
  for (int i = 0; i < kEncLayers; ++i) {
    const std::string p = i < render::kEnc1Layers ? enc + "encoders." + std::to_string(i) + "."
                                                  : enc + "up_encoders." + std::to_string(i - render::kEnc1Layers) + ".";
    const std::string a = p + "self_attn.";
    encoder.push_back({nor(p + "norm_mha", kEnc), nor(p + "norm_ff", kEnc),
                       fused({a + "linear_q", a + "linear_k", a + "linear_v"}, kEnc, true, GGML_TYPE_F32), lin(a + "linear_out", kEnc, kEnc),
                       lin(p + "feed_forward.w_1", render::kEncFfn, kEnc), lin(p + "feed_forward.w_2", kEnc, render::kEncFfn),
                       tensor(GGML_TYPE_F32, kHead, kHeads, [=] { return read(a + "pos_bias_u", {kHeads, kHead}); }),
                       tensor(GGML_TYPE_F32, kHead, kHeads, [=] { return read(a + "pos_bias_v", {kHeads, kHead}); }),
                       lin(a + "linear_pos", kEnc, kEnc, false).w});
  }

  // The time embedding of each step, projected for each residual block (src/render/estimator/estimator.cu).
  const auto multiply = [&](const std::string& name, const std::vector<float>& x, int out, bool bias) {
    const int in = int(x.size());
    const auto w = read(name + ".weight", {out, in});
    const auto b = bias ? read(name + ".bias", {out}) : std::vector<float>(size_t(out));
    std::vector<float> y(static_cast<size_t>(out));
    for (int o = 0; o < out; ++o) {
      double sum = b[size_t(o)];
      for (int i = 0; i < in; ++i) sum += double(w[size_t(o) * size_t(in) + size_t(i)]) * x[size_t(i)];
      y[size_t(o)] = rounded(float(sum));
    }
    return y;
  };
  std::vector<float> at[3];
  for (int i = 0; i < 3; ++i) {
    constexpr int half = 160;
    const float step = float(std::log(10000.0) / double(half - 1)), t = rounded(1000.0f * 0.5f * float(i));
    std::vector<float> e(2 * half);
    for (int k = 0; k < half; ++k) {
      const float angle = t * std::exp(float(k) * -step);
      e[size_t(k)] = rounded(std::sin(angle)), e[size_t(k + half)] = rounded(std::cos(angle));
    }
    auto h = multiply(est + "time_mlp.linear_1", e, render::kEstTimeDim, true);
    for (float& v : h) v = rounded(v / (1.0f + std::exp(-v)));
    at[i] = multiply(est + "time_mlp.linear_2", h, render::kEstTimeDim, true);
  }
  std::vector<float> time[kSteps];
  for (int s = 0; s < kSteps; ++s) {
    auto both = at[s];
    both.insert(both.end(), at[s + 1].begin(), at[s + 1].end());
    time[s] = multiply(est + "time_embed_mixer", both, render::kEstTimeDim, false);
    for (float& v : time[s]) v = rounded(v * std::tanh(std::log1p(std::exp(v))));
  }
  const auto stage = [](int i) {
    return i == 0 ? std::string("down_blocks.0.") : i == kStages - 1 ? std::string("up_blocks.0.") : "mid_blocks." + std::to_string(i - 1) + ".";
  };
  for (int i = 0; i < kStages; ++i) {
    const std::string p = est + stage(i) + "0.";
    const int in = i == 0 ? render::kEstIn : i == kStages - 1 ? 2 * kEst : kEst;
    Resnet r{con(p + "block1.block.0", kEst, in, 3, estimator), con(p + "block2.block.0", kEst, kEst, 3, estimator),
             con(p + "res_conv", kEst, in, 1, estimator), nor(p + "block1.block.2", kEst), nor(p + "block2.block.2", kEst), {}};
    for (int s = 0; s < kSteps; ++s) {
      const auto projected = multiply(p + "mlp.1", time[s], kEst, true);
      r.time[s] = tensor(GGML_TYPE_F32, kEst, 0, [=] { return projected; });
    }
    resnets.push_back(r);
    for (int j = 0; j < render::kEstTfPerBlock; ++j) {
      const std::string t = est + stage(i) + "1." + std::to_string(j) + ".", a = t + "attn1.";
      transformers.push_back({nor(t + "norm1", kEst), nor(t + "norm3", kEst), fused({a + "to_q", a + "to_k", a + "to_v"}, kEst, false, estimator),
                              lin(a + "to_out.0", kEst, kKeys, true, estimator), lin(t + "ff.net.0.proj", render::kEstFfn, kEst, true, estimator),
                              lin(t + "ff.net.2", kEst, render::kEstFfn, true, estimator)});
    }
  }
  est_down = con(est + "down_blocks.0.2", kEst, kEst, 3, estimator), est_up = con(est + "up_blocks.0.2", kEst, kEst, 3, estimator);
  est_final = con(est + "final_block.block.0", kEst, kEst, 3, estimator), est_final_norm = nor(est + "final_block.block.2", kEst);
  est_project = con(est + "final_proj", kMel, kEst, 1, estimator);

  for (int i = 0; i < 5; ++i) f0[i] = con(voc + "f0_predictor.condnet." + std::to_string(2 * i), 512, i ? 512 : kMel, 3);
  f0_out = lin(voc + "f0_predictor.classifier", 1, 512);
  conv_pre = con(voc + "conv_pre", kUpWidth[0], kMel, 7), conv_post = con(voc + "conv_post", 2 * kBins, kUpWidth[3], 7);
  source_w = read(voc + "m_source.l_linear.weight", {1, kHarmonics}), source_b = read(voc + "m_source.l_linear.bias", {1})[0];
  const auto block = [&](const std::string& p, int width, int kernel) {
    Residual r;
    for (int j = 0; j < 3; ++j) {
      const std::string n = "." + std::to_string(j);
      r.conv1[j] = con(p + "convs1" + n, width, width, kernel), r.conv2[j] = con(p + "convs2" + n, width, width, kernel);
      r.alpha1[j] = vec(p + "activations1" + n + ".alpha", width), r.alpha2[j] = vec(p + "activations2" + n + ".alpha", width);
    }
    return r;
  };
  for (int i = 0; i < 3; ++i) {
    const int64_t in = kUpWidth[i], out = kUpWidth[i + 1], rate = kUp[i], kernel = kUpKernel[i], taps = (kernel + rate - 1) / rate;
    const std::string n = std::to_string(i);
    // A transposed convolution as a plain one that gives `rate` output steps per input step.
    ups[i] = {matrix(GGML_TYPE_F32, in * taps, out * rate, [=] {
                const auto w = read(voc + "ups." + n + ".weight", {in, out, kernel});
                std::vector<float> t(size_t(in * taps * out * rate));
                for (int64_t phase = 0; phase < rate; ++phase)
                  for (int64_t tap = 0; tap < taps; ++tap) {
                    const int64_t k = phase + (taps - 1 - tap) * rate;
                    if (k >= kernel) continue;
                    for (int64_t o = 0; o < out; ++o)
                      for (int64_t j = 0; j < in; ++j)
                        t[size_t(((phase * out + o) * taps + tap) * in + j)] = w[size_t((j * out + o) * kernel + k)];
                  }
                return t;
              }),
              vec(voc + "ups." + n + ".bias", out)};
    downs[i] = con(voc + "source_downs." + n, out, 2 * kBins, kDownKernel[i]);
    source_blocks[i] = block(voc + "source_resblocks." + n + ".", int(out), kSourceBlockKernel[i]);
    for (int j = 0; j < 3; ++j)
      blocks[3 * i + j] = block(voc + "resblocks." + std::to_string(3 * i + j) + ".", int(out), kBlockKernel[j]);
  }
  for (int i = 0; i < kFft; ++i) window.push_back(float(0.5 - 0.5 * std::cos(2 * kPi * i / kFft)));

  weight_buffers.push_back(device.allocate(weights.get()));
  for (const auto& [layout, held] : matrices) weight_buffers.push_back(device.allocate(held.get(), layout));
  for (const Buffer& b : weight_buffers) ggml_backend_buffer_set_usage(b.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::vector<uint8_t> converted;
  for (const auto& [t, values] : fill) {
    const auto f = values();
    if (t->type == GGML_TYPE_F32) {
      ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
      continue;
    }
    converted.resize(ggml_nbytes(t));
    ggml_get_type_traits(t->type)->from_float_ref(f.data(), converted.data(), ggml_nelements(t));
    ggml_backend_tensor_set(t, converted.data(), 0, converted.size());
  }
}

void Decoder::Impl::start() {
  c = run.begin();
  zero_inputs.clear();
  mask_inputs.clear();
}

void Decoder::Impl::compute(ggml_tensor* out) {
  ggml_set_output(out);
  ggml_build_forward_expand(run.graph(), out);
  run.allocate();
  for (ggml_tensor* z : zero_inputs)
    if (z->buffer) ggml_backend_tensor_memset(z, 0, 0, ggml_nbytes(z));
  std::vector<ggml_fp16_t> half;
  for (const auto& [t, values] : mask_inputs) {
    if (t->type == GGML_TYPE_F32) {
      ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
      continue;
    }
    half.resize(values.size());
    ggml_fp32_to_fp16_row(values.data(), half.data(), int64_t(values.size()));
    ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
  }
}

void Decoder::Impl::reach_positions(int needed) {
  if (needed <= reach) return;
  int wide = std::max(reach, 512);
  while (wide < needed) wide *= 2;
  const int count = 2 * wide - 1;
  // Row r is distance wide - 1 - r (query minus key), so a query's keys are consecutive rows.
  std::vector<float> waves(size_t(count) * kEnc);
  const float rate = float(-(std::log(10000.0) / double(kEnc)));
  for (int i = 0; i < kEnc / 2; ++i) {
    const float frequency = float(std::exp(double(float(2 * i) * rate)));
    for (int r = 0; r < count; ++r) {
      const float angle = float(wide - 1 - r) * frequency;
      waves[size_t(r) * kEnc + size_t(2 * i)] = float(std::sin(double(angle)));
      waves[size_t(r) * kEnc + size_t(2 * i + 1)] = float(std::cos(double(angle)));
    }
  }
  Context context(ggml_init({ggml_tensor_overhead() * kEncLayers, nullptr, true}));
  std::vector<ggml_tensor*> tables;
  for (int i = 0; i < kEncLayers; ++i) tables.push_back(ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, kEnc, count));
  Buffer buffer = device.allocate(context.get());
  start();
  ggml_tensor* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, kEnc, count);
  ggml_set_input(input);
  ggml_tensor* last = nullptr;
  for (int i = 0; i < kEncLayers; ++i)
    ggml_build_forward_expand(run.graph(), last = ggml_cpy(c, ggml_mul_mat(c, encoder[size_t(i)].position, input), tables[size_t(i)]));
  compute(last);
  ggml_backend_tensor_set(input, waves.data(), 0, ggml_nbytes(input));
  run.compute();
  positions = std::move(tables), position_context = std::move(context), position_buffer = std::move(buffer), reach = wide;
}

// Keeps keys or values (part 1 or 2 of qkv) in the row's cache, or in the graph when there is none. Returns the store.
ggml_tensor* Decoder::Impl::store(ggml_tensor* qkv, int part, ggml_tensor* cache, int64_t past) {
  const int64_t fresh = qkv->ne[1];
  ggml_tensor* from = ggml_view_2d(c, qkv, kKeys, fresh, qkv->nb[1], size_t(part) * kKeys * sizeof(float));
  if (!cache) return ggml_cpy(c, from, ggml_new_tensor_2d(c, GGML_TYPE_F16, kKeys, fresh));
  ggml_build_forward_expand(run.graph(), ggml_cpy(c, from, rows(cache, past, fresh)));
  return cache;
}

// A position sees every earlier chunk and all of its own. Null when the new positions are one chunk. Rows up to `padded`
// belong to no position.
ggml_tensor* Decoder::Impl::chunk_mask(int64_t past, int64_t fresh, int chunk, ggml_type type, int64_t padded) {
  const int64_t seen = past + fresh;
  if (past / chunk == (seen - 1) / chunk) return nullptr;
  const int64_t lines = std::max(fresh, padded);
  ggml_tensor* mask = ggml_new_tensor_2d(c, type, seen, lines);
  ggml_set_input(mask);
  std::vector<float> values(size_t(seen * lines), 0.0f);
  for (int64_t q = 0; q < fresh; ++q)
    for (int64_t k = ((past + q) / chunk + 1) * chunk; k < seen; ++k) values[size_t(q * seen + k)] = -INFINITY;
  mask_inputs.emplace_back(mask, std::move(values));
  return mask;
}

ggml_tensor* Decoder::Impl::conformer(ggml_tensor* x, size_t layer, FlowState* state, int64_t past, ggml_tensor* mask) {
  const EncoderLayer& w = encoder[layer];
  const int64_t fresh = x->ne[1], seen = past + fresh, distances = seen + fresh - 1;
  ggml_tensor* qkv = linear(norm(x, w.attention_norm, 1e-12f), w.qkv);
  ggml_tensor* keys = heads(store(qkv, 1, state ? state->encoder[layer].k : nullptr, past), seen);
  ggml_tensor* values = heads(store(qkv, 2, state ? state->encoder[layer].v : nullptr, past), seen);
  ggml_tensor* query = ggml_view_3d(c, qkv, kHead, kHeads, fresh, kHead * sizeof(float), qkv->nb[1], 0);
  const auto biased = [&](ggml_tensor* bias) { return ggml_cont(c, ggml_permute(c, ggml_add(c, query, bias), 0, 2, 1, 3)); };
  ggml_tensor* content = ggml_mul_mat(c, keys, biased(w.u));  // [keys, queries, heads]
  // Scores by distance; query q's keys start one row earlier than query q - 1's, which a narrower stride expresses.
  ggml_tensor* table = positions[layer];
  ggml_tensor* near = ggml_view_3d(c, table, kHead, distances, kHeads, table->nb[1], kHead * sizeof(float), size_t(reach - seen) * table->nb[1]);
  ggml_tensor* distance = ggml_mul_mat(c, near, biased(w.v));
  distance = ggml_view_3d(c, distance, seen, fresh, kHeads, size_t(distances - 1) * sizeof(float), distance->nb[2], size_t(fresh - 1) * sizeof(float));
  ggml_tensor* share = ggml_soft_max_ext(c, ggml_add(c, content, distance), mask, 1.0f / 8.0f, 0);
  ggml_tensor* mixed = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, values, 1, 0, 2, 3)), share);
  x = ggml_add(c, x, linear(ggml_cont_2d(c, ggml_permute(c, mixed, 0, 2, 1, 3), kEnc, fresh), w.out));
  return ggml_add(c, x, linear(ggml_silu(c, linear(norm(x, w.ff_norm, 1e-12f), w.ff1)), w.ff2));
}

std::vector<float> Decoder::Impl::flow(FlowState* state, const FlowInput& in) {
  const int64_t past = state ? state->past : 0, fresh = int64_t(in.tokens.size()), seen = past + fresh;
  const int64_t frames = 2 * (fresh - in.lookahead), advance = in.keep - past;
  if (state && (seen > state->capacity || in.keep < past || in.keep > seen - in.lookahead)) throw std::runtime_error("decoder state is too small");
  if (int64_t(in.noise.size()) != frames * kMel || in.prompt.size() != in.noise.size()) throw std::runtime_error("bad decoder input");
  reach_positions(int(2 * seen));

  start();
  ggml_tensor* tokens = ggml_new_tensor_2d(c, GGML_TYPE_F32, kEnc, fresh);
  ggml_tensor* noise = ggml_new_tensor_2d(c, GGML_TYPE_F32, kMel, frames);
  ggml_tensor* condition = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * kMel, frames);  // speaker | voice prompt
  for (ggml_tensor* t : {tokens, noise, condition}) ggml_set_input(t);
  const auto keep_tail = [&](ggml_tensor* x, int64_t first, ggml_tensor* tail) {
    if (state && advance > 0) ggml_build_forward_expand(run.graph(), ggml_cpy(c, rows(x, first, 2), tail));
  };

  // ---- encoder, token rate
  const auto scaled = [&](ggml_tensor* x, const Linear& l, const Norm& n) { return ggml_scale(c, norm(linear(x, l), n, 1e-5f), kScale); };
  ggml_tensor* x = scaled(tokens, embed, embed_norm);
  ggml_tensor* h;
  if (past > 0) {
    ggml_tensor* longer = ggml_concat(c, state->tails[0], x, 1);
    h = conv(ggml_leaky_relu(c, conv(longer, pre1, 4, 0, 3), 0.01f, false), pre2, 3, 0, 0);
    keep_tail(longer, advance, state->tails[0]);
  } else {
    h = conv(ggml_leaky_relu(c, conv(x, pre1, 4, 0, 3), 0.01f, false), pre2, 3, 2, 0);
    if (state && advance > 0) keep_tail(x, advance - 2, state->tails[0]);
  }
  x = ggml_add(c, h, x);
  ggml_tensor* mask = state ? chunk_mask(past, fresh, render::kTokenChunk, GGML_TYPE_F32) : nullptr;
  for (size_t i = 0; i < size_t(render::kEnc1Layers); ++i) x = conformer(x, i, state, past, mask);
  // ---- encoder, frame rate: every token twice
  x = ggml_concat(c, past > 0 ? state->tails[1] : zeros(kEnc, 2), x, 1);
  keep_tail(x, advance, state ? state->tails[1] : nullptr);
  x = ggml_reshape_3d(c, x, kEnc, 1, fresh + 2);
  x = ggml_reshape_2d(c, ggml_repeat_4d(c, x, kEnc, 2, fresh + 2, 1), kEnc, 2 * (fresh + 2));
  x = scaled(conv(x, up, 5, 0, 0), up_embed, up_norm);
  mask = state ? chunk_mask(2 * past, 2 * fresh, render::kMelChunk, GGML_TYPE_F32) : nullptr;
  for (size_t i = size_t(render::kEnc1Layers); i < size_t(kEncLayers); ++i) x = conformer(x, i, state, 2 * past, mask);
  ggml_tensor* mu = linear(norm(rows(x, 0, frames), after_norm, 1e-5f), project);

  // ---- estimator: two Euler steps
  // ggml's CPU attention computes 64 queries at a time and takes fewer one by one, so a short chunk is padded to 64.
  const int64_t asked = device.cpu() && frames >= 16 ? std::max<int64_t>(frames, 64) : frames;
  mask = state ? chunk_mask(2 * past, frames, render::kMelChunk, GGML_TYPE_F16, asked) : nullptr;
  ggml_tensor* mel = noise;
  for (int step = 0; step < kSteps; ++step) {
    int convolution = 0, layer = 0;
    const auto causal = [&](ggml_tensor* y, const Linear& l) {
      ggml_tensor* tail = state ? state->tails[size_t(2 + step * kConvs + convolution++)] : nullptr;
      y = ggml_concat(c, tail ? tail : zeros(y->ne[0], 2), y, 1);
      keep_tail(y, 2 * advance, tail);
      return conv(y, l, 3, 0, 0);
    };
    const auto activated = [&](ggml_tensor* y, const Norm& n) { return mish(c, norm(y, n, 1e-5f), device.cpu()); };
    const auto resnet = [&](ggml_tensor* y, const Resnet& r) {
      ggml_tensor* z = ggml_add(c, activated(causal(y, r.conv1), r.norm1), r.time[step]);
      return ggml_add(c, activated(causal(z, r.conv2), r.norm2), linear(y, r.shortcut));
    };
    const auto transformer = [&](ggml_tensor* y) {
      const Transformer& w = transformers[size_t(layer)];
      FlowState::KeyValue cache = state ? state->estimator[size_t(step * kEstLayers + layer)] : FlowState::KeyValue{};
      ++layer;
      ggml_tensor* qkv = linear(norm(y, w.norm1, 1e-5f), w.qkv);
      ggml_tensor* keys = heads(store(qkv, 1, cache.k, 2 * past), 2 * past + frames);
      ggml_tensor* values = heads(store(qkv, 2, cache.v, 2 * past), 2 * past + frames);
      ggml_tensor* query = ggml_permute(c, ggml_view_3d(c, qkv, kHead, kHeads, frames, kHead * sizeof(float), qkv->nb[1], 0), 0, 2, 1, 3);
      if (asked > frames) query = ggml_pad(c, query, 0, int(asked - frames), 0, 0);
      ggml_tensor* a = ggml_flash_attn_ext(c, query, keys, values, mask, 1.0f / 8.0f, 0, 0);
      y = ggml_add(c, y, linear(rows(ggml_reshape_2d(c, a, kKeys, asked), 0, frames), w.out));
      return ggml_add(c, y, linear(gelu(c, linear(norm(y, w.norm3, 1e-5f), w.ff1), device.cpu()), w.ff2));
    };
    ggml_tensor* y = ggml_concat(c, ggml_concat(c, mel, mu, 0), condition, 0);
    ggml_tensor* skip = nullptr;
    for (int s = 0; s < kStages; ++s) {
      if (s == kStages - 1) y = ggml_concat(c, y, skip, 0);
      y = resnet(y, resnets[size_t(s)]);
      for (int j = 0; j < render::kEstTfPerBlock; ++j) y = transformer(y);
      if (s == 0) skip = y, y = causal(y, est_down);
    }
    y = linear(activated(causal(causal(y, est_up), est_final), est_final_norm), est_project);
    mel = ggml_add(c, mel, ggml_scale(c, y, 0.5f));
  }
  compute(mel);

  std::vector<float> embedded(size_t(fresh) * kEnc), extra(size_t(frames) * 2 * kMel);
  for (int64_t t = 0; t < fresh; ++t) {
    const int32_t id = in.tokens[size_t(t)];
    if (id < 0 || id >= render::kVocab) throw std::runtime_error("speech token out of range");
    std::copy_n(token_embedding + int64_t(id) * kEnc, kEnc, embedded.begin() + t * kEnc);
  }
  for (int64_t f = 0; f < frames; ++f) {
    std::copy_n(in.speaker, kMel, extra.begin() + f * 2 * kMel);
    std::copy_n(in.prompt.begin() + f * kMel, kMel, extra.begin() + (f * 2 + 1) * kMel);
  }
  ggml_backend_tensor_set(tokens, embedded.data(), 0, ggml_nbytes(tokens));
  ggml_backend_tensor_set(noise, in.noise.data(), 0, ggml_nbytes(noise));
  ggml_backend_tensor_set(condition, extra.data(), 0, ggml_nbytes(condition));
  run.compute();
  std::vector<float> out(size_t(frames) * kMel);
  ggml_backend_tensor_get(mel, out.data(), 0, ggml_nbytes(mel));
  if (state) state->past = in.keep;
  return out;
}

std::vector<float> Decoder::Impl::pitch(const std::vector<float>& mel, int frames) {
  start();
  ggml_tensor* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, kMel, frames);
  ggml_set_input(input);
  ggml_tensor* x = input;
  for (const Linear& l : f0) x = ggml_elu(c, conv(x, l, 3, 1, 1));
  x = linear(x, f0_out);
  compute(x);
  ggml_backend_tensor_set(input, mel.data(), 0, ggml_nbytes(input));
  run.compute();
  std::vector<float> out(static_cast<size_t>(frames));
  ggml_backend_tensor_get(x, out.data(), 0, ggml_nbytes(x));
  for (float& f : out) f = std::fabs(f);
  return out;
}

// Harmonics of the pitch where a frame is voiced, noise elsewhere, mixed to one excitation signal.
std::vector<float> Decoder::Impl::source(const std::vector<float>& f0_hz, const std::vector<float>& cache, uint64_t seed) const {
  // The start phases are torch.rand of a CPU generator with this seed (Mersenne Twister).
  uint32_t state[624];
  state[0] = uint32_t(seed);
  for (uint32_t j = 1; j < 624; ++j) state[j] = 1812433253u * (state[j - 1] ^ (state[j - 1] >> 30)) + j;
  float phase[kHarmonics] = {};
  for (int k = 0; k < kHarmonics; ++k) {
    const uint32_t mixed = (state[k] & 0x80000000u) | (state[k + 1] & 0x7fffffffu);
    uint32_t y = state[k + 397] ^ (mixed >> 1) ^ ((mixed & 1u) ? 0x9908b0dfu : 0u);
    y ^= y >> 11, y ^= (y << 7) & 0x9d2c5680u, y ^= (y << 15) & 0xefc60000u, y ^= y >> 18;
    if (k > 0) phase[k] = float(-kPi) + float(y & 0xffffffu) * 0x1p-24f * float(float(kPi) - float(-kPi));
  }
  const size_t samples = f0_hz.size() * kFrame;
  std::vector<float> out(cache.begin(), cache.begin() + int64_t(std::min(cache.size(), samples)));
  out.resize(samples);
  double turns[kHarmonics] = {};
  for (size_t n = 0; n < samples; ++n) {
    const float hz = f0_hz[n / kFrame];
    const bool voiced = hz > 10.0f;
    for (int k = 0; k < kHarmonics; ++k) turns[k] += double(hz * float(k + 1) * (1.0f / 24000.0f));
    if (n < cache.size()) continue;
    float sum = source_b;
    for (int k = 0; k < kHarmonics; ++k) {
      // torch.randn on CUDA: each element is the first normal of its own Philox stream (Box-Muller).
      const auto bits = philox(seed, 0, uint64_t(k) * samples + n);
      const float u = float(bits[0]) * 0x1p-32f + 0x1p-33f, angle = float(bits[1]) * float(2 * kPi * 0x1p-32) + float(kPi * 0x1p-32);
      const float normal = std::sqrt(-2.0f * std::log(u)) * std::sin(angle);
      float v = normal * (voiced ? 0.003f : 0.1f / 3.0f);
      if (voiced) v += 0.1f * std::sin(float(2 * kPi * (turns[k] - std::floor(turns[k]))) + phase[k]);
      sum += source_w[size_t(k)] * v;
    }
    out[n] = std::tanh(sum);
  }
  return out;
}

struct Fourier {
  float cosine[kBins][kFft], sine[kBins][kFft];
  Fourier() {
    for (int m = 0; m < kBins; ++m)
      for (int k = 0; k < kFft; ++k) cosine[m][k] = float(std::cos(2 * kPi * m * k / kFft)), sine[m][k] = float(std::sin(2 * kPi * m * k / kFft));
  }
};
const Fourier kFourier;

// Real then imaginary parts of a centred short-time Fourier transform with reflected ends: [frames][18].
std::vector<float> Decoder::Impl::spectrum(const std::vector<float>& wave) const {
  const int64_t samples = int64_t(wave.size()), steps = samples / kHop + 1;
  std::vector<float> out(size_t(steps) * 2 * kBins);
  for (int64_t f = 0; f < steps; ++f) {
    float v[kFft];
    for (int k = 0; k < kFft; ++k) {
      int64_t at = std::abs(f * kHop + k - kFft / 2);
      if (at >= samples) at = 2 * (samples - 1) - at;
      v[k] = wave[size_t(at)] * window[size_t(k)];
    }
    float* to = out.data() + f * 2 * kBins;
    for (int m = 0; m < kBins; ++m)
      for (int k = 0; k < kFft; ++k) to[m] += v[k] * kFourier.cosine[m][k], to[kBins + m] -= v[k] * kFourier.sine[m][k];
  }
  return out;
}

ggml_tensor* Decoder::Impl::residual(ggml_tensor* x, const Residual& r, int kernel) {
  for (int j = 0; j < 3; ++j) {
    const int wide = kDilation[j] * (kernel - 1) / 2, narrow = (kernel - 1) / 2;
    ggml_tensor* y = conv(snake(c, x, r.alpha1[j], device.cpu()), r.conv1[j], kernel, wide, wide, kDilation[j]);
    x = ggml_add(c, x, conv(snake(c, y, r.alpha2[j], device.cpu()), r.conv2[j], kernel, narrow, narrow));
  }
  return x;
}

// Mel frames and the source's spectrum -> log magnitude and phase per 4 samples: [120 * frames + 1][18].
std::vector<float> Decoder::Impl::synthesis(const std::vector<float>& mel, int frames, const std::vector<float>& excitation) {
  constexpr int kSteps4 = kFrame / kHop;  // 120 steps of 4 samples per frame
  std::vector<float> out(size_t(frames * kSteps4 + 1) * 2 * kBins);
  for (int first = 0; first < frames; first += kVocoderWindow) {
    const int last = std::min(frames, first + kVocoderWindow);
    const int from = std::max(0, first - kVocoderContext), to = std::min(frames, last + kVocoderContext), count = to - from;
    start();
    ggml_tensor* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, kMel, count);
    ggml_tensor* source = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * kBins, count * kSteps4 + 1);
    ggml_set_input(input), ggml_set_input(source);
    ggml_tensor* x = conv(input, conv_pre, 7, 3, 3);
    for (int i = 0; i < 3; ++i) {
      const int taps = (kUpKernel[i] + kUp[i] - 1) / kUp[i];
      const int64_t steps = x->ne[1] * kUp[i];
      x = conv(ggml_leaky_relu(c, x, 0.1f, false), {ups[i].w, nullptr}, taps, taps - 1, taps - 1);
      x = ggml_reshape_2d(c, x, kUpWidth[i + 1], x->ne[1] * kUp[i]);
      x = ggml_add(c, rows(x, (kUpKernel[i] - kUp[i]) / 2, steps), ups[i].b);
      if (i == 2) x = ggml_concat(c, rows(x, 1, 1), x, 1);  // one reflected step in front
      x = ggml_add(c, x, residual(conv(source, downs[i], kDownKernel[i], kDownPad[i], kDownPad[i], 1, kDown[i]), source_blocks[i], kSourceBlockKernel[i]));
      ggml_tensor* sum = nullptr;
      for (int j = 0; j < 3; ++j) {
        ggml_tensor* y = residual(x, blocks[3 * i + j], kBlockKernel[j]);
        sum = sum ? ggml_add(c, sum, y) : y;
      }
      x = ggml_scale(c, sum, 1.0f / 3.0f);
    }
    x = conv(ggml_leaky_relu(c, x, 0.01f, false), conv_post, 7, 3, 3);
    compute(x);
    ggml_backend_tensor_set(input, mel.data() + int64_t(from) * kMel, 0, ggml_nbytes(input));
    ggml_backend_tensor_set(source, excitation.data() + int64_t(from) * kSteps4 * 2 * kBins, 0, ggml_nbytes(source));
    run.compute();
    const int64_t rows_kept = int64_t(last - first) * kSteps4 + (last == frames ? 1 : 0);
    ggml_backend_tensor_get(x, out.data() + int64_t(first) * kSteps4 * 2 * kBins, size_t(first - from) * kSteps4 * x->nb[1], size_t(rows_kept) * x->nb[1]);
  }
  return out;
}

namespace {

// Overlap-add of the inverse transforms, divided by the summed squared window.
std::vector<float> to_wave(const std::vector<float>& spectrum, const std::vector<float>& window) {
  const int64_t steps = int64_t(spectrum.size()) / (2 * kBins), samples = kHop * (steps - 1);
  std::vector<float> sum(size_t(samples + kFft)), weight(size_t(samples + kFft));
  for (int64_t f = 0; f < steps; ++f) {
    const float* from = spectrum.data() + f * 2 * kBins;
    float re[kBins], im[kBins];
    for (int m = 0; m < kBins; ++m) {
      const float size = std::min(std::exp(from[m]), 100.0f), phase = std::sin(from[kBins + m]);
      re[m] = size * std::cos(phase), im[m] = size * std::sin(phase);
    }
    for (int k = 0; k < kFft; ++k) {
      float v = 0;
      for (int m = 1; m < kBins - 1; ++m) v += re[m] * kFourier.cosine[m][k] - im[m] * kFourier.sine[m][k];
      v = (re[0] + (k & 1 ? -re[kBins - 1] : re[kBins - 1]) + 2 * v) / kFft;
      sum[size_t(f * kHop + k)] += v * window[size_t(k)];
      weight[size_t(f * kHop + k)] += window[size_t(k)] * window[size_t(k)];
    }
  }
  std::vector<float> out(static_cast<size_t>(samples));
  for (int64_t n = 0; n < samples; ++n) out[size_t(n)] = std::clamp(sum[size_t(n + kFft / 2)] / weight[size_t(n + kFft / 2)], -0.99f, 0.99f);
  return out;
}

float hamming(int n, int size) { return float(0.54 + 0.46 * std::cos(kPi * double(2 * n + 1 - size) / double(size - 1))); }

}  // namespace

std::vector<float> Decoder::vocode(VocoderState& state, const render::RenderGeometry& g, const float* new_mel, uint64_t seed) {
  const int frames = int(state.mel.size()) / kMel + g.new_frames;
  std::vector<float> mel = state.mel;
  mel.insert(mel.end(), new_mel, new_mel + size_t(g.new_frames) * kMel);
  const auto source = impl_->source(impl_->pitch(mel, frames), state.source, render::hift_seed(seed, g.committed_before));
  auto wave = to_wave(impl_->synthesis(mel, frames, impl_->spectrum(source)), impl_->window);
  const int samples = int(wave.size()), held = int(state.held.size());

  if (held == 0) {  // the start of the stream: 20 ms of silence, 20 ms of fade-in
    constexpr int fade = 480;
    for (int n = 0; n < std::min(fade, samples); ++n) wave[size_t(n)] = 0;
    for (int n = fade; n < std::min(2 * fade, samples); ++n) {
      const int i = n - fade;
      const float step = float(kPi) / float(fade - 1), x = i < fade / 2 ? float(kPi) - step * float(i) : step * float(fade - 1 - i);
      wave[size_t(n)] *= (std::cos(x) + 1.0f) / 2.0f;
    }
  } else {  // cross-fade with the end of the previous render
    const int overlap = std::min({kSourceCache, samples, held}), size = g.short_crossfade ? 2 * overlap : 2 * kSourceCache;
    for (int n = 0; n < overlap; ++n)
      wave[size_t(n)] = wave[size_t(n)] * hamming(n, size) + state.held[size_t(held - overlap + n)] * hamming(size / 2 + n, size);
  }
  const int emitted = g.finalize ? samples : g.tail_published ? samples - render::kTailFadeSamples : std::max(0, samples - kSourceCache);
  std::vector<float> out(wave.begin() + std::min(g.publish_skip, emitted), wave.begin() + emitted);
  if (g.publish_skip > 0) {  // the listener already heard the held end: move from it to the new render
    const int count = std::min({render::kTailFadeSamples, int(out.size()), held}), first = std::max(0, held - render::kTailFadeSamples);
    for (int i = 0; i < count; ++i) {
      const float t = float(i + 1) / float(count + 1);
      out[size_t(i)] = state.held[size_t(first + i)] * (1.0f - t) + out[size_t(i)] * t;
    }
  }
  if (!g.finalize) {
    const int keep = std::min(kSourceCache, samples), columns = std::min(render::kMelCacheFrames, frames);
    state.held.assign(wave.end() - keep, wave.end());
    state.source.assign(source.end() - keep, source.end());
    state.mel.assign(mel.end() - int64_t(columns) * kMel, mel.end());
  }
  return out;
}

Decoder::Decoder(const Device& device, const std::string& path, ggml_type estimator)
    : impl_(std::make_unique<Impl>(device, path, estimator)) {}
Decoder::~Decoder() = default;

std::vector<float> Decoder::flow(FlowState* state, const FlowInput& input) { return impl_->flow(state, input); }

std::vector<float> Decoder::speaker(const std::vector<float>& embedding) const {
  if (embedding.size() != size_t(render::kSpkDim)) throw std::runtime_error("bad speaker embedding");
  float length = 0;
  for (float v : embedding) length += v * v;
  length = std::max(std::sqrt(length), 1e-12f);
  std::vector<float> out(impl_->speaker_b, impl_->speaker_b + kMel);
  for (int n = 0; n < kMel; ++n)
    for (int k = 0; k < render::kSpkDim; ++k) out[size_t(n)] += embedding[size_t(k)] / length * impl_->speaker_w[n * render::kSpkDim + k];
  return out;
}

FlowState Decoder::make_state(int tokens) const {
  FlowState s;
  s.capacity = tokens;
  s.context.reset(ggml_init({ggml_tensor_overhead() * size_t(2 * (kEncLayers + kSteps * kEstLayers) + 2 + kSteps * kConvs), nullptr, true}));
  const auto pair = [&](int positions) {
    return FlowState::KeyValue{ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F16, kKeys, positions),
                               ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F16, kKeys, positions)};
  };
  for (int i = 0; i < kEncLayers; ++i) s.encoder.push_back(pair(i < render::kEnc1Layers ? tokens : 2 * tokens));
  for (int i = 0; i < kSteps * kEstLayers; ++i) s.estimator.push_back(pair(2 * tokens));
  for (int i = 0; i < 2; ++i) s.tails.push_back(ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F32, kEnc, 2));
  for (int i = 0; i < kSteps * kConvs; ++i) {
    // In the order flow() meets them: two per residual block, one after the first stage, two at the end.
    const int n = i % kConvs, width = n == 0 ? render::kEstIn : n == 2 * (kStages - 1) + 1 ? 2 * kEst : kEst;
    s.tails.push_back(ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F32, width, 2));
  }
  s.buffer = impl_->device.allocate(s.context.get());
  for (ggml_tensor* t : s.tails) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
  return s;
}

void Decoder::copy_prefix(const FlowState& from, FlowState& to) const {
  std::vector<uint8_t> bytes;
  const auto copy = [&](const ggml_tensor* a, ggml_tensor* b, int64_t count) {
    bytes.resize(size_t(count) * a->nb[1]);
    ggml_backend_tensor_get(a, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_set(b, bytes.data(), 0, bytes.size());
  };
  for (size_t i = 0; i < from.encoder.size(); ++i) {
    const int64_t count = (int(i) < render::kEnc1Layers ? 1 : 2) * from.past;
    copy(from.encoder[i].k, to.encoder[i].k, count), copy(from.encoder[i].v, to.encoder[i].v, count);
  }
  for (size_t i = 0; i < from.estimator.size(); ++i)
    copy(from.estimator[i].k, to.estimator[i].k, 2 * from.past), copy(from.estimator[i].v, to.estimator[i].v, 2 * from.past);
  for (size_t i = 0; i < from.tails.size(); ++i) copy(from.tails[i], to.tails[i], 2);
  to.past = from.past;
}

}  // namespace kt2n::gg
