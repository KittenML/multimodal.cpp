// ACE-Step 1.5 turbo text to music: conditioning, the flow transformer, its turbo sampler and the Oobleck VAE decoder.
// Written here from the publisher's reference code; the planner is in ace_step_lm.cc.
#include "ace_step_internal.h"

#include "qwen3_vl_text.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <optional>
#include <random>

#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

namespace vc::media {
namespace {

using ace::attend, ace::attention_weights, ace::by_head, ace::get, ace::graph, ace::input, ace::kHead, ace::layer_weights,
    ace::mlp, ace::mlp_weights, ace::norm, ace::output, ace::query_heads, ace::rotary_table, ace::set, ace::split_heads;
using ace::Attention, ace::Layer, ace::Runner;
using dit::Context, dit::Weights, dit::context;

constexpr int kWidth = 2048, kTextWidth = 1024, kLatent = 64, kPerFrame = 1920, kRate = 48000;
constexpr int kDitLayers = 24, kLyricLayers = 8, kTimbreLayers = 4, kDetokenizerLayers = 2, kTextLayers = 28;
constexpr int kWindow = 128, kTimbreFrames = 750, kGroup = 5, kEos = 151643;
constexpr float kNever = -std::numeric_limits<float>::infinity();
constexpr int kBlockStrides[] = {10, 6, 4, 4, 2}, kDilations[] = {1, 3, 9};
// The VAE decodes this many latent frames at a time, with `kOverlap` more on each side, which covers its receptive
// field (about 9 frames a side).
constexpr int kChunk = 256, kOverlap = 16;

struct Linear {
  ggml_tensor* weight;
  ggml_tensor* bias;
};

Linear linear_weights(Weights& w, const std::string& p, bool bias = true) {
  return {w.at(p + ".weight"), bias ? w.at(p + ".bias") : nullptr};
}

ggml_tensor* apply(ggml_context* c, const Linear& l, ggml_tensor* x) {
  auto* out = ggml_mul_mat(c, l.weight, x);
  return l.bias ? ggml_add(c, out, l.bias) : out;
}

struct DitLayer {
  ggml_tensor *norm, *cross_norm, *mlp_norm, *table;
  Attention self, cross;
  ace::Mlp mlp;
};

struct Turbo {
  std::vector<DitLayer> layers;
  Linear condition, in, out, time1, time2, time6, time1_r, time2_r, time6_r;
  ggml_tensor *norm_out, *table;
  Linear projector, lyric_in, timbre_in, detok_in, detok_out, fsq;
  std::vector<Layer> lyric, timbre, detok;
  ggml_tensor *lyric_norm, *timbre_norm, *detok_norm, *detok_tokens;
};

struct Vae {
  struct Unit {
    ggml_tensor *alpha1, *beta1, *alpha2, *beta2;
    Linear conv1, conv2;
  };
  struct Block {
    ggml_tensor *alpha, *beta;
    Linear up;
    Unit units[3];
  };
  Linear in, out;
  Block blocks[5];
  ggml_tensor *alpha, *beta;
};

struct Text {
  ggml_tensor* embedding;
  std::vector<Qwen3VLTextWeights> layers;
  ggml_tensor* norm;
};

size_t file_bytes(const std::filesystem::path& file) {
  size_t total = 0;
  for (const auto& [name, record] : read_gguf_records(file)) total += record.bytes;
  return total;
}

// [keys, queries] of the sliding window: each token sees those at most kWindow away.
std::vector<float> window_mask(int tokens) {
  std::vector<float> mask(size_t(tokens) * tokens, kNever);
  for (int q = 0; q < tokens; ++q)
    for (int k = std::max(0, q - kWindow); k <= std::min(tokens - 1, q + kWindow); ++k) mask[size_t(q) * tokens + k] = 0;
  return mask;
}

// The publisher's pre-norm Qwen3 layer without a causal mask. x: [width, tokens, batch]. K and V are cast to `kv`.
ggml_tensor* encoder_layer(ggml_context* c, const Layer& layer, ggml_tensor* x, ggml_tensor* cosine, ggml_tensor* sine,
                           ggml_tensor* mask, ggml_type kv) {
  auto* h = norm(c, x, layer.norm1);
  auto* q = by_head(c, query_heads(c, layer.self.q, layer.self.norm_q, h, cosine, sine));
  auto* k = by_head(c, query_heads(c, layer.self.k, layer.self.norm_k, h, cosine, sine), kv);
  auto* v = by_head(c, split_heads(c, ggml_mul_mat(c, layer.self.v, h)), kv);
  x = ggml_add(c, x, ggml_mul_mat(c, layer.self.out, attend(c, q, k, v, mask)));
  return ggml_add(c, x, mlp(c, layer.mlp, norm(c, x, layer.norm2)));
}

// Snake: x + beta * sin^2(alpha x), with the stored alpha = exp(alpha) and beta = 1 / exp(beta).
ggml_tensor* snake(ggml_context* c, ggml_tensor* x, ggml_tensor* alpha, ggml_tensor* beta) {
  return ggml_add(c, ggml_mul(c, ggml_sqr(c, ggml_sin(c, ggml_mul(c, x, alpha))), beta), x);
}

// A dilated convolution that keeps the length, as one matrix product a kernel position. x: [in, length]; the weight's
// rows are position 0's output channels, then position 1's.
ggml_tensor* conv(ggml_context* c, const Linear& l, ggml_tensor* x, int kernel, int dilation, int channels) {
  const int pad = dilation * (kernel - 1) / 2;
  auto* padded = pad ? ggml_pad_ext(c, x, 0, 0, pad, pad, 0, 0, 0, 0) : x;
  ggml_tensor* sum = nullptr;
  for (int k = 0; k < kernel; ++k) {
    auto* weight = ggml_view_2d(c, l.weight, l.weight->ne[0], channels, l.weight->nb[1], size_t(k) * channels * l.weight->nb[1]);
    auto* shifted = ggml_view_2d(c, padded, x->ne[0], x->ne[1], padded->nb[1], size_t(k) * dilation * padded->nb[1]);
    auto* term = ggml_mul_mat(c, weight, shifted);
    sum = sum ? ggml_add(c, sum, term) : term;
  }
  return l.bias ? ggml_add(c, sum, l.bias) : sum;
}

// ConvTranspose1d with kernel 2 * stride and padding stride / 2: each output step takes two input steps, so it is two
// matrix products whose `stride` groups of rows interleave into the output.
ggml_tensor* upsample(ggml_context* c, const Linear& l, ggml_tensor* x, int stride, int channels) {
  const int64_t length = x->ne[1], rows = int64_t(stride) * channels;
  auto* padded = ggml_pad_ext(c, x, 0, 0, 1, 1, 0, 0, 0, 0);
  const auto half = [&](int i) {
    auto* weight = ggml_view_2d(c, l.weight, l.weight->ne[0], rows, l.weight->nb[1], size_t(i) * rows * l.weight->nb[1]);
    auto* shifted = ggml_view_2d(c, padded, x->ne[0], length + 1, padded->nb[1], size_t(1 - i) * padded->nb[1]);
    return ggml_mul_mat(c, weight, shifted);
  };
  auto* both = ggml_add(c, half(0), half(1));
  auto* steps = ggml_reshape_2d(c, both, channels, stride * (length + 1));
  auto* kept = ggml_view_2d(c, steps, channels, stride * length, steps->nb[1], size_t(stride / 2) * steps->nb[1]);
  return ggml_add(c, ggml_cont(c, kept), l.bias);
}

// The flow's timestep features: cos then sin of 1000 t at 128 frequencies.
std::vector<float> time_features(float t) {
  std::vector<float> features(256);
  for (int i = 0; i < 128; ++i) {
    const float angle = t * 1000.0f * std::exp(-std::log(10000.0f) * float(i) / 128.0f);
    features[size_t(i)] = std::cos(angle);
    features[size_t(128 + i)] = std::sin(angle);
  }
  return features;
}

// The publisher's Differential Correction in Wavelet domain for the Haar wavelet along time: the low band of
// x - denoised is added back `low` times and the high band `high` times. An odd length pads one zero frame.
void correct(std::vector<float>& x, const std::vector<float>& denoised, int frames, float low, float high) {
  for (int t = 0; t < frames; t += 2)
    for (int ch = 0; ch < kLatent; ++ch) {
      const size_t first = size_t(t) * kLatent + ch, second = first + kLatent;
      const bool pair = t + 1 < frames;
      const float d0 = x[first] - denoised[first], d1 = pair ? x[second] - denoised[second] : 0.0f;
      const float sum = low * (d0 + d1) / 2, difference = high * (d0 - d1) / 2;
      x[first] += sum + difference;
      if (pair) x[second] += sum - difference;
    }
}

float rms_norm_of(const std::vector<float>& values) {
  double sum = 0;
  for (float v : values) sum += double(v) * v;
  return float(std::sqrt(sum));
}

// What a stage may still take: the device's free memory, and on an iPhone no more than iOS still lets the app use
// before it stops it. Metal and the CPU report the whole phone's memory there, far above that limit.
size_t free_memory(ggml_backend* backend) {
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
  free = std::min<size_t>(free, os_proc_available_memory());
#endif
  return free;
}

}  // namespace

struct AceStep::Impl {
  std::filesystem::path turbo_file, text_file, vae_file;
  ggml_backend* backend;
  Runner runner;
  ggml_type kv_type;
  ace::Planner planner;
  QwenImageTokenizer tokenizer;
  std::optional<Weights> turbo_weights, text_weights, vae_weights;
  Turbo dit;
  Text encoder;
  Vae vae;
  size_t planner_bytes, turbo_bytes, text_bytes, vae_bytes;
  bool planner_loaded = false;

  Impl(const std::filesystem::path& transformer, const std::filesystem::path& lm, const std::filesystem::path& text_encoder,
       const std::filesystem::path& vae_path, ggml_backend* backend)
      : turbo_file(transformer), text_file(text_encoder), vae_file(vae_path), backend(backend), runner(backend),
        kv_type(ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU ? GGML_TYPE_F32
                                                                                                       : GGML_TYPE_F16),
        planner(lm, backend), tokenizer(text_encoder), planner_bytes(planner.bytes()), turbo_bytes(file_bytes(transformer)),
        text_bytes(file_bytes(text_encoder)), vae_bytes(file_bytes(vae_path)) {
    // Everything that fits stays loaded, so that the first request pays no loading.
    if (turbo_bytes + planner_bytes + text_bytes + vae_bytes + (size_t(4) << 30) <= free_memory(backend)) {
      load_text();
      load_planner();
      load_turbo();
      load_vae();
    }
  }

  enum class Stage { planner, text, turbo, vae };

  // Frees every other stage's weights.
  void keep_only(Stage stage) {
    runner.release();
    if (stage != Stage::planner && planner_loaded) planner.release(), planner_loaded = false;
    if (stage != Stage::text) text_weights.reset();
    if (stage != Stage::turbo) turbo_weights.reset();
    if (stage != Stage::vae) vae_weights.reset();
  }

  // Runs one stage. When the device cannot hold it beside the other stages' weights, they are freed and it runs again.
  template <class Work>
  auto run(Stage stage, size_t bytes, bool loaded, const Work& work) {
    const size_t workspace = size_t(stage == Stage::vae ? 3 : 2) << 30;
    if (!loaded && free_memory(backend) < bytes + workspace) keep_only(stage);
    try {
      return work();
    } catch (const std::runtime_error& error) {
      const std::string_view what = error.what();
      if (what.find("fit") == std::string_view::npos) throw;
      std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"ace-step\",\"detail\":\"freeing other stages: %s\"}\n",
                   error.what());
      keep_only(stage);
      return work();
    }
  }

  void load_planner() {
    planner.load();
    planner_loaded = true;
  }

  void load_text() {
    if (text_weights) return;
    auto& w = text_weights.emplace(text_file, backend);
    encoder.embedding = w.at("embed_tokens.weight");
    encoder.layers.clear();
    for (int i = 0; i < kTextLayers; ++i) {
      const auto p = "layers." + std::to_string(i) + ".";
      const auto layer = layer_weights(w, p);
      encoder.layers.push_back({layer.norm1, layer.self.q, layer.self.k, layer.self.v, layer.self.norm_q, layer.self.norm_k,
                                layer.self.out, layer.norm2, layer.mlp.gate, layer.mlp.up, layer.mlp.down});
    }
    encoder.norm = w.at("norm.weight");
    w.load();
  }

  void load_turbo() {
    if (turbo_weights) return;
    auto& w = turbo_weights.emplace(turbo_file, backend);
    dit.layers.clear();
    for (int i = 0; i < kDitLayers; ++i) {
      const auto p = "decoder.layers." + std::to_string(i) + ".";
      dit.layers.push_back({w.at(p + "self_attn_norm.weight"), w.at(p + "cross_attn_norm.weight"), w.at(p + "mlp_norm.weight"),
                            w.at(p + "scale_shift_table"), attention_weights(w, p + "self_attn."),
                            attention_weights(w, p + "cross_attn."), mlp_weights(w, p + "mlp.")});
    }
    dit.condition = linear_weights(w, "decoder.condition_embedder");
    dit.in = linear_weights(w, "decoder.proj_in");
    dit.out = linear_weights(w, "decoder.proj_out");
    dit.time1 = linear_weights(w, "decoder.time_embed.linear_1");
    dit.time2 = linear_weights(w, "decoder.time_embed.linear_2");
    dit.time6 = linear_weights(w, "decoder.time_embed.time_proj");
    dit.time1_r = linear_weights(w, "decoder.time_embed_r.linear_1");
    dit.time2_r = linear_weights(w, "decoder.time_embed_r.linear_2");
    dit.time6_r = linear_weights(w, "decoder.time_embed_r.time_proj");
    dit.norm_out = w.at("decoder.norm_out.weight");
    dit.table = w.at("decoder.scale_shift_table");
    dit.projector = linear_weights(w, "encoder.text_projector", false);
    const auto stack = [&](const std::string& p, int count) {
      std::vector<Layer> layers;
      for (int i = 0; i < count; ++i) layers.push_back(layer_weights(w, p + "layers." + std::to_string(i) + "."));
      return layers;
    };
    dit.lyric_in = linear_weights(w, "encoder.lyric_encoder.embed_tokens");
    dit.lyric = stack("encoder.lyric_encoder.", kLyricLayers);
    dit.lyric_norm = w.at("encoder.lyric_encoder.norm.weight");
    dit.timbre_in = linear_weights(w, "encoder.timbre_encoder.embed_tokens");
    dit.timbre = stack("encoder.timbre_encoder.", kTimbreLayers);
    dit.timbre_norm = w.at("encoder.timbre_encoder.norm.weight");
    dit.fsq = linear_weights(w, "tokenizer.quantizer.project_out");
    dit.detok_in = linear_weights(w, "detokenizer.embed_tokens");
    dit.detok_tokens = w.at("detokenizer.special_tokens");
    dit.detok = stack("detokenizer.", kDetokenizerLayers);
    dit.detok_norm = w.at("detokenizer.norm.weight");
    dit.detok_out = linear_weights(w, "detokenizer.proj_out");
    w.load();
  }

  void load_vae() {
    if (vae_weights) return;
    auto& w = vae_weights.emplace(vae_file, backend);
    vae.in = linear_weights(w, "decoder.conv1");
    for (int i = 0; i < 5; ++i) {
      const auto p = "decoder.block." + std::to_string(i) + ".";
      auto& block = vae.blocks[i];
      block.alpha = w.at(p + "snake1.alpha"), block.beta = w.at(p + "snake1.beta");
      block.up = linear_weights(w, p + "conv_t1");
      for (int u = 0; u < 3; ++u) {
        const auto r = p + "res_unit" + std::to_string(u + 1) + ".";
        block.units[u] = {w.at(r + "snake1.alpha"), w.at(r + "snake1.beta"), w.at(r + "snake2.alpha"), w.at(r + "snake2.beta"),
                          linear_weights(w, r + "conv1"), linear_weights(w, r + "conv2")};
      }
    }
    vae.alpha = w.at("decoder.snake1.alpha"), vae.beta = w.at("decoder.snake1.beta");
    vae.out = linear_weights(w, "decoder.conv2", false);
    w.load();
  }

  std::vector<int32_t> prompt_ids(const std::string& text, size_t longest) const {
    auto ids = tokenizer.tokenize(text);
    // The publisher's tokenizer ends every prompt with <|endoftext|>, within the length limit.
    if (ids.size() > longest - 1) ids.resize(longest - 1);
    ids.push_back(kEos);
    return ids;
  }

  // The text encoder's states of the caption prompt and its embeddings of the lyric tokens, both [1024, tokens].
  std::pair<std::vector<float>, std::vector<float>> encode_text(const std::vector<int32_t>& caption,
                                                                const std::vector<int32_t>& lyrics) {
    load_text();
    const int tokens = int(caption.size());
    auto owned = context(4096);
    auto* c = owned.get();
    auto* ids = input(c, GGML_TYPE_I32, tokens);
    auto* lyric_ids = input(c, GGML_TYPE_I32, int64_t(lyrics.size()));
    auto* cosine = input(c, GGML_TYPE_F32, kHead / 2, 1, tokens);
    auto* sine = input(c, GGML_TYPE_F32, kHead / 2, 1, tokens);
    auto* mask = input(c, GGML_TYPE_F32, tokens, tokens);
    const auto rows = [&](ggml_tensor* at) {
      auto* out = ggml_get_rows(c, encoder.embedding, at);
      return out->type == GGML_TYPE_F32 ? out : ggml_cast(c, out, GGML_TYPE_F32);
    };
    auto* x = rows(ids);
    for (const auto& layer : encoder.layers) x = qwen3_vl_text_layer(c, x, cosine, sine, mask, layer);
    auto* built = graph(c);
    auto* states = output(built, norm(c, x, encoder.norm));
    auto* embedded = output(built, rows(lyric_ids));
    runner.allocate(built);
    set(ids, caption);
    set(lyric_ids, lyrics);
    std::vector<float> cos_values, sin_values;
    rotary_table(tokens, 0, cos_values, sin_values);
    set(cosine, cos_values);
    set(sine, sin_values);
    std::vector<float> causal(size_t(tokens) * tokens, 0.0f);
    for (int q = 0; q < tokens; ++q)
      for (int k = q + 1; k < tokens; ++k) causal[size_t(q) * tokens + k] = kNever;
    set(mask, causal);
    runner.compute(built);
    return {get(states), get(embedded)};
  }

  // 5 Hz audio codes to the 25 Hz latents the transformer is conditioned on, [64, 5 * codes].
  std::vector<float> detokenize(const std::vector<int>& codes) {
    load_turbo();
    const int count = int(codes.size());
    // Finite scalar quantization with levels 8 8 8 5 5 5: each of a code's digits spread evenly over -1..1.
    std::vector<float> digits;
    for (int code : codes) {
      if (code < 0 || code >= 64000) throw std::invalid_argument("audio codes are 0 to 63999");
      for (int level : {8, 8, 8, 5, 5, 5}) {
        digits.push_back(2.0f * float(code % level) / float(level - 1) - 1.0f);
        code /= level;
      }
    }
    auto owned = context(1024);
    auto* c = owned.get();
    auto* quantized = input(c, GGML_TYPE_F32, 6, count);
    auto* cosine = input(c, GGML_TYPE_F32, kHead / 2, 1, kGroup);
    auto* sine = input(c, GGML_TYPE_F32, kHead / 2, 1, kGroup);
    // Each code becomes five frames that attend only to each other: the codes are the batch.
    auto* x = apply(c, dit.detok_in, apply(c, dit.fsq, quantized));
    x = ggml_reshape_3d(c, x, kWidth, 1, count);
    auto* shape = ggml_new_tensor_3d(c, GGML_TYPE_F32, kWidth, kGroup, count);
    x = ggml_add(c, ggml_repeat(c, x, shape), dit.detok_tokens);
    for (const auto& layer : dit.detok) x = encoder_layer(c, layer, x, cosine, sine, nullptr, kv_type);
    x = apply(c, dit.detok_out, norm(c, x, dit.detok_norm));
    auto* built = graph(c);
    auto* out = output(built, x);
    runner.allocate(built);
    set(quantized, digits);
    std::vector<float> cos_values, sin_values;
    rotary_table(kGroup, 0, cos_values, sin_values);
    set(cosine, cos_values);
    set(sine, sin_values);
    runner.compute(built);
    return get(out);
  }

  // Each layer's cross-attention keys and values, which no step changes.
  struct Condition {
    Context tensors{nullptr, &ggml_free};
    dit::Buffer buffer{nullptr, &ggml_backend_buffer_free};
    std::vector<ggml_tensor*> keys, values;
  };

  Condition condition(const std::vector<float>& text_states, const std::vector<float>& lyric_embeddings,
                      const float* timbre_latent) {
    load_turbo();
    const int text = int(text_states.size() / kTextWidth), lyrics = int(lyric_embeddings.size() / kTextWidth);
    const int total = lyrics + 1 + text;
    Condition result;
    result.tensors = context(2 * kDitLayers);
    for (int i = 0; i < kDitLayers; ++i)
      for (auto* list : {&result.keys, &result.values})
        list->push_back(ggml_new_tensor_3d(result.tensors.get(), kv_type, kHead, total, 8));
    result.buffer.reset(ggml_backend_alloc_ctx_tensors(result.tensors.get(), backend));
    if (!result.buffer) throw std::runtime_error("ACE-Step conditioning does not fit on the device");

    auto owned = context(4096);
    auto* c = owned.get();
    auto* states = input(c, GGML_TYPE_F32, kTextWidth, text);
    auto* embedded = input(c, GGML_TYPE_F32, kTextWidth, lyrics);
    auto* timbre = input(c, GGML_TYPE_F32, kLatent, kTimbreFrames);
    auto* cosine = input(c, GGML_TYPE_F32, kHead / 2, 1, std::max(lyrics, kTimbreFrames));
    auto* sine = input(c, GGML_TYPE_F32, kHead / 2, 1, std::max(lyrics, kTimbreFrames));
    auto* lyric_window = input(c, GGML_TYPE_F16, lyrics, lyrics);
    auto* timbre_window = input(c, GGML_TYPE_F16, kTimbreFrames, kTimbreFrames);
    const auto encode = [&](const std::vector<Layer>& layers, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* mask) {
      const auto tokens = x->ne[1];
      auto* cos_part = ggml_view_3d(c, cosine, kHead / 2, 1, tokens, cosine->nb[1], cosine->nb[2], 0);
      auto* sin_part = ggml_view_3d(c, sine, kHead / 2, 1, tokens, sine->nb[1], sine->nb[2], 0);
      for (size_t i = 0; i < layers.size(); ++i)  // even layers see a window, odd ones everything
        x = encoder_layer(c, layers[i], x, cos_part, sin_part, i % 2 ? nullptr : mask, kv_type);
      return norm(c, x, weight);
    };
    auto* lyric = encode(dit.lyric, apply(c, dit.lyric_in, embedded), dit.lyric_norm, lyric_window);
    auto* voice = encode(dit.timbre, apply(c, dit.timbre_in, timbre), dit.timbre_norm, timbre_window);
    auto* first = ggml_view_2d(c, voice, kWidth, 1, voice->nb[1], 0);
    auto* all = ggml_concat(c, ggml_concat(c, lyric, ggml_cont(c, first), 1), apply(c, dit.projector, states), 1);
    auto* embedded_all = apply(c, dit.condition, all);
    auto* built = graph(c);
    for (int i = 0; i < kDitLayers; ++i) {
      const auto& layer = dit.layers[size_t(i)];
      auto* k = by_head(c, query_heads(c, layer.cross.k, layer.cross.norm_k, embedded_all, nullptr, nullptr), kv_type);
      auto* v = by_head(c, split_heads(c, ggml_mul_mat(c, layer.cross.v, embedded_all)), kv_type);
      ggml_build_forward_expand(built, ggml_cpy(c, k, result.keys[size_t(i)]));
      ggml_build_forward_expand(built, ggml_cpy(c, v, result.values[size_t(i)]));
    }
    runner.allocate(built);
    set(states, text_states);
    set(embedded, lyric_embeddings);
    ggml_backend_tensor_set(timbre, timbre_latent, 0, ggml_nbytes(timbre));
    std::vector<float> cos_values, sin_values;
    rotary_table(std::max(lyrics, kTimbreFrames), 0, cos_values, sin_values);
    set(cosine, cos_values);
    set(sine, sin_values);
    ace::set_mask(lyric_window, window_mask(lyrics));
    ace::set_mask(timbre_window, window_mask(kTimbreFrames));
    runner.compute(built);
    return result;
  }

  ggml_tensor* transformer(ggml_context* c, const Condition& cond, ggml_tensor* x, ggml_tensor* t, ggml_tensor* r,
                           ggml_tensor* cosine, ggml_tensor* sine, ggml_tensor* window) {
    const auto embed = [&](const Linear& a, const Linear& b, const Linear& six, ggml_tensor* features) {
      auto* temb = apply(c, b, ggml_silu(c, apply(c, a, features)));
      return std::pair{temb, apply(c, six, ggml_silu(c, temb))};
    };
    auto [temb_t, proj_t] = embed(dit.time1, dit.time2, dit.time6, t);
    auto [temb_r, proj_r] = embed(dit.time1_r, dit.time2_r, dit.time6_r, r);
    auto* temb = ggml_add(c, temb_t, temb_r);
    auto* proj = ggml_reshape_2d(c, ggml_add(c, proj_t, proj_r), kWidth, 6);
    auto* h = apply(c, dit.in, x);
    for (int i = 0; i < kDitLayers; ++i) {
      const auto& layer = dit.layers[size_t(i)];
      auto* mods = ggml_add(c, layer.table, proj);
      const auto part = [&](int m) { return ggml_view_1d(c, mods, kWidth, size_t(m) * mods->nb[1]); };
      const auto modulated = [&](ggml_tensor* weight, int shift) {
        auto* n = norm(c, h, weight);
        return ggml_add(c, ggml_add(c, n, ggml_mul(c, n, part(shift + 1))), part(shift));
      };
      auto* n = modulated(layer.norm, 0);
      auto* q = by_head(c, query_heads(c, layer.self.q, layer.self.norm_q, n, cosine, sine));
      auto* k = by_head(c, query_heads(c, layer.self.k, layer.self.norm_k, n, cosine, sine), kv_type);
      auto* v = by_head(c, split_heads(c, ggml_mul_mat(c, layer.self.v, n)), kv_type);
      auto* self = ggml_mul_mat(c, layer.self.out, attend(c, q, k, v, i % 2 ? nullptr : window));
      h = ggml_add(c, h, ggml_mul(c, self, part(2)));
      auto* cq = by_head(c, query_heads(c, layer.cross.q, layer.cross.norm_q, norm(c, h, layer.cross_norm), nullptr, nullptr));
      h = ggml_add(c, h, ggml_mul_mat(c, layer.cross.out, attend(c, cq, cond.keys[size_t(i)], cond.values[size_t(i)], nullptr)));
      h = ggml_add(c, h, ggml_mul(c, mlp(c, layer.mlp, modulated(layer.mlp_norm, 3)), part(5)));
    }
    auto* final_mods = ggml_add(c, dit.table, temb);
    auto* shift = ggml_view_1d(c, final_mods, kWidth, 0);
    auto* scale = ggml_view_1d(c, final_mods, kWidth, final_mods->nb[1]);
    auto* n = norm(c, h, dit.norm_out);
    return apply(c, dit.out, ggml_add(c, ggml_add(c, n, ggml_mul(c, n, scale)), shift));
  }

  // The publisher's turbo sampler. context: [128, frames], the source latents and the chunk mask.
  std::vector<float> sample(const AceStepRequest& request, const Condition& cond, const std::vector<float>& context_latents,
                            const std::function<void()>& cancel, const std::function<void(int, int)>& progress) {
    const int frames = int(context_latents.size() / (2 * kLatent)), patches = (frames + 1) / 2;
    std::vector<float> schedule = request.timesteps;
    if (!schedule.empty()) {
      static constexpr float trained[] = {1.0f, 21.f / 22, 14.f / 15, 0.9f, 0.875f, 6.f / 7, 5.f / 6, 10.f / 13, 0.75f,
                                          2.f / 3, 9.f / 14, 0.625f, 6.f / 11, 0.5f, 0.4f, 0.375f, 0.3f, 0.25f, 2.f / 9, 0.125f};
      while (!schedule.empty() && schedule.back() == 0) schedule.pop_back();
      if (schedule.size() > 20) schedule.resize(20);
      for (float& t : schedule)
        t = *std::min_element(std::begin(trained), std::end(trained),
                              [&](float a, float b) { return std::abs(a - t) < std::abs(b - t); });
    }
    if (schedule.empty()) {
      const int count = std::clamp(request.steps, 1, 20);
      for (int i = 0; i < count; ++i) {
        const float t = 1.0f - float(i) / float(count);
        schedule.push_back(request.shift * t / (1.0f + (request.shift - 1.0f) * t));
      }
    }

    auto owned = context(8192);
    auto* c = owned.get();
    auto* latent = input(c, GGML_TYPE_F32, kLatent, 2 * patches);
    auto* source = input(c, GGML_TYPE_F32, 2 * kLatent, 2 * patches);
    auto* t_features = input(c, GGML_TYPE_F32, 256);
    auto* r_features = input(c, GGML_TYPE_F32, 256);
    auto* cosine = input(c, GGML_TYPE_F32, kHead / 2, 1, patches);
    auto* sine = input(c, GGML_TYPE_F32, kHead / 2, 1, patches);
    auto* window = input(c, GGML_TYPE_F16, patches, patches);
    // A patch is two frames; the source latents and mask come before the noisy latent in each frame.
    auto* joined = ggml_concat(c, source, latent, 0);
    auto* patched = ggml_reshape_2d(c, joined, 6 * kLatent, patches);
    auto* velocity = transformer(c, cond, patched, t_features, r_features, cosine, sine, window);
    auto* built = graph(c);
    velocity = output(built, ggml_reshape_2d(c, velocity, kLatent, 2 * patches));
    runner.allocate(built);

    std::vector<float> cos_values, sin_values;
    rotary_table(patches, 0, cos_values, sin_values);
    const auto mask = window_mask(patches);
    auto padded_context = context_latents;
    padded_context.resize(size_t(2 * patches) * 2 * kLatent, 0.0f);
    const size_t size = size_t(frames) * kLatent;
    const auto velocity_at = [&](const std::vector<float>& x, float t) {
      auto padded = x;
      padded.resize(size_t(2 * patches) * kLatent, 0.0f);
      // The allocator may reuse an input's memory, so every input is written for every step.
      set(source, padded_context);
      set(latent, padded);
      set(t_features, time_features(t));
      set(r_features, time_features(0.0f));
      set(cosine, cos_values);
      set(sine, sin_values);
      ace::set_mask(window, mask);
      runner.compute(built);
      auto v = get(velocity);
      v.resize(size);
      return v;
    };

    std::mt19937_64 random(request.seed + 2);
    std::normal_distribution<float> gaussian;
    std::vector<float> x(size);
    if (request.noise.empty())
      for (float& value : x) value = gaussian(random);
    else if (request.noise.size() == size)
      x = request.noise;
    else
      throw std::invalid_argument("noise must hold 64 x " + std::to_string(frames) + " values");

    const auto clamp = [&](std::vector<float>& v, const std::vector<float>& at) {
      if (request.velocity_norm_threshold <= 0) return;
      const float scale = std::min(1.0f, request.velocity_norm_threshold * rms_norm_of(at) / (rms_norm_of(v) + 1e-10f));
      for (float& value : v) value *= scale;
    };
    std::vector<float> previous;
    const int steps = int(schedule.size());
    for (int step = 0; step < steps; ++step) {
      if (cancel) cancel();
      const float t = schedule[size_t(step)];
      auto v = velocity_at(x, t);
      clamp(v, x);
      if (request.velocity_ema_factor > 0 && !previous.empty())
        for (size_t i = 0; i < size; ++i)
          v[i] = (1 - request.velocity_ema_factor) * v[i] + request.velocity_ema_factor * previous[i];
      std::vector<float> denoised(size);
      for (size_t i = 0; i < size; ++i) denoised[i] = x[i] - v[i] * t;
      const bool last = step + 1 == steps;
      if (last) {
        x = denoised;
      } else {
        const float next = schedule[size_t(step) + 1], dt = t - next;
        if (request.method == "sde") {
          for (size_t i = 0; i < size; ++i) x[i] = next * gaussian(random) + (1 - next) * denoised[i];
        } else if (request.sampler == "heun") {
          auto predicted = x;
          for (size_t i = 0; i < size; ++i) predicted[i] -= v[i] * dt;
          auto second = velocity_at(predicted, next);
          clamp(second, predicted);
          for (size_t i = 0; i < size; ++i) v[i] = 0.5f * (v[i] + second[i]), x[i] -= v[i] * dt;
        } else {
          for (size_t i = 0; i < size; ++i) x[i] -= v[i] * dt;
        }
      }
      previous = v;
      if (request.dcw) {
        const float low = t * request.dcw_scaler, high = (1 - t);
        if (request.dcw_mode == "double") correct(x, denoised, frames, low, high * request.dcw_high_scaler);
        else if (request.dcw_mode == "low") correct(x, denoised, frames, low, 0);
        else if (request.dcw_mode == "high") correct(x, denoised, frames, 0, high * request.dcw_scaler);
        else
          for (size_t i = 0; i < size; ++i) x[i] += request.dcw_scaler * (x[i] - denoised[i]);
      }
      if (progress) progress(step + 1, steps);
    }
    return x;
  }

  // [64, frames] latents to interleaved stereo, in chunks whose overlaps are dropped.
  std::vector<float> decode(const std::vector<float>& latent, const std::function<void()>& cancel) {
    load_vae();
    const int frames = int(latent.size() / kLatent);
    std::vector<float> samples(size_t(frames) * kPerFrame * 2);
    std::optional<ggml_cgraph*> built;
    Context owned{nullptr, &ggml_free};
    ggml_tensor *in = nullptr, *out = nullptr;
    for (int first = 0; first < frames; first += kChunk) {
      if (cancel) cancel();
      const int begin = std::max(0, first - kOverlap), end = std::min(frames, first + kChunk + kOverlap);
      if (!in || in->ne[1] != end - begin) {
        owned = context(4096);
        auto* c = owned.get();
        in = input(c, GGML_TYPE_F32, kLatent, end - begin);
        auto* x = conv(c, vae.in, in, 7, 1, kWidth);
        for (int i = 0; i < 5; ++i) {
          const auto& block = vae.blocks[i];
          const int channels = int(block.up.bias->ne[0]);
          x = snake(c, x, block.alpha, block.beta);
          x = upsample(c, block.up, x, kBlockStrides[i], channels);
          for (int u = 0; u < 3; ++u) {
            const auto& unit = block.units[u];
            auto* y = conv(c, unit.conv1, snake(c, x, unit.alpha1, unit.beta1), 7, kDilations[u], channels);
            x = ggml_add(c, x, conv(c, unit.conv2, snake(c, y, unit.alpha2, unit.beta2), 1, 1, channels));
          }
        }
        x = conv(c, vae.out, snake(c, x, vae.alpha, vae.beta), 7, 1, 2);
        built = graph(c);
        out = output(*built, x);
        runner.allocate(*built);
      }
      ggml_backend_tensor_set(in, latent.data() + size_t(begin) * kLatent, 0, ggml_nbytes(in));
      runner.compute(*built);
      const int keep = std::min(kChunk, frames - first);
      ggml_backend_tensor_get(out, samples.data() + size_t(first) * kPerFrame * 2,
                              size_t(first - begin) * kPerFrame * 2 * sizeof(float),
                              size_t(keep) * kPerFrame * 2 * sizeof(float));
    }
    return samples;
  }
};

AceStep::AceStep(const std::filesystem::path& transformer, const std::filesystem::path& lm,
                 const std::filesystem::path& text_encoder, const std::filesystem::path& vae, ggml_backend* backend)
    : impl_(std::make_unique<Impl>(transformer, lm, text_encoder, vae, backend)) {}
AceStep::~AceStep() = default;

AceStepOutput AceStep::generate(const AceStepRequest& request, const std::function<void()>& cancel,
                                const std::function<void(int, int)>& progress) {
  auto& m = *impl_;
  if (request.duration != 0 && (request.duration < 10 || request.duration > 600))
    throw std::invalid_argument("duration is 10 to 600 seconds");
  if (request.bpm != 0 && (request.bpm < 30 || request.bpm > 300)) throw std::invalid_argument("bpm is 30 to 300");
  if (request.sampler != "euler" && request.sampler != "heun") throw std::invalid_argument("sampler is euler or heun");
  if (request.method != "ode" && request.method != "sde") throw std::invalid_argument("method is ode or sde");
  if (request.dcw_mode != "low" && request.dcw_mode != "high" && request.dcw_mode != "double" && request.dcw_mode != "pix")
    throw std::invalid_argument("dcw_mode is low, high, double or pix");
  if (request.audio_codes.size() > 3000) throw std::invalid_argument("at most 3000 audio codes (600 seconds)");

  using Clock = std::chrono::steady_clock;
  auto mark = Clock::now();
  const bool trace = std::getenv("ACE_STEP_TRACE") && *std::getenv("ACE_STEP_TRACE");
  const auto timed = [&](const char* stage) {
    const auto now = Clock::now();
    if (trace) std::fprintf(stderr, "ace-step %s: %.3f s\n", stage, std::chrono::duration<double>(now - mark).count());
    mark = now;
  };
  if (cancel) cancel();

  AceStepOutput result;
  ace::Plan plan{request.caption, request.vocal_language, request.keyscale, request.timesignature, request.bpm,
                 request.duration, request.audio_codes};
  if (request.audio_codes.empty() &&
      (request.thinking || request.use_cot_metas || request.use_cot_caption || request.use_cot_language)) {
    plan = m.run(Impl::Stage::planner, m.planner_bytes, m.planner_loaded, [&] {
      m.load_planner();
      return m.planner.plan(request, cancel, progress);
    });
  }
  timed("planner");

  const int frames = !plan.codes.empty() ? int(plan.codes.size()) * 5
                     : plan.duration > 0 ? int(std::round(plan.duration * 10) / 10 * kRate) / kPerFrame
                                         : 120 * kRate / kPerFrame;
  if (!plan.codes.empty() && plan.duration <= 0) plan.duration = double(plan.codes.size()) / 5;
  const int length = std::max(128, frames);
  result.codes = plan.codes;
  result.caption = plan.caption;
  result.language = plan.language;
  result.keyscale = plan.keyscale;
  result.timesignature = plan.timesignature;
  result.bpm = plan.bpm;
  result.duration = double(length) * kPerFrame / kRate;

  // The publisher's SFT prompt and lyric text.
  const auto known = [](const std::string& value) { return value.empty() ? std::string("N/A") : value; };
  const std::string metas = "- bpm: " + (plan.bpm > 0 ? std::to_string(plan.bpm) : "N/A") + "\n- timesignature: " +
                            known(plan.timesignature) + "\n- keyscale: " + known(plan.keyscale) + "\n- duration: " +
                            std::to_string(plan.duration > 0 ? int(plan.duration) : 30) + " seconds\n";
  const std::string prompt =
      std::string("# Instruction\n") +
      (plan.codes.empty() ? "Fill the audio semantic mask based on the given conditions:"
                          : "Generate audio semantic tokens based on the given conditions:") +
      "\n\n# Caption\n" + plan.caption + "\n\n# Metas\n" + metas + "<|endoftext|>\n";
  const std::string lyrics = "# Languages\n" + plan.language + "\n\n# Lyric\n" + request.lyrics + "<|endoftext|>";
  if (trace) std::fprintf(stderr, "ace-step prompt:\n%s\n%s\n", prompt.c_str(), lyrics.c_str());
  const auto caption_ids = m.prompt_ids(prompt, 256);
  const auto lyric_ids = m.prompt_ids(lyrics, 2048);
  auto [states, embedded] = m.run(Impl::Stage::text, m.text_bytes, m.text_weights.has_value(),
                                  [&] { return m.encode_text(caption_ids, lyric_ids); });
  timed("text");

  auto latent = m.run(Impl::Stage::turbo, m.turbo_bytes, m.turbo_weights.has_value(), [&] {
    m.load_turbo();
    const auto& silence = m.turbo_weights->source("silence_latent");
    const auto* quiet = reinterpret_cast<const float*>(silence.data);
    const size_t quiet_frames = size_t(silence.shape[1]);
    // The source latents: decoded codes, padded with the silence latent, or silence alone.
    std::vector<float> source = plan.codes.empty() ? std::vector<float>() : m.detokenize(plan.codes);
    source.reserve(size_t(length) * kLatent);
    for (size_t frame = source.size() / kLatent; frame < size_t(length); ++frame)
      source.insert(source.end(), quiet + (frame % quiet_frames) * kLatent, quiet + (frame % quiet_frames + 1) * kLatent);
    source.resize(size_t(length) * kLatent);
    // Then 64 ones: the publisher's chunk mask over the whole song.
    std::vector<float> context_latents;
    context_latents.reserve(source.size() * 2);
    for (int frame = 0; frame < length; ++frame) {
      context_latents.insert(context_latents.end(), source.begin() + size_t(frame) * kLatent,
                             source.begin() + size_t(frame + 1) * kLatent);
      context_latents.insert(context_latents.end(), kLatent, 1.0f);
    }
    const auto cond = m.condition(states, embedded, quiet);
    timed("conditioning");
    return m.sample(request, cond, context_latents, cancel, progress);
  });
  timed("transformer");

  for (float& value : latent) value = value * request.latent_rescale + request.latent_shift;
  result.latent = latent;
  result.samples = m.run(Impl::Stage::vae, m.vae_bytes, m.vae_weights.has_value(), [&] { return m.decode(latent, cancel); });
  timed("vae");

  // The publisher's output: no clipping, then the peak at normalization_db, then the fades.
  auto& samples = result.samples;
  float peak = 0;
  for (float value : samples) {
    if (!std::isfinite(value)) throw std::runtime_error("ACE-Step produced a sample that is not finite");
    peak = std::max(peak, std::abs(value));
  }
  float gain = peak > 1 ? 1 / peak : 1;
  if (request.normalize && request.normalization_db <= 0 && peak >= 1e-6f)
    gain = std::pow(10.0f, request.normalization_db / 20) / peak;
  for (float& value : samples) value *= gain;
  const size_t count = samples.size() / 2;
  const auto fade = [&](float seconds, bool out) {
    const size_t length_in = std::min(count, size_t(std::lround(std::max(0.0f, seconds) * kRate)));
    for (size_t i = 0; i < length_in; ++i) {
      const float ramp = length_in > 1 ? float(i) / float(length_in - 1) : 0.0f;
      const size_t at = out ? count - 1 - i : i;
      samples[2 * at] *= ramp, samples[2 * at + 1] *= ramp;
    }
  };
  fade(request.fade_in, false);
  fade(request.fade_out, true);
  return result;
}

}  // namespace vc::media
