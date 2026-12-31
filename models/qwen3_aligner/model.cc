#include "model.h"

#include "../apple_sgemm.h"
#include "../media/cpu_gemm.h"
#include "../media/dit_ops.h"
#include "../nemotron_diar/attention.h"
#include "gelu.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace mm_qwen3_aligner {
namespace {

constexpr int64_t kWidth = 1024, kConv = 480, kBins = 16;         // kBins: what the convolutions leave of the mel bins
constexpr int64_t kAudioHead = 64, kAudioHeads = 16, kAudioHidden = 4096;
constexpr int64_t kHead = 128, kHeads = 16, kValueHeads = 8, kHidden = 3072;
constexpr int64_t kClasses = 5000, kVocabulary = 152064;
constexpr int kAudioLayers = 24, kTextLayers = 28;
constexpr int kChunkTokens = 13, kWindow = 8 * kChunkTokens;      // tokens of a second of audio, and those that see each other
constexpr int kConvChunks = 32;                                   // seconds of audio convolved at once: their maps are large
constexpr int64_t kManyColumns = 1024;                            // from here on the kernel with F16 sums has work for a whole GPU
constexpr float kLayerEps = 1e-5f, kRmsEps = 1e-6f, kRopeBase = 1e6f;
constexpr float kMinusInfinity = -std::numeric_limits<float>::infinity();

int tokens_of(int frames) {  // three convolutions of stride 2
  for (int i = 0; i < 3; ++i) frames = (frames + 1) / 2;
  return frames;
}

ggml_tensor* input(ggml_tensor* t) {
  ggml_set_input(t);
  return t;
}

// What is added to the tokens of each second of audio to tell their order: sines, then cosines, of falling frequencies.
const std::vector<float>& positions() {
  static const std::vector<float> table = [] {
    std::vector<float> to(kWidth * kChunkTokens);
    for (int token = 0; token < kChunkTokens; ++token) {
      for (int i = 0; i < kWidth / 2; ++i) {
        const double angle = token * std::exp(-std::log(10000.0) / (kWidth / 2 - 1) * i);
        to[token * kWidth + i] = static_cast<float>(std::sin(angle));
        to[token * kWidth + kWidth / 2 + i] = static_cast<float>(std::cos(angle));
      }
    }
    return to;
  }();
  return table;
}

}  // namespace

int audio_tokens(int frames) { return frames / kChunk * kChunkTokens + tokens_of(frames % kChunk); }

// Where everything of a batch goes. The encoder's tokens lie in rows of at most kWindow, a window or several short ones in
// each, and the decoder's in one row for every recording. `whole`: one recording, whose encoder tokens stay in one row.
struct Model::Plan {
  struct Shape {
    int chunks = 0, rows = 0, row = 0;  // of the encoder, and a row's length
    bool masked = false;
    int batch = 0, length = 0, texts = 0, markers = 0;  // of the decoder; texts: different text tokens
    bool operator==(const Shape&) const = default;
  } shape;
  std::vector<int32_t> audio;    // for every place in the encoder's rows: the token of the convolutions' output
  std::vector<int32_t> windows;  // and which window it belongs to, or -1
  std::vector<int32_t> prompt;   // for every place of the decoder: a place of the encoder's rows, or after those a text token
  std::vector<int32_t> texts;    // the text tokens
  std::vector<int32_t> markers;  // places of the decoder that give a time

  Plan(std::span<const Clip> batch, bool whole) {
    const int limit = whole ? std::numeric_limits<int>::max() / 2 : kWindow;
    struct Window {
      size_t clip;
      int first, count;  // of the clip's tokens
      int row = 0, at = 0;
    };
    std::vector<Window> windows_of;
    std::vector<int> first_chunk;
    for (size_t i = 0; i < batch.size(); ++i) {
      first_chunk.push_back(shape.chunks);
      shape.chunks += (batch[i].frames + kChunk - 1) / kChunk;
      const int tokens = audio_tokens(batch[i].frames);
      for (int at = 0; at < tokens; at += limit) windows_of.push_back({i, at, std::min(limit, tokens - at)});
      shape.length = std::max(shape.length, batch[i].length());
    }
    // The longest windows first, each into the first row with room for it.
    std::vector<Window*> order;
    for (auto& w : windows_of) order.push_back(&w);
    std::stable_sort(order.begin(), order.end(), [](const Window* a, const Window* b) { return a->count > b->count; });
    std::vector<int> used;
    size_t open = 0;  // rows before this one are full
    for (Window* w : order) {
      size_t row = open;
      while (row < used.size() && used[row] + w->count > limit) ++row;
      if (row == used.size()) used.push_back(0);
      w->row = static_cast<int>(row), w->at = used[row];
      used[row] += w->count;
      while (open < used.size() && used[open] == limit) ++open;
    }
    shape.rows = static_cast<int>(used.size());
    shape.row = *std::max_element(used.begin(), used.end());
    shape.masked = windows_of.size() != used.size() || std::any_of(used.begin(), used.end(), [&](int n) { return n != shape.row; });
    audio.assign(static_cast<size_t>(shape.rows) * shape.row, 0);
    windows.assign(audio.size(), -1);
    shape.batch = static_cast<int>(batch.size());
    prompt.assign(static_cast<size_t>(shape.batch) * shape.length, 0);
    for (size_t n = 0; n < windows_of.size(); ++n) {
      const Window& w = windows_of[n];
      for (int i = 0; i < w.count; ++i) {
        const int place = w.row * shape.row + w.at + i;
        audio[place] = first_chunk[w.clip] * kChunkTokens + w.first + i;  // every chunk before the last gives kChunkTokens
        windows[place] = static_cast<int32_t>(n);
        prompt[w.clip * shape.length + 1 + w.first + i] = place;
      }
    }
    std::unordered_map<int32_t, int32_t> seen;
    const auto text = [&](int32_t token) {
      const auto [found, fresh] = seen.try_emplace(token, static_cast<int32_t>(texts.size()));
      if (fresh) texts.push_back(token);
      return static_cast<int32_t>(audio.size()) + found->second;
    };
    for (size_t i = 0; i < batch.size(); ++i) {
      int32_t* row = prompt.data() + i * shape.length;
      const int tokens = audio_tokens(batch[i].frames);
      row[0] = text(kAudioStart);
      row[1 + tokens] = text(kAudioEnd);
      for (size_t j = 0; j < batch[i].tokens.size(); ++j) {
        const size_t at = 2 + tokens + j;
        row[at] = text(batch[i].tokens[j]);
        if (batch[i].tokens[j] == kMarker) markers.push_back(static_cast<int32_t>(i * shape.length + at));
      }
    }
    shape.texts = static_cast<int>(texts.size());
    shape.markers = static_cast<int>(markers.size());
  }
};

// The graph for one shape, kept while the next batch has the same one. Every graph is built in the same memory: ggml's CUDA
// backend keeps 1.4 MB about each graph of the last 10 s, and tells them apart by the address of their first node.
struct Model::Graph {
  Plan::Shape shape;
  std::unique_ptr<std::byte[]> memory;
  size_t size = 0;
  std::unique_ptr<ggml_context, ContextDeleter> context;
  ggml_cgraph* graph = nullptr;
  ggml_tensor *mel, *positions, *audio, *windows, *texts, *prompt, *order, *causal, *markers, *times;
};

Model::Model(const std::filesystem::path& path, int threads, ggml_backend_t backend)
    : backend_(backend), pack_(path), frontend_(pack_.floats("a.window", kFft), pack_.floats("a.filters", kFft / 2 + 1, kMels)),
      text_(pack_), embedding_(pack_.find("token_embd.weight", true, kWidth, kVocabulary)) {
  auto* device = ggml_backend_get_device(backend_);
  auto* registry = ggml_backend_dev_backend_reg(device);
  gpu_ = ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
  rocm_ = !std::strcmp(ggml_backend_reg_name(registry), "ROCm");
  f32_ = pack_.text("qwen3-forced-aligner.precision") == "f32";
  const auto fast = reinterpret_cast<bool (*)(ggml_backend_dev_t)>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_dev_fast_f16_sums"));
  typed_ = embedding_->type == GGML_TYPE_F16 && !std::strcmp(ggml_backend_reg_name(registry), "CUDA");
  f16_sums_ = embedding_->type == GGML_TYPE_F16 && fast && fast(device);
  packed_ = !gpu_ && vc::media::cpu_transformer_kernel() != vc::media::CpuGemm::none;

  // An f32 pack holds the publisher's BF16 weights. Only the packed kernels compute in FP32 with those as they are.
  weights_ = std::make_unique<Weights>(pack_, backend_, f32_ && !packed_);
  Weights& w = *weights_;
  for (int i = 0; i < 3; ++i) {
    const std::string name = "a.conv." + std::to_string(i);
    conv_[i] = {w.kernel(name + ".weight", i ? kConv : 1, kConv), w.vector(name + ".bias", kConv)};
  }
  conv_out_ = w.linear("a.conv_out", kBins * kConv, kWidth, false);
  const auto norm = [&](const std::string& name, ggml_tensor* (&to)[2]) {
    to[0] = w.vector(name + ".weight", kWidth);
    to[1] = w.vector(name + ".bias", kWidth);
  };
  for (int i = 0; i < kAudioLayers; ++i) {
    const std::string name = "a.blk." + std::to_string(i) + ".";
    AudioLayer& layer = audio_layers_.emplace_back();
    norm(name + "attn_norm", layer.attn_norm);
    layer.qkv = w.linear(name + "attn_qkv", kWidth, 3 * kWidth);
    layer.out = w.linear(name + "attn_out", kWidth, kWidth);
    norm(name + "ffn_norm", layer.ffn_norm);
    layer.up = w.linear(name + "ffn_up", kWidth, kAudioHidden);
    layer.down = w.linear(name + "ffn_down", kAudioHidden, kWidth);
  }
  norm("a.post_norm", audio_norm_);
  for (int i = 0; i < 2; ++i) project_[i] = w.linear("mm." + std::to_string(i), kWidth, kWidth);
  for (int i = 0; i < kTextLayers; ++i) {
    const std::string name = "blk." + std::to_string(i) + ".";
    TextLayer& layer = text_layers_.emplace_back();
    layer.attn_norm = w.vector(name + "attn_norm.weight", kWidth);
    layer.qkv = w.linear(name + "attn_qkv", kWidth, (kHeads + 2 * kValueHeads) * kHead, false);
    layer.qk_norm = w.vector(name + "attn_qk_norm.weight", kHead, kHeads + kValueHeads);
    layer.out = w.linear(name + "attn_output", kHeads * kHead, kWidth, false);
    layer.ffn_norm = w.vector(name + "ffn_norm.weight", kWidth);
    layer.gate_up = w.linear(name + "ffn_gate_up", kWidth, 2 * kHidden, false);
    layer.down = w.linear(name + "ffn_down", kHidden, kWidth, false);
  }
  text_norm_ = w.vector("output_norm.weight", kWidth);
  classes_ = w.linear("output", kWidth, kClasses, false);
  w.load();
  if (packed_) {
    // The convolutions as products: weights of [channels, 3, 3, outputs], flattened
    kernels_.reset(ggml_init({3 * ggml_tensor_overhead() + 3 * sizeof(float) * 9 * kConv * kConv, nullptr, false}));
    if (!kernels_) throw std::bad_alloc();
    for (Linear& conv : conv_) {
      ggml_tensor* from = conv.w;
      const int64_t channels = from->ne[2];
      conv.w = ggml_new_tensor_2d(kernels_.get(), from->type, 9 * channels, kConv);
      const size_t size = ggml_element_size(from);
      const auto* in = static_cast<const uint8_t*>(from->data);
      auto* out = static_cast<uint8_t*>(conv.w->data);
      for (int64_t row = 0; row < kConv; ++row)
        for (int64_t at = 0; at < 9; ++at)
          for (int64_t channel = 0; channel < channels; ++channel, out += size)
            std::memcpy(out, in + ((row * channels + channel) * 9 + at) * size, size);
    }
  }
  if (!gpu_) {  // looked up at run time: release CPU builds load the backend as a module (GGML_BACKEND_DL)
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
    if (!set_threads) throw std::runtime_error("incompatible ggml CPU backend");
    set_threads(backend_, threads);
  }
  alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
  graph_ = std::make_unique<Graph>();
}

Model::~Model() {
  graph_.reset();
  if (alloc_) ggml_gallocr_free(alloc_);
  weights_.reset();
  ggml_backend_free(backend_);
}

void Model::build(const Plan& plan) {
  using mm_diar::Attention;
  const size_t nodes = std::bit_ceil(4096 + 20 * static_cast<size_t>(plan.shape.chunks));  // few sizes, as the graph lies before its nodes
  const size_t size = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
  Graph& g = *graph_;
  g.context.reset();
  if (size > g.size) g.memory = std::make_unique_for_overwrite<std::byte[]>(size), g.size = size;
  g.context.reset(ggml_init({size, g.memory.get(), true}));
  if (!g.context) throw std::bad_alloc();
  ggml_context* c = g.context.get();
  const auto& s = g.shape = plan.shape;
  // On an x86 or Arm CPU the packed kernels run everything big. What meets the weights of a BF16 pack they round to BF16, as the
  // publisher does, on CPUs that are faster at it. 8-bit weights get the same arithmetic.
  const auto kernel = vc::media::cpu_transformer_kernel();
  const bool rounded = !f32_ && embedding_->type != GGML_TYPE_F16 && vc::media::cpu_gemm_rounds(kernel);
  const auto pack = [&](ggml_tensor* x) { return vc::media::cpu_gemm_pack_input(c, kernel, x, rounded); };
  // Products of F16 weights on CUDA have F16 results, added up in FP32: cuBLAS's faster and closer kind.
  const auto product = [&](ggml_tensor* w, ggml_tensor* x) {
    if (packed_) return vc::media::cpu_gemm(c, kernel, w, vc::media::cpu_gemm_packed_input(x) ? x : pack(x));
    if (typed_ && x->ne[1] < kManyColumns) return vc::media::typed_mul_mat(c, w, x, GGML_TYPE_F16);
    if (x->type != GGML_TYPE_F32) x = ggml_cast(c, x, GGML_TYPE_F32);
    ggml_tensor* y = mm::mul_mat(c, w, x, !gpu_);
    if (f16_sums_ && y->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(y, GGML_PREC_F16);
    // rocBLAS rounds the sums of 16-bit products on RDNA3. This flag, in the unused weights' precision slot, asks for the kernel
    // of tools/image_ggml_hip_wmma.patch, which adds in FP32 and takes the same time.
    if (rocm_ && y->op == GGML_OP_MUL_MAT && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16)) y->op_params[2] = GGML_PREC_F16;
    return y;
  };
  // x + y in FP32
  const auto add = [&](ggml_tensor* x, ggml_tensor* y) { return x->type == GGML_TYPE_F32 ? ggml_add_inplace(c, x, y) : ggml_add_cast(c, x, y, GGML_TYPE_F32); };
  const auto linear = [&](const Linear& l, ggml_tensor* x) { return add(product(l.w, x), l.b); };
  const auto norm = [&](ggml_tensor* const (&weights)[2], ggml_tensor* x) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, kLayerEps), weights[0]), weights[1]);
  };
  const auto gelu = [&](ggml_tensor* x) { return gpu_ ? ggml_gelu_erf_inplace(c, x) : gelu_inplace(c, x); };
  const auto rms_norm = [&](ggml_tensor* weights, ggml_tensor* x) { return ggml_mul(c, ggml_rms_norm(c, x, kRmsEps), weights); };
  // Some heads of every token of x, whose tokens are `stride` bytes apart: [head, count, length, batch].
  const auto heads = [&](ggml_tensor* x, size_t stride, int64_t head, int64_t count, int64_t first, int64_t length, int64_t batch) {
    return ggml_view_4d(c, x, head, count, length, batch, head * sizeof(float), stride, stride * length, first * head * sizeof(float));
  };

  // Every second of audio goes through the convolutions by itself.
  g.mel = input(ggml_new_tensor_4d(c, GGML_TYPE_F32, kChunk, kMels, 1, s.chunks));
  g.positions = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, kChunkTokens));
  ggml_tensor* x = nullptr;
  g.graph = ggml_new_graph_custom(c, nodes, false);
  if (packed_) {
    x = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kBins * kConv, static_cast<int64_t>(kChunkTokens) * s.chunks));
    for (int at = 0; at < s.chunks; ++at) {
      // Images of [channels, frames, bins], and convolutions as products with the patches of all pixels
      int frames = kChunk, bins = kMels;
      ggml_tensor* y = ggml_view_3d(c, g.mel, 1, frames, bins, sizeof(float), g.mel->nb[1], at * g.mel->nb[3]);
      for (const Linear& conv : conv_) {
        y = vc::media::cpu_gemm(c, kernel, conv.w, vc::media::cpu_gemm_pack_patches(c, kernel, y, 3, 2, 1, rounded));
        frames = (frames + 1) / 2, bins /= 2;
        y = ggml_reshape_3d(c, gelu(add(y, conv.b)), kConv, frames, bins);
      }
      ggml_tensor* to = ggml_view_3d(c, x, kBins, kConv, kChunkTokens, kBins * sizeof(float), x->nb[1], at * kChunkTokens * x->nb[1]);
      ggml_build_forward_expand(g.graph, ggml_cpy(c, ggml_permute(c, y, 1, 2, 0, 3), to));  // before x is read
    }
    x = product(conv_out_.w, x);
  }
  for (int at = 0; !packed_ && at < s.chunks; at += kConvChunks) {
    const int count = std::min(kConvChunks, s.chunks - at);
    ggml_tensor* y = ggml_view_4d(c, g.mel, kChunk, kMels, 1, count, g.mel->nb[1], g.mel->nb[2], g.mel->nb[3], at * g.mel->nb[3]);
    for (const Linear& conv : conv_) {
      // ggml's CPU convolution has no BF16 weights
      ggml_tensor* w = !gpu_ && conv.w->type == GGML_TYPE_BF16 ? ggml_cast(c, conv.w, GGML_TYPE_F32) : conv.w;
      y = ggml_conv_2d_direct(c, w, y, 2, 2, 1, 1, 1, 1);
      y = gelu(ggml_add_inplace(c, y, ggml_reshape_3d(c, conv.b, 1, 1, kConv)));
    }
    y = ggml_cont(c, ggml_permute(c, y, 2, 0, 1, 3));  // [bins, channels, tokens, chunks]
    y = product(conv_out_.w, ggml_reshape_2d(c, y, kBins * kConv, static_cast<int64_t>(kChunkTokens) * count));
    if (y->type != GGML_TYPE_F32) y = ggml_cast(c, y, GGML_TYPE_F32);
    x = x ? ggml_concat(c, x, y, 1) : y;
  }
  x = ggml_add(c, ggml_reshape_3d(c, x, kWidth, kChunkTokens, s.chunks), g.positions);
  g.audio = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, static_cast<int64_t>(s.rows) * s.row));
  x = ggml_get_rows(c, ggml_reshape_2d(c, x, kWidth, static_cast<int64_t>(kChunkTokens) * s.chunks), g.audio);

  const auto audio_attention = !gpu_ ? Attention::kMatmul : !f32_ ? Attention::kFlash : mm_diar::kFusedF32 ? Attention::kFusedF32 : Attention::kMatmul;
  g.windows = s.masked ? input(ggml_new_tensor_4d(c, audio_attention == Attention::kMatmul ? GGML_TYPE_F32 : GGML_TYPE_F16, s.row, s.row, 1, s.rows)) : nullptr;
  for (const AudioLayer& layer : audio_layers_) {
    ggml_tensor* qkv = linear(layer.qkv, norm(layer.attn_norm, x));
    if (packed_) {
      const auto part = [&](int64_t at) { return heads(qkv, qkv->nb[1], kAudioHead, kAudioHeads, at * kAudioHeads, s.row * s.rows, 1); };
      ggml_tensor* y = vc::media::cpu_attention(c, kernel, part(0), part(1), part(2), nullptr, nullptr, nullptr, rounded, {.window = kWindow});
      x = ggml_add(c, x, linear(layer.out, y));
      x = ggml_add(c, x, linear(layer.down, gelu(linear(layer.up, norm(layer.ffn_norm, x)))));
      continue;
    }
    const auto part = [&](int64_t at) {
      ggml_tensor* t = ggml_permute(c, heads(qkv, qkv->nb[1], kAudioHead, kAudioHeads, at * kAudioHeads, s.row, s.rows), 0, 2, 1, 3);
      return audio_attention == Attention::kMatmul ? ggml_cont(c, t) : t;
    };
    ggml_tensor *q = part(0), *k = part(1), *v = part(2);
    ggml_tensor* y = mm_diar::attend(c, q, k, v, g.windows, 1.f / std::sqrt(static_cast<float>(kAudioHead)), audio_attention);
    x = ggml_add(c, x, linear(layer.out, ggml_reshape_2d(c, y, kWidth, static_cast<int64_t>(s.rows) * s.row)));
    y = gelu(linear(layer.up, norm(layer.ffn_norm, x)));
    x = ggml_add(c, x, linear(layer.down, y));
  }
  x = norm(audio_norm_, x);
  x = linear(project_[1], gelu(linear(project_[0], x)));

  g.texts = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, s.texts));
  g.prompt = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, static_cast<int64_t>(s.batch) * s.length));
  x = ggml_get_rows(c, ggml_concat(c, x, g.texts, 1), g.prompt);
  g.order = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, s.length));
  const bool flash = gpu_ && !f32_;
  // Without the fused kernel the two query heads that share a key head are rows of one matrix, and so are their masks.
  g.causal = packed_ ? nullptr : input(ggml_new_tensor_2d(c, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, s.length, flash ? s.length : 2 * s.length));
  g.markers = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, s.markers));
  const float scale = 1.f / std::sqrt(static_cast<float>(kHead));
  for (const TextLayer& layer : text_layers_) {
    ggml_tensor* qkv = product(layer.qkv.w, rms_norm(layer.attn_norm, x));
    if (qkv->type != GGML_TYPE_F32) qkv = ggml_cast(c, qkv, GGML_TYPE_F32);
    ggml_tensor* qk = rms_norm(layer.qk_norm, heads(qkv, qkv->nb[1], kHead, kHeads + kValueHeads, 0, s.length, s.batch));
    qk = ggml_rope_ext(c, qk, g.order, nullptr, kHead, GGML_ROPE_TYPE_NEOX, 0, kRopeBase, 1, 0, 1, 0, 0);
    ggml_tensor *q = heads(qk, qk->nb[2], kHead, kHeads, 0, s.length, s.batch), *y;
    ggml_tensor* k = heads(qk, qk->nb[2], kHead, kValueHeads, kHeads, s.length, s.batch);
    ggml_tensor* v = heads(qkv, qkv->nb[1], kHead, kValueHeads, kHeads + kValueHeads, s.length, s.batch);
    if (packed_) {
      y = vc::media::cpu_attention(c, kernel, q, k, v, nullptr, nullptr, nullptr, rounded, {.causal = true});
    } else if (flash) {
      y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), g.causal, scale, 0, 0);
      // ROCm has two kernels for a mask and a number of keys that is no multiple of 256. This asks for the one on matrix cores:
      // the other adds up the values in FP16, which moves words late in a long recording.
      if (rocm_) ggml_prec_set_acc(y, GGML_PREC_F32);
    } else {
      const int64_t twice = 2 * kHead;
      q = ggml_view_4d(c, q, twice, kValueHeads, s.length, s.batch, 2 * q->nb[1], q->nb[2], q->nb[3], 0);
      q = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)), kHead, 2 * s.length, kValueHeads, s.batch);
      k = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
      v = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
      y = ggml_mul_mat(c, v, ggml_soft_max_ext_inplace(c, ggml_mul_mat(c, k, q), g.causal, scale, 0));
      y = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, y, twice, s.length, kValueHeads, s.batch), 0, 2, 1, 3));
    }
    y = product(layer.out.w, ggml_reshape_2d(c, y, kHeads * kHead, static_cast<int64_t>(s.batch) * s.length));
    x = add(y, x);
    if (&layer == &text_layers_.back()) x = ggml_get_rows(c, x, g.markers);
    y = rms_norm(layer.ffn_norm, x);
    if (packed_) {
      const auto half = [&](int64_t at) { return ggml_view_2d(c, layer.gate_up.w, kWidth, kHidden, layer.gate_up.w->nb[1], at * kHidden * layer.gate_up.w->nb[1]); };
      y = vc::media::cpu_gemm_gated(c, kernel, half(0), half(1), pack(y), rounded);
    } else {
      y = ggml_swiglu(c, product(layer.gate_up.w, y));
    }
    x = add(product(layer.down.w, y), x);
  }
  x = product(classes_.w, rms_norm(text_norm_, x));
  g.times = ggml_argmax(c, x->type == GGML_TYPE_F32 ? x : ggml_cast(c, x, GGML_TYPE_F32));
  ggml_set_output(g.times);
  ggml_build_forward_expand(g.graph, g.times);
  if (!ggml_gallocr_alloc_graph(alloc_, g.graph)) {
    // After a failed reserve ggml keeps the allocator as if it were sized for the graph, with no buffer: start a new one.
    g.context.reset();
    ggml_gallocr_free(alloc_);
    alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    throw std::bad_alloc();
  }
}

std::vector<std::vector<int32_t>> Model::align(std::span<const Clip> batch) {
  if (packed_ && batch.size() != 1) throw std::invalid_argument("one recording at a time on this CPU");
  const Plan plan(batch, packed_);
  Graph& g = *graph_;
  if (!g.context || g.shape != plan.shape) build(plan);
  const auto& s = plan.shape;

  size_t at = 0;
  for (const Clip& clip : batch) {
    ggml_backend_tensor_set(g.mel, clip.mel.data(), at, clip.mel.size_bytes());
    at += clip.mel.size_bytes();
  }
  const auto set = [](ggml_tensor* t, const auto& values) { ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(values[0])); };
  const auto set_mask = [&](ggml_tensor* t, const std::vector<float>& values) {
    if (t->type == GGML_TYPE_F32) return set(t, values);
    std::vector<ggml_fp16_t> half(values.size());
    ggml_fp32_to_fp16_row(values.data(), half.data(), static_cast<int64_t>(values.size()));
    set(t, half);
  };
  set(g.positions, positions());
  set(g.audio, plan.audio);
  std::vector<float> values;
  if (g.windows) {
    values.assign(static_cast<size_t>(s.rows) * s.row * s.row, kMinusInfinity);
    for (int row = 0; row < s.rows; ++row) {
      const int32_t* window = plan.windows.data() + static_cast<size_t>(row) * s.row;
      for (int i = 0; i < s.row; ++i) {
        for (int j = 0; j < s.row; ++j) {
          if (window[i] == window[j]) values[(static_cast<size_t>(row) * s.row + i) * s.row + j] = 0;
        }
      }
    }
    set_mask(g.windows, values);
  }
  values.resize(static_cast<size_t>(s.texts) * kWidth);
  const auto read = ggml_get_type_traits(embedding_->type)->to_float;
  const size_t row = ggml_row_size(embedding_->type, kWidth);
  for (int i = 0; i < s.texts; ++i) {
    const uint8_t* from = pack_.bytes(embedding_) + row * static_cast<size_t>(plan.texts[i]);
    if (read) read(from, values.data() + i * kWidth, kWidth);
    else std::memcpy(values.data() + i * kWidth, from, row);
  }
  set(g.texts, values);
  set(g.prompt, plan.prompt);
  std::vector<int32_t> order(s.length);
  std::iota(order.begin(), order.end(), 0);
  set(g.order, order);
  if (g.causal) {
    const int64_t rows = g.causal->ne[1], per = rows / s.length;
    values.assign(static_cast<size_t>(rows) * s.length, kMinusInfinity);
    for (int64_t i = 0; i < rows; ++i) std::fill_n(values.begin() + i * s.length, i / per + 1, 0.f);
    set_mask(g.causal, values);
  }
  set(g.markers, plan.markers);

  if (ggml_backend_graph_compute(backend_, g.graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("Qwen3-ForcedAligner failed");
  std::vector<int32_t> times(s.markers);
  ggml_backend_tensor_get(g.times, times.data(), 0, times.size() * sizeof(int32_t));
  std::vector<std::vector<int32_t>> result;
  auto next = times.begin();
  for (const Clip& clip : batch) {
    const auto count = std::count(clip.tokens.begin(), clip.tokens.end(), kMarker);
    result.emplace_back(next, next + count);
    next += count;
  }
  return result;
}

}  // namespace mm_qwen3_aligner
