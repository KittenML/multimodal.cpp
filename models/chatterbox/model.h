// Chatterbox and Chatterbox Multilingual (ResembleAI, MIT) on the shared ggml: GGUF loading, the text front end, the
// reference encoders (voice encoder, CAMPPlus, S3 tokenizer), the T3 Llama backbone and S3Gen (flow encoder, 10-step
// flow matching estimator, HiFT vocoder). The math follows the publisher's PyTorch package (resemble-ai/chatterbox
// cc812d31); tools/convert_chatterbox_gguf.py writes the GGUF read here. Tensors are [channels, time].
#pragma once

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../cohere_asr/pack_file.h"
#include "dsp.h"
#include "segment.h"

namespace vc::platform {
class ThreadPool;
}

namespace mm_chatterbox {

constexpr int kSampleRate = 24000;
constexpr int kTokensPerSecond = 25;                     // S3 speech tokens
constexpr int kSamplesPerToken = kSampleRate / kTokensPerSecond;
constexpr int kSpeechVocab = 6561;                       // ids above are the start and stop markers
constexpr int kStartSpeech = 6561, kStopSpeech = 6562;
constexpr int kStartText = 255, kStopText = 0;
constexpr int kMaxTextTokens = 2048;
constexpr int kMaxSpeechTokens = 4096;
constexpr int kDim = 1024;                               // T3
constexpr int kLayers = 30, kHeads = 16, kHeadDim = 64;  // T3: Llama 520M
constexpr int kMels = 80;

// ---------------------------------------------------------------------------------------------------- ggml

class Pack {
 public:
  Pack(const std::filesystem::path& path, ggml_backend_t backend);
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;
  ggml_tensor* at(const std::string& name) const;  // throws when missing
  ggml_tensor* find(const std::string& name) const { return ggml_get_tensor(ctx_, name.c_str()); }
  std::vector<float> f32(const std::string& name) const;      // a host copy in F32
  std::vector<int32_t> i32(const std::string& name) const;    // a host copy of an I32 tensor
  std::vector<std::string> strings(const char* key) const;    // empty when the key is absent
  std::vector<int32_t> ints(const char* key) const;
  std::string string(const char* key) const;

 private:
  std::unique_ptr<mm_cohere_asr::PackFile> file_;
  gguf_context* gguf_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// Builds a graph, allocates it, feeds its inputs, runs it and reads its outputs. Reuses its allocator across calls.
class Graph {
 public:
  explicit Graph(ggml_backend_t backend, size_t nodes = 32768);
  ~Graph();
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  ggml_context* begin();  // a fresh context for the next graph
  // An input tensor filled from data (which must live until compute returns).
  ggml_tensor* input(ggml_type type, std::initializer_list<int64_t> shape, const void* data);
  void output(ggml_tensor* tensor, std::vector<float>* into);  // read after the run
  void keep(ggml_tensor* tensor);                              // a node to run that no output depends on
  void run() { build(); compute(); }
  void build();    // expand and allocate the graph
  void compute();  // upload the inputs, compute, read the outputs; a built graph can be computed again

 private:
  ggml_backend_t backend_;
  size_t nodes_;
  ggml_gallocr_t allocator_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_cgraph* graph_ = nullptr;
  // Kept, so a graph built again has its tensors at the same addresses (ggml-cuda replays unchanged graphs).
  std::unique_ptr<uint8_t[]> memory_;
  std::vector<std::pair<ggml_tensor*, const void*>> inputs_;
  std::vector<std::pair<ggml_tensor*, std::vector<float>*>> outputs_;
  std::vector<ggml_tensor*> kept_;
};

// The layers every part of the model is made of.
struct Net {
  const Pack& pack;
  ggml_context* c;
  // Put a batch into the columns of one matrix product. On ROCm a product that broadcasts its weights over a batch takes
  // BLAS's pointer-array path, which allocates and frees host memory on every call.
  bool fold_batch = false;

  ggml_tensor* w(const std::string& name) const { return pack.at(name); }
  ggml_tensor* product(ggml_tensor* weight, ggml_tensor* x) const;  // weight x, for 2-D weights and x [in, t, b]
  // W x + b, the bias only when the pack has one. x [in, t, ...].
  ggml_tensor* linear(ggml_tensor* x, const std::string& name) const;
  ggml_tensor* layer_norm(ggml_tensor* x, const std::string& name, float eps = 1e-5f) const;
  // A 1-D convolution of x [C_in, t, b] with weights [C_in, C_out, k] (one matrix product per tap) or, for k = 1,
  // [C_in, C_out]; zero padding `left` and `right`.
  ggml_tensor* conv(ggml_tensor* x, const std::string& name, int left, int right, int stride = 1,
                    int dilation = 1) const;
  ggml_tensor* rows(ggml_tensor* table, ggml_tensor* ids) const;  // F32 rows of an embedding table
  ggml_tensor* f32(ggml_tensor* t) const;
  // Scaled dot product attention without a causal mask. q, k, v are [dim * heads, t, b]; returns [dim * heads, t, b].
  ggml_tensor* attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads, float scale, bool exact) const;
};

// ---------------------------------------------------------------------------------------------------- text

class Text {
 public:
  explicit Text(const Pack& pack);
  bool multilingual() const { return multilingual_; }
  // punc_norm and the model's tokenizer, without the start and stop ids. `language` is used by the multilingual model.
  // Throws std::invalid_argument for input this port cannot read.
  std::vector<int32_t> encode(const std::string& text, const std::string& language) const;
  // Chinese needs the publisher's word segmenter, a file of its own, before the first encode() of "zh".
  void load_chinese(const Pack& pack, const std::filesystem::path& segmenter);
  bool chinese_loaded() const { return segmenter_ != nullptr; }
  std::string normalize_punctuation(const std::string& text) const;

 private:
  using Map = std::unordered_map<char32_t, std::u32string>;
  bool in(const std::vector<int32_t>& ranges, char32_t c) const;
  std::u32string map(const Map& table, const std::u32string& in) const;
  std::u32string nfkd(const std::u32string& in) const;
  std::u32string cangjie(const std::u32string& in) const;  // Chinese as the model reads it

  std::unique_ptr<Segmenter> segmenter_;
  std::unordered_map<char32_t, std::string> codes_;  // a character's Cangjie code
  bool multilingual_ = false;
  std::vector<int32_t> word_, space_, pyspace_, lo_;
  Map lower_, upper_, nfkd_;
  std::unordered_map<char32_t, uint8_t> combining_;
  std::unordered_map<std::string, int32_t> vocab_, ranks_;
  std::vector<std::pair<std::string, int32_t>> added_;  // longest first
  int32_t unknown_ = 1;
};

// ---------------------------------------------------------------------------------------------------- reference

// Everything the model needs to know about a voice.
struct Voice {
  std::vector<float> speaker;         // 256, the voice encoder's embedding (T3)
  std::vector<int32_t> cond_tokens;   // up to 150 speech tokens of the first 6 s (T3)
  std::vector<int32_t> prompt_token;  // speech tokens of the first 10 s (S3Gen)
  std::vector<float> prompt_feat;     // [2 * prompt_token.size() at most, 80] log mels of the first 10 s (S3Gen)
  std::vector<float> xvector;         // 192, the CAMPPlus embedding (S3Gen)
};

Voice builtin_voice(const Pack& pack);
// Mono PCM in [-1, 1] at `rate`, at least 0.5 s. Throws std::invalid_argument when it is all silence.
Voice encode_reference(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm, int rate,
                       vc::platform::ThreadPool* pool);
// ---------------------------------------------------------------------------------------------------- T3

struct Sampling {
  float temperature = 0.8f, top_p = 1.0f, min_p = 0.05f, repetition_penalty = 1.2f;
  float cfg_weight = 0.5f, exaggeration = 0.5f;
  int max_new_tokens = 1000;
};

class T3 {
 public:
  // `f32_cache` keeps keys and values in F32 (the F32 pack), else F16.
  T3(const Pack& pack, ggml_backend_t backend, bool f32_cache, bool exact_attention);
  ~T3();
  // Speech token ids (all below kSpeechVocab) for the text ids. `stop` is asked between tokens.
  std::vector<int32_t> generate(const Voice& voice, const std::vector<int32_t>& text, const Sampling& sampling,
                                std::mt19937_64& rng, const std::function<bool()>& stop);

 private:
  struct Step;
  // Room in the KV cache for `positions`; the first `used` positions are kept when it grows.
  void reserve(int positions, int used);
  // Appends the rows of `x` [dim, n, batch] at position `past` and returns the last row's logits [vocab, batch].
  ggml_tensor* backbone(const Net& net, ggml_tensor* x, ggml_tensor* positions, ggml_tensor* rows,
                        ggml_tensor* mask, int span);
  const Pack& pack_;
  ggml_backend_t backend_;
  const bool f32_cache_, exact_;
  int batch_ = 2, positions_ = 0;
  ggml_context* cache_ctx_ = nullptr;
  ggml_backend_buffer_t cache_buffer_ = nullptr;
  std::vector<std::pair<ggml_tensor*, ggml_tensor*>> cache_;  // keys, values [dim * batch, positions] per layer
  std::unique_ptr<Graph> graph_, step_graph_;
  std::unique_ptr<Step> step_;
};

// ---------------------------------------------------------------------------------------------------- S3Gen

class S3Gen {
 public:
  S3Gen(const Pack& pack, ggml_backend_t backend, bool exact_attention);
  // Speech tokens to 24 kHz audio in the given voice (empty when `stop` said so).
  std::vector<float> synthesize(const Voice& voice, const std::vector<int32_t>& tokens, std::mt19937_64& rng,
                                const std::function<bool()>& stop, double* flow_ms = nullptr,
                                double* vocoder_ms = nullptr);

 private:
  std::vector<float> encode(const Voice& voice, const std::vector<int32_t>& tokens);  // mu [80, 2 * all tokens]
  std::vector<float> decode(const Voice& voice, const std::vector<float>& mu, std::mt19937_64& rng,
                            const std::function<bool()>& stop);                       // mel [80, frames]
  // the HiFT vocoder: f0 per mel frame, the source signal it drives, and the generator
  std::vector<float> pitch(const std::vector<float>& mel);
  std::vector<float> excite(const std::vector<float>& f0, std::mt19937_64& rng) const;
  std::vector<float> generate(const std::vector<float>& mel, const std::vector<float>& source);
  const Pack& pack_;
  ggml_backend_t backend_;
  const bool exact_;
  Graph graph_;
};

}  // namespace mm_chatterbox
