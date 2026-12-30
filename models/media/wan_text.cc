// umT5-XXL, Wan's text encoder, and its tokenizer (a SentencePiece unigram model), as the publisher runs them.
#include "wan_parts.h"

#include "../../tools/edge_wan_prompt_clean.hpp"

#include <gguf.h>
#include <unicode/normalizer2.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace vc::media {
namespace {

constexpr int kWidth = 4096, kHeads = 64, kHead = 64, kBuckets = 32, kMaxTokens = 512, kEnd = 1;
constexpr float kEpsilon = 1e-6f;

struct Vocabulary {
  std::unordered_map<std::string, std::pair<int, float>> pieces;
  size_t longest = 0;
  float unknown = 0;  // SentencePiece's score for a character in no piece: the lowest score - 10
  int unknown_id = -1;

  explicit Vocabulary(const std::filesystem::path& file) {
    const auto name = file.u8string();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(reinterpret_cast<const char*>(name.c_str()), {true, nullptr}), &gguf_free);
    if (!gguf) throw std::runtime_error("could not read the Wan tokenizer " + file.string());
    const auto tokens = gguf_find_key(gguf.get(), "tokenizer.ggml.tokens");
    const auto scores = gguf_find_key(gguf.get(), "tokenizer.ggml.scores");
    const auto types = gguf_find_key(gguf.get(), "tokenizer.ggml.token_type");
    if (tokens < 0 || scores < 0 || types < 0) throw std::runtime_error("no umT5 vocabulary in " + file.string());
    const auto count = gguf_get_arr_n(gguf.get(), tokens);
    if (gguf_get_arr_n(gguf.get(), scores) != count || gguf_get_arr_n(gguf.get(), types) != count)
      throw std::runtime_error("inconsistent umT5 vocabulary in " + file.string());
    const auto* score = static_cast<const float*>(gguf_get_arr_data(gguf.get(), scores));
    const auto* type = static_cast<const int32_t*>(gguf_get_arr_data(gguf.get(), types));
    for (size_t id = 0; id < count; ++id) {
      unknown = std::min(unknown, score[id] - 10);
      if (type[id] == 2) unknown_id = int(id);
      if (type[id] != 1 && type[id] != 4) continue;  // control, unknown and unused pieces are never matched in text
      std::string piece = gguf_get_arr_str(gguf.get(), tokens, id);
      longest = std::max(longest, piece.size());
      pieces.emplace(std::move(piece), std::make_pair(int(id), score[id]));
    }
    if (unknown_id < 0) throw std::runtime_error("the umT5 vocabulary has no unknown piece: " + file.string());
  }

  // The most probable split of one word into pieces (Viterbi).
  void split(const std::string& word, std::vector<int>& ids) const {
    const size_t size = word.size();
    std::vector<float> best(size + 1, -std::numeric_limits<float>::infinity());
    std::vector<std::pair<size_t, int>> from(size + 1);
    best[0] = 0;
    const auto boundary = [&](size_t i) { return i >= size || (static_cast<unsigned char>(word[i]) & 0xC0) != 0x80; };
    const auto reach = [&](size_t at, size_t end, float score, int id) {
      if (best[at] + score > best[end]) best[end] = best[at] + score, from[end] = {at, id};
    };
    for (size_t at = 0; at < size; ++at) {
      if (!boundary(at) || std::isinf(best[at])) continue;
      size_t character = 1;
      while (!boundary(at + character)) ++character;
      bool single = false;
      for (size_t length = 1; length <= std::min(longest, size - at); ++length) {
        if (!boundary(at + length)) continue;
        const auto found = pieces.find(word.substr(at, length));
        if (found == pieces.end()) continue;
        reach(at, at + length, found->second.second, found->second.first);
        single = single || length == character;
      }
      if (!single) reach(at, at + character, unknown, unknown_id);
    }
    std::vector<int> reversed;
    for (size_t at = size; at > 0; at = from[at].first) {
      const int id = from[at].second;
      if (id != unknown_id || reversed.empty() || reversed.back() != unknown_id) reversed.push_back(id);  // one for a run
    }
    ids.insert(ids.end(), reversed.rbegin(), reversed.rend());
  }
};

// The bucket of the distance `key - query`, as T5's bidirectional relative position bias counts it.
int bucket(int distance) {
  const int sign = distance > 0 ? kBuckets / 2 : 0;
  const int length = std::abs(distance), exact = kBuckets / 4;
  if (length < exact) return sign + length;
  const float position = std::log(float(length) / exact) / std::log(128.0f / exact);
  return sign + std::min(exact + int(position * exact), kBuckets / 2 - 1);
}

}  // namespace

struct Umt5::Impl {
  struct Layer {
    ggml_tensor *norm1, *q, *k, *v, *bias, *o, *norm2, *gate, *up, *down;
  };
  ggml_backend* backend;
  wan::Weights weights;
  std::unique_ptr<wan::Part> part;
  Vocabulary vocabulary;
  GpuScratch* scratch = nullptr;
  std::vector<Layer> layers;
  ggml_tensor* final_norm = nullptr;
  std::string embedding;

  Impl(const std::filesystem::path& file, const std::filesystem::path& tokenizer, ggml_backend* device,
       wan::Streaming streaming)
      : backend(device), weights(file, device), vocabulary(tokenizer) {
    // Two namings of the same tensors: llama.cpp's and transformers' (the FP32 and BF16 files).
    const bool llama = weights.contains("token_embd.weight");
    const std::string hf = "text_encoders.t5xxl.transformer.";
    embedding = llama ? "token_embd.weight" : hf + "shared.weight";
    for (int i = 0;; ++i) {
      const std::string block = "enc.blk." + std::to_string(i) + ".";
      const std::string layer = hf + "encoder.block." + std::to_string(i) + ".layer.";
      const auto name = [&](const char* a, const char* b) { return (llama ? block + a : layer + b) + ".weight"; };
      if (!weights.contains(name("attn_q", "0.SelfAttention.q"))) break;
      weights.block(i);
      const auto at = [&](const char* a, const char* b) { return weights.at(name(a, b)); };
      layers.push_back({at("attn_norm", "0.layer_norm"), at("attn_q", "0.SelfAttention.q"),
                        at("attn_k", "0.SelfAttention.k"), at("attn_v", "0.SelfAttention.v"),
                        at("attn_rel_b", "0.SelfAttention.relative_attention_bias"), at("attn_o", "0.SelfAttention.o"),
                        at("ffn_norm", "1.layer_norm"), at("ffn_gate", "1.DenseReluDense.wi_0"),
                        at("ffn_up", "1.DenseReluDense.wi_1"), at("ffn_down", "1.DenseReluDense.wo")});
    }
    if (layers.empty()) throw std::runtime_error("no umT5 layers in " + file.string());
    weights.block(-1);
    final_norm = weights.at(llama ? "enc.output_norm.weight" : hf + "encoder.final_layer_norm.weight");
    part = std::make_unique<wan::Part>(weights, device, streaming);
  }

  // Rows of the embedding, read on the host: the table stays in the file, not on the device.
  std::vector<float> embed(const std::vector<int>& ids) const {
    const auto& table = weights.source(embedding);
    const auto row = ggml_row_size(table.type, kWidth);
    std::vector<float> result(ids.size() * kWidth);
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] < 0 || ids[i] >= table.shape[1]) throw std::runtime_error("umT5 token id out of range");
      const auto* from = table.data + size_t(ids[i]) * row;
      if (table.type == GGML_TYPE_F32) std::memcpy(&result[i * kWidth], from, row);
      else ggml_get_type_traits(table.type)->to_float(from, &result[i * kWidth], kWidth);
    }
    return result;
  }
};

Umt5::Umt5(const std::filesystem::path& file, const std::filesystem::path& tokenizer, ggml_backend* backend,
           wan::Streaming streaming)
    : impl_(std::make_unique<Impl>(file, tokenizer, backend, streaming)) {}
Umt5::~Umt5() = default;
void Umt5::load() { impl_->part->load(); }
void Umt5::unload() { impl_->part->unload(); }

std::vector<int> Umt5::tokenize(const std::string& prompt) const {
  UErrorCode status = U_ZERO_ERROR;
  // The publisher's cleaning ends in NFC (ftfy); its tokenizer only collapses runs of spaces.
  const auto* nfc = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status)) throw std::runtime_error("ICU NFC is not available");
  std::string text;
  nfc->normalize(icu::UnicodeString::fromUTF8(wan_prompt::clean(prompt)), status).toUTF8String(text);
  if (U_FAILURE(status)) throw std::runtime_error("could not normalise the prompt");
  std::vector<int> ids;
  // Each word starts with the piece marker U+2581 and is split on its own, as transformers' fast tokenizer does.
  for (size_t at = 0; at < text.size() && ids.size() < kMaxTokens;) {
    const size_t start = text.find_first_not_of(' ', at);
    if (start == std::string::npos) break;
    at = std::min(text.find(' ', start), text.size());
    impl_->vocabulary.split("\xE2\x96\x81" + text.substr(start, at - start), ids);
  }
  if (ids.size() > kMaxTokens - 1) ids.resize(kMaxTokens - 1);
  ids.push_back(kEnd);
  return ids;
}

std::vector<float> Umt5::encode(const std::vector<int>& ids, GpuScratch& scratch) {
  const int64_t n = int64_t(ids.size());
  wan::Graph g;
  auto* c = g.context.get();
  auto* x = wan::input(c, GGML_TYPE_F32, kWidth, n);
  auto* buckets = wan::input(c, GGML_TYPE_I32, n * n);
  // The BF16 file holds vectors in BF16 too, which GGML cannot combine with FP32 rows.
  const auto wide = [&](ggml_tensor* t) { return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32); };
  const auto norm = [&](ggml_tensor* value, ggml_tensor* weight) {
    return ggml_mul(c, ggml_rms_norm(c, value, kEpsilon), wide(weight));
  };
  auto* h = x;
  for (const auto& layer : impl_->layers) {
    auto* normed = norm(h, layer.norm1);
    const auto heads = [&](ggml_tensor* weight) {  // [kHead, tokens, kHeads]
      auto* out = ggml_reshape_3d(c, ggml_mul_mat(c, weight, normed), kHead, kHeads, n);
      return ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
    };
    // [keys, queries, heads]; T5 does not divide the scores by the square root of the head width.
    auto* scores = ggml_mul_mat(c, heads(layer.k), heads(layer.q));
    auto* bias = ggml_reshape_3d(c, wide(ggml_get_rows(c, layer.bias, buckets)), kHeads, n, n);
    scores = ggml_add(c, scores, ggml_cont(c, ggml_permute(c, bias, 2, 0, 1, 3)));
    auto* values = ggml_cont(c, ggml_permute(c, heads(layer.v), 1, 0, 2, 3));
    auto* out = ggml_mul_mat(c, values, ggml_soft_max(c, scores));
    out = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), kWidth, n);
    h = ggml_add(c, h, ggml_mul_mat(c, layer.o, out));
    auto* second = norm(h, layer.norm2);
    auto* gated = ggml_mul(c, ggml_gelu(c, ggml_mul_mat(c, layer.gate, second)), ggml_mul_mat(c, layer.up, second));
    // GGML rounds these to FP16 to multiply with FP16 weights, and they pass FP16's largest number: the whole
    // embedding turns into NaN on a long prompt.
    const bool half = layer.down->type == GGML_TYPE_F16;
    auto* fed = ggml_mul_mat(c, layer.down, half ? ggml_scale(c, gated, 1.0f / 32) : gated);
    h = ggml_add(c, h, half ? ggml_scale(c, fed, 32) : fed);
  }
  auto* result = norm(h, impl_->final_norm);
  ggml_set_output(result);
  ggml_build_forward_expand(g.graph, result);
  impl_->part->prepare(g, scratch);

  const auto embedded = impl_->embed(ids);
  wan::set(x, embedded.data());
  std::vector<int32_t> distances(size_t(n * n));
  for (int64_t query = 0; query < n; ++query)
    for (int64_t key = 0; key < n; ++key) distances[size_t(key + n * query)] = bucket(int(key - query));
  wan::set(buckets, distances.data());
  impl_->part->compute(g, scratch);
  return wan::get(result);
}

}  // namespace vc::media
