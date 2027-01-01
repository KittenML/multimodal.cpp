// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/tinypar.rs).
#include "paragraphs.h"

#include "host.h"
#include "text.h"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>

namespace tinyasr {
namespace {

using std::u32string;

constexpr size_t kBuckets = 8192, kEmbed = 64, kLangEmbed = 16, kScalars = 15;
constexpr size_t kIn = kEmbed * 3 + kScalars + kLangEmbed, kDim = 160, kHeads = 4, kHead = kDim / kHeads, kHidden = 320;
constexpr size_t kLayers = 4, kPositions = 64;
// A recording shorter than this gets no breaks; a paragraph is at least two sentences and 180 characters; the
// paragraph threshold is at least 0.50 (the publisher's: the raw one splits twice as often).
constexpr size_t kMinChars = 300, kMinSentences = 2, kMinBlock = 180;
constexpr float kBalanced = 0.50f;

// Q4_0 as ggml lays it out: per 32 values an fp16 scale and 16 bytes, value i low and value 16 + i high, plus 8.
void from_q4_0(const uint8_t* data, std::vector<float>& out) {
  for (size_t b = 0; b * 32 < out.size(); ++b, data += 18) {
    ggml_fp16_t half;
    std::memcpy(&half, data, sizeof(half));
    const float scale = ggml_fp16_to_fp32(half);
    for (size_t i = 0; i < 16; ++i) {
      out[b * 32 + i] = static_cast<float>((data[2 + i] & 15) - 8) * scale;
      out[b * 32 + 16 + i] = static_cast<float>((data[2 + i] >> 4) - 8) * scale;
    }
  }
}

float gelu(float x) { return 0.5f * x * (1.f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }

void layer_norm(const float* x, const std::vector<float>& w, const std::vector<float>& b, float* out) {
  const size_t d = w.size();
  float mean = 0, var = 0;
  for (size_t i = 0; i < d; ++i) mean += x[i];
  mean /= static_cast<float>(d);
  for (size_t i = 0; i < d; ++i) var += (x[i] - mean) * (x[i] - mean);
  const float scale = 1.f / std::sqrt(var / static_cast<float>(d) + 1e-5f);
  for (size_t i = 0; i < d; ++i) out[i] = (x[i] - mean) * scale * w[i] + b[i];
}

// rows x k times the weights (n x k, one row per output), plus the bias.
std::vector<float> linear(const std::vector<float>& x, size_t rows, const std::vector<float>& w, const std::vector<float>& b) {
  const size_t n = b.size(), k = w.size() / n;
  std::vector<float> out(rows * n);
  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < n; ++j) out[r * n + j] = dot(w.data() + j * k, x.data() + r * k, k) + b[j];
  }
  return out;
}

uint32_t fnv1a(const std::string& bytes) {
  uint32_t h = 2166136261u;
  for (const char c : bytes) h = (h ^ static_cast<unsigned char>(c)) * 16777619u;
  return h;
}

bool cjk(char32_t c) {
  return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF);
}

u32string lower(const u32string& s) {
  u32string out;
  for (const char32_t c : s) out += lowercase_of(c);
  return out;
}

u32string trim(const u32string& s) {
  size_t a = 0, b = s.size();
  while (a < b && is_space(s[a])) ++a;
  while (b > a && is_space(s[b - 1])) --b;
  return s.substr(a, b - a);
}

// The character 4-grams (2-grams of Chinese, Japanese and Korean) of a sentence's start.
std::set<u32string> grams(const std::string& sentence) {
  const u32string text = lower(trim(from_utf8(sentence)));
  const u32string head = text.substr(0, 220);
  const size_t n = std::any_of(head.begin(), head.end(), cjk) ? 2 : 4;
  std::set<u32string> out;
  if (head.size() < n) {
    if (!text.empty()) out.insert(text);
    return out;
  }
  for (size_t i = 0; i + n <= head.size(); ++i) out.insert(head.substr(i, n));
  return out;
}

std::set<u32string> word_set(const std::string& sentence) {
  std::set<u32string> out;
  u32string word;
  for (const char32_t c : lower(from_utf8(sentence)) + U' ') {
    if (is_alphanumeric(c) || c == U'_') {
      word += c;
    } else {
      if (word.size() >= 3) out.insert(word);
      word.clear();
    }
  }
  return out;
}

float jaccard(const std::set<u32string>& a, const std::set<u32string>& b) {
  if (a.empty() || b.empty()) return 0.f;
  size_t both = 0;
  for (const u32string& x : a) both += b.count(x);
  return static_cast<float>(both) / static_cast<float>(a.size() + b.size() - both);
}

bool starts_lowercase(const std::string& s) {
  for (const char32_t c : from_utf8(s)) {
    if (is_alphabetic(c)) return is_lowercase(c);
  }
  return false;
}

bool sentence_end(const std::string& s) {
  u32string t = from_utf8(s);
  while (!t.empty() && u32string(U"\"'\u00bb\u201d)]").find(t.back()) != u32string::npos) t.pop_back();
  if (t.empty() || t.ends_with(U"...") || t.back() == U'\u2026') return false;
  return u32string(U".!?\u3002\uff1f\uff01\u061f\u0964\u0965\u17d4\u17d5\u104b\u1362\u0589\u06d4\u0f0d").find(t.back()) != u32string::npos;
}

std::string join_words(const std::vector<Word>& words) {
  std::string out;
  for (size_t i = 0; i < words.size(); ++i) {
    if (is_break(words[i])) continue;
    if (i > 0 && !words[i].join && !out.empty()) out += ' ';
    out += words[i].text;
  }
  return out;
}

size_t length(const std::string& s) { return from_utf8(s).size(); }

// A break of kind 1 or 2 before the sentence, and the sentence.
void put(std::vector<Word>& out, std::vector<Word> sentence, int kind) {
  if (kind) {
    out.push_back({kind == 2 ? "\n\n" : "\n", sentence.front().start, sentence.front().start, true});
    sentence.front().join = true;
  }
  out.insert(out.end(), sentence.begin(), sentence.end());
}

}  // namespace

bool is_break(const Word& w) { return w.text == "\n" || w.text == "\n\n"; }

ParagraphModel::ParagraphModel(const std::string& path) {
  ggml_context* data = nullptr;
  const std::unique_ptr<gguf_context, void (*)(gguf_context*)> file(gguf_init_from_file(path.c_str(), {false, &data}), gguf_free);
  const std::unique_ptr<ggml_context, void (*)(ggml_context*)> guard(data, ggml_free);
  if (!file) throw std::runtime_error("cannot read the paragraph file " + path);
  const auto key = [&](const char* name) {
    const int64_t at = gguf_find_key(file.get(), name);
    if (at < 0) throw std::runtime_error(path + " is not a TinyASR paragraph file");
    return at;
  };
  const int64_t langs = key("tinyasr_para.languages");
  for (size_t i = 0; i < gguf_get_arr_n(file.get(), langs); ++i) languages_.emplace_back(gguf_get_arr_str(file.get(), langs, i));
  tau_line_ = std::clamp(gguf_get_val_f32(file.get(), key("tinyasr_para.tau_line")), 0.05f, 0.95f);
  tau_paragraph_ = std::clamp(gguf_get_val_f32(file.get(), key("tinyasr_para.tau_paragraph")), 0.05f, 0.95f);
  for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
    const ggml_tensor* t = ggml_get_tensor(data, gguf_get_tensor_name(file.get(), i));
    std::vector<float>& x = weights_[t->name];
    x.resize(static_cast<size_t>(ggml_nelements(t)));
    if (t->type == GGML_TYPE_F32) {
      std::memcpy(x.data(), t->data, x.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
      ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(t->data), x.data(), ggml_nelements(t));
    } else if (t->type == GGML_TYPE_Q4_0) {
      from_q4_0(static_cast<const uint8_t*>(t->data), x);
    } else {
      throw std::runtime_error("bad paragraph file: " + std::string(t->name));
    }
  }
  // every size checked once, so that a wrong file fails at load
  const auto norm = [this](const std::string& name, size_t size) {
    weight(name + ".weight", size);
    weight(name + ".bias", size);
  };
  const auto matrix = [this](const std::string& weights, const std::string& bias, size_t in, size_t out) {
    weight(weights, in * out);
    weight(bias, out);
  };
  const auto wide = [this](const std::string& name) {  // a layer as wide as its bias
    const auto it = weights_.find(name);
    if (it == weights_.end() || it->second.empty()) throw std::runtime_error("bad paragraph file: " + name);
    return it->second.size();
  };
  weight("emb.weight", kBuckets * kEmbed);
  weight("lang_emb.weight", languages_.size() * kLangEmbed);
  weight("pos_emb.weight", kPositions * kDim);
  matrix("in_proj.0.weight", "in_proj.0.bias", kIn, kDim);
  norm("in_proj.1", kDim);
  for (size_t layer = 0; layer < kLayers; ++layer) {
    const std::string p = "encoder.layers." + std::to_string(layer) + ".";
    norm(p + "norm1", kDim);
    norm(p + "norm2", kDim);
    matrix(p + "self_attn.in_proj_weight", p + "self_attn.in_proj_bias", kDim, 3 * kDim);
    matrix(p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias", kDim, kDim);
    const size_t inner = wide(p + "linear1.bias");
    matrix(p + "linear1.weight", p + "linear1.bias", kDim, inner);
    matrix(p + "linear2.weight", p + "linear2.bias", inner, kDim);
  }
  norm("head.0", 2 * kDim);
  const size_t inner = wide("head.1.bias");
  matrix("head.1.weight", "head.1.bias", 2 * kDim, inner);
  matrix("head.3.weight", "head.3.bias", inner, 3);
}

const std::vector<float>& ParagraphModel::weight(const std::string& name, size_t size) const {
  const auto it = weights_.find(name);
  if (it == weights_.end() || it->second.size() != size) throw std::runtime_error("bad paragraph file: " + name);
  return it->second;
}

// The mean embedding of the hashed character 3-grams (2-grams of CJK) of a padded, lowercased text.
void ParagraphModel::embed(const u32string& text, float* out) const {
  const std::vector<float>& table = weights_.at("emb.weight");
  const u32string padded = U" " + lower(trim(text)) + U" ";
  const size_t n = std::any_of(padded.begin(), padded.end(), cjk) ? 2 : 3;
  const size_t count = padded.size() < n ? 1 : padded.size() - n + 1;
  std::fill(out, out + kEmbed, 0.f);
  for (size_t i = 0; i < count; ++i) {
    const size_t bucket = fnv1a(to_utf8(padded.substr(i, n))) % kBuckets;
    for (size_t j = 0; j < kEmbed; ++j) out[j] += table[bucket * kEmbed + j];
  }
  for (size_t j = 0; j < kEmbed; ++j) out[j] /= static_cast<float>(count);
}

std::vector<std::array<float, 3>> ParagraphModel::probabilities(const std::vector<std::string>& sentences,
                                                                const std::string& lang) const {
  const size_t n = sentences.size();
  if (n == 0) return {};
  size_t id = 0;  // "unk"
  const std::string base = lang.substr(0, lang.find_first_of("-_"));
  for (size_t i = 0; i < languages_.size(); ++i) {
    if (languages_[i] == base) {
      id = i;
      break;
    }
  }
  std::vector<std::set<u32string>> chars, words;
  for (const std::string& s : sentences) chars.push_back(grams(s)), words.push_back(word_set(s));

  std::vector<float> features(n * kIn, 0.f);
  const std::vector<float>& lang_table = weights_.at("lang_emb.weight");
  for (size_t i = 0; i < n; ++i) {
    const u32string s = from_utf8(sentences[i]);
    float* f = features.data() + i * kIn;
    embed(s.substr(0, 24), f);
    embed(s.substr(0, 220), f + kEmbed);
    embed(s.size() > 20 ? s.substr(s.size() - 20) : s, f + 2 * kEmbed);

    size_t count = 0;
    for (size_t k = 0; k < s.size(); ++k) count += !is_space(s[k]) && (k == 0 || is_space(s[k - 1]));
    const char32_t last = s.empty() ? U' ' : s.back(), first = s.empty() ? U' ' : s.front();
    float previous2 = 0.f, previous3 = 0.f;
    if (i >= 2) {
      std::set<u32string> both = chars[i - 1];
      both.insert(chars[i - 2].begin(), chars[i - 2].end());
      previous2 = jaccard(both, chars[i]);
    } else if (i == 1) {
      previous2 = jaccard(chars[0], chars[1]);
    }
    if (i > 0) {
      std::set<u32string> both;
      for (size_t k = i > 3 ? i - 3 : 0; k < i; ++k) both.insert(chars[k].begin(), chars[k].end());
      previous3 = jaccard(both, chars[i]);
    }
    float* sc = f + 3 * kEmbed;
    sc[0] = std::log(1.f + static_cast<float>(s.size())) / 5.f;
    sc[1] = std::log(1.f + static_cast<float>(count)) / 4.f;
    sc[2] = last == U'?' || last == U'\u061f' || last == U'\uff1f';
    sc[3] = last == U'!' || last == U'\uff01';
    sc[4] = last == U':';
    sc[5] = s.ends_with(U"...") || s.ends_with(U"\u2026");
    sc[6] = std::any_of(s.begin(), s.end(), [](char32_t c) { return c >= U'0' && c <= U'9'; });
    sc[7] = u32string(U"\"'\u00ab\u201c\u2014-").find(first) != u32string::npos;
    sc[8] = i > 0 ? jaccard(chars[i - 1], chars[i]) : 0.f;
    sc[9] = previous2;
    sc[10] = previous3;
    sc[11] = i + 1 < n ? jaccard(chars[i], chars[i + 1]) : 0.f;
    sc[12] = i > 0 ? jaccard(words[i - 1], words[i]) : 0.f;
    // sc[13], sc[14]: the pause before the sentence and whether it is known; the publisher gives none
    std::copy_n(lang_table.data() + id * kLangEmbed, kLangEmbed, f + 3 * kEmbed + kScalars);
  }

  const auto w = [this](const std::string& name) -> const std::vector<float>& { return weights_.at(name); };
  const std::vector<float> in = linear(features, n, w("in_proj.0.weight"), w("in_proj.0.bias"));
  std::vector<float> h(n * kDim), norm(n * kDim);
  const std::vector<float>& positions = w("pos_emb.weight");
  for (size_t i = 0; i < n; ++i) {
    float* row = h.data() + i * kDim;
    layer_norm(in.data() + i * kDim, w("in_proj.1.weight"), w("in_proj.1.bias"), row);
    const size_t at = std::min(i, kPositions - 1);
    for (size_t d = 0; d < kDim; ++d) row[d] = gelu(row[d]) + positions[at * kDim + d];
  }
  for (size_t layer = 0; layer < kLayers; ++layer) {
    const std::string p = "encoder.layers." + std::to_string(layer) + ".";
    for (size_t i = 0; i < n; ++i) layer_norm(h.data() + i * kDim, w(p + "norm1.weight"), w(p + "norm1.bias"), norm.data() + i * kDim);
    const std::vector<float> qkv = linear(norm, n, w(p + "self_attn.in_proj_weight"), w(p + "self_attn.in_proj_bias"));
    std::vector<float> attended(n * kDim, 0.f), scores(n);
    for (size_t head = 0; head < kHeads; ++head) {
      const size_t at = head * kHead;
      for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
          scores[j] = dot(qkv.data() + i * 3 * kDim + at, qkv.data() + j * 3 * kDim + kDim + at, kHead) /
                      std::sqrt(static_cast<float>(kHead));
        }
        softmax(scores.data(), n);
        for (size_t j = 0; j < n; ++j) {
          const float* v = qkv.data() + j * 3 * kDim + 2 * kDim + at;
          for (size_t d = 0; d < kHead; ++d) attended[i * kDim + at + d] += scores[j] * v[d];
        }
      }
    }
    const std::vector<float> out = linear(attended, n, w(p + "self_attn.out_proj.weight"), w(p + "self_attn.out_proj.bias"));
    for (size_t k = 0; k < h.size(); ++k) h[k] += out[k];
    for (size_t i = 0; i < n; ++i) layer_norm(h.data() + i * kDim, w(p + "norm2.weight"), w(p + "norm2.bias"), norm.data() + i * kDim);
    std::vector<float> mid = linear(norm, n, w(p + "linear1.weight"), w(p + "linear1.bias"));
    for (float& v : mid) v = gelu(v);
    const std::vector<float> back = linear(mid, n, w(p + "linear2.weight"), w(p + "linear2.bias"));
    for (size_t k = 0; k < h.size(); ++k) h[k] += back[k];
  }
  // the head reads each sentence with the one before it
  std::vector<float> pairs(n * 2 * kDim), pair(2 * kDim);
  for (size_t i = 0; i < n; ++i) {
    std::copy_n(h.data() + (i > 0 ? i - 1 : 0) * kDim, kDim, pair.data());
    std::copy_n(h.data() + i * kDim, kDim, pair.data() + kDim);
    layer_norm(pair.data(), w("head.0.weight"), w("head.0.bias"), pairs.data() + i * 2 * kDim);
  }
  std::vector<float> mid = linear(pairs, n, w("head.1.weight"), w("head.1.bias"));
  for (float& v : mid) v = gelu(v);
  const std::vector<float> logits = linear(mid, n, w("head.3.weight"), w("head.3.bias"));
  std::vector<std::array<float, 3>> probs(n);
  for (size_t i = 0; i < n; ++i) {
    std::copy_n(logits.data() + 3 * i, 3, probs[i].begin());
    softmax(probs[i].data(), 3);
  }
  return probs;
}

std::vector<std::vector<Word>> split_sentences(const std::vector<Word>& words) {
  std::vector<const Word*> said;
  for (const Word& w : words) {
    if (!is_break(w)) said.push_back(&w);
  }
  std::vector<std::vector<Word>> out;
  std::vector<Word> sentence;
  for (size_t i = 0; i < said.size(); ++i) {
    sentence.push_back(*said[i]);
    if (sentence_end(said[i]->text) && !(i + 1 < said.size() && starts_lowercase(said[i + 1]->text))) {
      out.push_back(std::move(sentence));
      sentence.clear();
    }
  }
  if (!sentence.empty()) out.push_back(std::move(sentence));
  return out;
}

std::vector<std::string> sentence_texts(const std::vector<Word>& words) {
  std::vector<std::string> out;
  for (const std::vector<Word>& s : split_sentences(words)) {
    std::string text = join_words(s);
    if (!text.empty()) out.push_back(std::move(text));
  }
  return out;
}

std::vector<Word> ParagraphState::format(const ParagraphModel& model, const std::vector<Word>& words,
                                         const std::vector<std::string>& lookahead, const std::string& lang) {
  std::vector<std::vector<Word>> sentences = split_sentences(words);
  std::vector<std::string> texts;
  for (const std::vector<Word>& s : sentences) texts.push_back(join_words(s));
  const float tau = std::max(model.paragraph_threshold(), kBalanced);
  std::vector<Word> out;
  for (size_t si = 0; si < sentences.size(); ++si) {
    std::vector<Word>& sentence = sentences[si];
    const std::string& text = texts[si];
    if (text.empty()) {
      put(out, std::move(sentence), 0);
      continue;
    }
    const bool ends = sentence_end(sentence.back().text);
    const size_t chars = length(text);
    total_ += chars;
    if (history_.empty()) {
      history_.push_back(text);
      sentences_ = 1, chars_ = chars, ended_ = ends;
      put(out, std::move(sentence), 0);
      continue;
    }
    // never a break inside a sentence: a piece cut short, or a lowercase start, goes on with the sentence before
    if (!ended_ || starts_lowercase(text)) {
      std::string& last = history_.back();
      if (!sentence.front().join && !last.empty()) last += ' ';
      last += text;
      chars_ += chars, ended_ = ends;
      put(out, std::move(sentence), 0);
      continue;
    }
    while (history_.size() >= 44) history_.erase(history_.begin());
    const size_t current = history_.size();
    history_.push_back(text);
    ended_ = ends;
    if (total_ < kMinChars) {
      ++sentences_, chars_ += chars;
      put(out, std::move(sentence), 0);
      continue;
    }
    std::vector<std::string> context = history_;
    for (size_t k = si + 1; k < texts.size(); ++k) {
      if (!texts[k].empty() && context.size() < kPositions) context.push_back(texts[k]);
    }
    for (const std::string& next : lookahead) {
      if (!next.empty() && context.size() < kPositions) context.push_back(next);
    }
    const std::array<float, 3> p = model.probabilities(context, lang)[current];
    int kind = p[1] >= model.line_threshold() && p[1] >= p[2] ? 1 : p[2] >= tau ? 2 : 0;
    if (kind == 2 && (sentences_ < kMinSentences || chars_ < kMinBlock)) kind = 0;
    if (kind == 0 && sentences_ >= 8 && p[2] >= 0.22f) kind = 2;
    if (kind) sentences_ = 1, chars_ = chars;
    else ++sentences_, chars_ += chars;
    put(out, std::move(sentence), kind);
  }
  return out;
}

bool ParagraphState::reads_lookahead(const std::vector<Word>& words) const {
  bool first = history_.empty(), ended = ended_;
  size_t total = total_;
  for (const std::vector<Word>& sentence : split_sentences(words)) {
    const std::string text = join_words(sentence);
    if (text.empty()) continue;
    total += length(text);
    const bool merged = !first && (!ended || starts_lowercase(text));
    first = false;
    ended = sentence_end(sentence.back().text);
    if (!merged && total >= kMinChars) return true;
  }
  return false;
}

std::vector<Word> format_all(const ParagraphModel& model, const std::vector<Word>& words, const std::string& lang) {
  std::vector<std::vector<Word>> sentences = split_sentences(words);
  const size_t n = sentences.size();
  std::vector<std::string> texts;
  std::vector<size_t> chars;
  size_t total = 0;
  for (const std::vector<Word>& s : sentences) {
    texts.push_back(join_words(s));
    chars.push_back(length(texts.back()));
    total += chars.back();
  }
  std::vector<int> kinds(n, 0);
  if (n > 1 && total >= kMinChars) {
    // windows of up to 60 sentences, four of them shared
    std::vector<std::array<float, 3>> probs(n, {1.f, 0.f, 0.f});
    for (size_t start = 0; start < n; start += 56) {
      const size_t end = std::min(start + 60, n);
      const auto window = model.probabilities({texts.begin() + static_cast<std::ptrdiff_t>(start),
                                               texts.begin() + static_cast<std::ptrdiff_t>(end)}, lang);
      for (size_t k = start == 0 ? 1 : std::min<size_t>(4, window.size()); k < window.size(); ++k) probs[start + k] = window[k];
      if (end >= n) break;
    }
    const float tau = std::max(model.paragraph_threshold(), kBalanced);
    for (size_t i = 1; i < n; ++i) {
      if (probs[i][1] >= model.line_threshold() && probs[i][1] >= probs[i][2]) kinds[i] = 1;
      else if (probs[i][2] >= tau) kinds[i] = 2;
    }
    // no paragraph of one sentence or a few words
    size_t last = 0;
    for (size_t i = 1; i < n; ++i) {
      if (kinds[i] == 2) {
        size_t inside = 0;
        for (size_t k = last; k < i; ++k) inside += chars[k];
        if (i - last < kMinSentences || inside < kMinBlock) kinds[i] = 0;
        else last = i;
      } else if (kinds[i] == 1) {
        last = i;
      }
    }
    // a wall of eight sentences or more is split where a break is likeliest
    last = 0;
    for (size_t i = 1; i < n; ++i) {
      if (kinds[i]) {
        last = i;
        continue;
      }
      if (i - last < 8) continue;
      size_t best = last + 3;
      for (size_t j = last + 3; j <= std::min(i, n - 1); ++j) {
        if (probs[j][2] > probs[best][2]) best = j;
      }
      if (probs[best][2] >= 0.22f) {
        kinds[best] = 2;
        last = i = best;
      }
    }
  }
  std::vector<Word> out;
  for (size_t i = 0; i < n; ++i) put(out, std::move(sentences[i]), i > 0 ? kinds[i] : 0);
  return out;
}

}  // namespace tinyasr
