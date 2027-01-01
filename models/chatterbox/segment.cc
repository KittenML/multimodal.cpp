#include "segment.h"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "unicode.h"

namespace mm_chatterbox {
namespace {

// pkuseg's keyword_rename, then its number and letter classes. ASCII letters stay themselves: its list of letters
// holds only the full-width ones.
std::string normalized(char32_t c) {
  constexpr std::u32string_view kKeywords = U"-._,|/*:";
  constexpr std::u32string_view kNumbers = U"0123456789.几二三四五六七八九十千万亿兆零１２３４５６７８９０％";
  constexpr std::u32string_view kLetters =
      U"ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｇｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ／・－";
  if (kKeywords.find(c) != std::u32string_view::npos) return "&";
  if (kNumbers.find(c) != std::u32string_view::npos) return "**Num";
  if (kLetters.find(c) != std::u32string_view::npos) return "**Letter";
  return encode_utf8(std::u32string(1, c));
}

}  // namespace

Segmenter::Segmenter(const std::filesystem::path& path) {
  ggml_context* data = nullptr;
  gguf_init_params params{/*no_alloc=*/false, &data};
  const auto name = path.u8string();
  gguf_context* gguf = gguf_init_from_file(reinterpret_cast<const char*>(name.c_str()), params);
  const auto release = [&] {
    if (gguf) gguf_free(gguf);
    if (data) ggml_free(data);
  };
  const auto tensor = [&](const char* key, ggml_type type) {
    ggml_tensor* t = data ? ggml_get_tensor(data, key) : nullptr;
    if (!t || t->type != type) {
      release();
      throw std::runtime_error("Chatterbox: the Chinese word segmenter file is missing or damaged");
    }
    return t;
  };
  const auto text = [&](const char* key) {
    const ggml_tensor* t = tensor(key, GGML_TYPE_I8);
    return std::string(static_cast<const char*>(t->data), ggml_nbytes(t));
  };
  feature_text_ = text("features");
  unigram_text_ = text("unigram");
  word_text_ = text("dictionary");
  const ggml_tensor* weights = tensor("weights", GGML_TYPE_F64);
  const auto* values = static_cast<const double*>(weights->data);
  weights_.assign(values, values + ggml_nelements(weights));
  const auto tags = gguf_find_key(gguf, "pkuseg.tags");
  if (tags >= 0 && gguf_get_arr_n(gguf, tags) == size_t{kTags})
    for (int i = 0; i < kTags; ++i) begins_[i] = gguf_get_arr_str(gguf, tags, i)[0] == 'B';
  release();

  const auto lines = [](std::string_view all, const auto& add) {
    for (size_t from = 0; from <= all.size();) {
      const size_t to = std::min(all.find('\n', from), all.size());
      add(all.substr(from, to - from));
      from = to + 1;
    }
  };
  features_.reserve(std::count(feature_text_.begin(), feature_text_.end(), '\n') + 1);
  lines(feature_text_, [&](std::string_view feature) { features_.emplace(feature, static_cast<int>(features_.size())); });
  lines(unigram_text_, [&](std::string_view word) { unigrams_.insert(word); });
  lines(word_text_, [&](std::string_view word) { words_.insert(word); });
  if (weights_.size() != kTags * (features_.size() + kTags) || std::none_of(begins_.begin(), begins_.end(), [](bool b) { return b; }))
    throw std::runtime_error("Chatterbox: the Chinese word segmenter file is damaged");
}

std::vector<std::u32string> Segmenter::decode(const std::u32string& piece) const {
  const int n = static_cast<int>(piece.size());
  std::vector<std::string> nodes;
  nodes.reserve(n);
  for (const char32_t c : piece) nodes.push_back(normalized(c));

  // pkuseg's get_slice_str: `length` characters from `start`, or nothing when they are not all there.
  const auto slice = [&](int start, int length) {
    std::string out;
    if (start < 0 || start >= n || start + length > n) return out;
    for (int i = start; i < start + length; ++i) out += nodes[i];
    return out;
  };
  constexpr int kShortest = 2, kLongest = 6;  // dictionary words that make features

  std::vector<std::array<double, kTags>> node(n);
  std::string feature;
  for (int i = 0; i < n; ++i) {
    auto& score = node[i];
    score.fill(0);
    const auto add = [&](int index) {
      for (int t = 0; t < kTags; ++t) score[t] += weights_[static_cast<size_t>(index) * kTags + t];
    };
    const auto have = [&](std::initializer_list<std::string_view> parts) {
      feature.clear();
      for (const auto part : parts) feature += part;
      const auto found = features_.find(feature);
      if (found != features_.end()) add(found->second);
    };
    const std::string& c = nodes[i];
    add(0);  // "$$", which every position has
    have({"c.", c});
    if (i > 0) {
      have({"c-1.", nodes[i - 1]});
      have({"c-1c.", nodes[i - 1], ".", c});
    }
    if (i + 1 < n) {
      have({"c1.", nodes[i + 1]});
      have({"cc1.", c, ".", nodes[i + 1]});
    }
    if (i > 1) {
      have({"c-2.", nodes[i - 2]});
      have({"c-2c-1.", nodes[i - 2], ".", nodes[i - 1]});
    }
    if (i + 2 < n) have({"c2.", nodes[i + 2]});

    // The words ending at, starting at, ending before and starting after this character, longest first.
    std::array<std::string, kLongest - kShortest + 1> ending, starting, before, after;
    const auto word = [&](int start, int length) {
      std::string out = slice(start, length);
      if (out.empty() || !unigrams_.count(out)) out = "**noWord";
      return out;
    };
    for (int length = kLongest, k = 0; length >= kShortest; --length, ++k) {
      ending[k] = word(i - length + 1, length);
      starting[k] = word(i, length);
      before[k] = word(i - length, length);
      after[k] = word(i + 1, length);
    }
    for (const auto& w : ending)
      if (w != "**noWord") have({"w-1.", w});
    for (const auto& w : starting)
      if (w != "**noWord") have({"w1.", w});
    for (const auto& left : before)
      for (const auto& right : starting) have({"ww.l.", left, "*", right});
    for (const auto& left : ending)
      for (const auto& right : after) have({"ww.r.", left, "*", right});
  }

  // Viterbi from the last character to the first, as pkuseg runs it: a later next tag wins a tie, an earlier first tag,
  // and every transition carries an extra 1.0. Near-ties are common in text the model does not know (kana), so the sums
  // are the publisher's to the last bit: its F64 weights, added in its order.
  const double* transition = weights_.data() + features_.size() * kTags;
  std::vector<std::array<double, kTags>> best(n);
  std::vector<std::array<int, kTags>> next(n);
  best[n - 1] = node[n - 1];
  for (int i = n - 2; i >= 0; --i)
    for (int t = 0; t < kTags; ++t)
      for (int u = 0; u < kTags; ++u) {
        const double score = best[i + 1][u] + node[i][t] + (1.0 + transition[u * kTags + t]);
        if (u == 0 || score >= best[i][t]) best[i][t] = score, next[i][t] = u;
      }
  int tag = static_cast<int>(std::max_element(best[0].begin(), best[0].end()) - best[0].begin());

  std::vector<std::u32string> words;
  for (int i = 0; i < n; ++i) {
    if (i) tag = next[i - 1][tag];
    if (i == 0 || begins_[tag]) words.emplace_back();
    words.back().push_back(piece[i]);
  }
  return words;
}

// pkuseg's Postprocesser: neighbouring words that together are a listed word become one, longest runs first, unless each
// of them is listed by itself.
void Segmenter::merge(std::vector<std::u32string>& words) const {
  const auto listed = [&](const std::u32string& word) { return words_.count(encode_utf8(word)) > 0; };
  for (size_t m = 7; m >= 2; --m) {
    for (size_t i = 0; i + m <= words.size(); ++i) {
      std::u32string merged;
      for (size_t k = i; k < i + m; ++k) merged += words[k];
      if (!listed(merged) || std::all_of(words.begin() + i, words.begin() + i + m, listed)) continue;
      words.erase(words.begin() + i + 1, words.begin() + i + m);
      words[i] = std::move(merged);
    }
  }
}

std::vector<std::u32string> Segmenter::cut(const std::u32string& piece) const {
  if (piece.empty()) return {};
  std::vector<std::u32string> words = decode(piece);
  merge(words);
  return words;
}

}  // namespace mm_chatterbox
