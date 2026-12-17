#include "word_timing.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace mm_cohere_asr {
namespace {

using Json = nlohmann::json;

struct CodeRange {
  char32_t first;
  char32_t last;
};
struct FoldRule {
  char32_t first;
  char32_t last;
  int stride;
  int delta;
};
struct FoldExpansion {
  char32_t code;
  std::array<char32_t, 3> folded;
};

#include "text_tables.inc"

constexpr std::string_view kWordStart = "\xE2\x96\x81";  // U+2581, SentencePiece's word-start marker

template <size_t N>
bool in_ranges(const CodeRange (&ranges)[N], char32_t code) {
  const auto* it = std::upper_bound(std::begin(ranges), std::end(ranges), code,
                                    [](char32_t value, const CodeRange& range) { return value < range.first; });
  return it != std::begin(ranges) && code <= (it - 1)->last;
}

bool is_digit(char32_t code) { return in_ranges(kDigitRanges, code); }

// Python's str.isspace, which is the alignment normalizer's [\s\x1C-\x1F].
bool is_space(char32_t code) {
  return (code >= 0x09 && code <= 0x0D) || (code >= 0x1C && code <= 0x20) || code == 0x85 || code == 0xA0 ||
         code == 0x1680 || (code >= 0x2000 && code <= 0x200A) || code == 0x2028 || code == 0x2029 ||
         code == 0x202F || code == 0x205F || code == 0x3000;
}

// Han ideographs and kana, sorted by code point; text in them is written without spaces.
constexpr CodeRange kHanAndKana[] = {{0x3040, 0x30FF},   {0x31F0, 0x31FF},   {0x3400, 0x4DBF},
                                     {0x4E00, 0x9FFF},   {0xF900, 0xFAFF},   {0xFF66, 0xFF9F},
                                     {0x20000, 0x2A6DF}, {0x2A700, 0x2CEAF}, {0x2F800, 0x2FA1F}};

// Decodes UTF-8, mapping each invalid byte to U+FFFD.
std::u32string decode_utf8(std::string_view text) {
  std::u32string codes;
  codes.reserve(text.size());
  for (size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    const int length = lead < 0x80 ? 1 : (lead >> 5) == 6 ? 2 : (lead >> 4) == 14 ? 3 : (lead >> 3) == 30 ? 4 : 0;
    char32_t code = length == 1 ? lead : length == 2 ? lead & 0x1F : length == 3 ? lead & 0x0F : lead & 0x07;
    bool valid = length > 0 && i + length <= text.size();
    for (int k = 1; valid && k < length; ++k) {
      const auto next = static_cast<unsigned char>(text[i + k]);
      valid = (next & 0xC0) == 0x80;
      code = (code << 6) | (next & 0x3F);
    }
    if (!valid) {
      codes.push_back(0xFFFD);
      ++i;
      continue;
    }
    codes.push_back(code);
    i += length;
  }
  return codes;
}

void append_utf8(std::string& out, char32_t code) {
  if (code < 0x80) {
    out += static_cast<char>(code);
  } else if (code < 0x800) {
    out += static_cast<char>(0xC0 | (code >> 6));
    out += static_cast<char>(0x80 | (code & 0x3F));
  } else if (code < 0x10000) {
    out += static_cast<char>(0xE0 | (code >> 12));
    out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (code & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (code >> 18));
    out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (code & 0x3F));
  }
}

std::string encode_utf8(std::u32string_view text) {
  std::string out;
  for (const auto code : text) append_utf8(out, code);
  return out;
}

void fold_into(std::u32string& out, char32_t code) {
  const auto* expansion = std::lower_bound(std::begin(kFoldExpansions), std::end(kFoldExpansions), code,
                                           [](const FoldExpansion& entry, char32_t value) { return entry.code < value; });
  if (expansion != std::end(kFoldExpansions) && expansion->code == code) {
    for (const auto folded : expansion->folded) {
      if (folded) out.push_back(folded);
    }
    return;
  }
  const auto* rule = std::upper_bound(std::begin(kFoldRules), std::end(kFoldRules), code,
                                      [](char32_t value, const FoldRule& entry) { return value < entry.first; });
  if (rule != std::begin(kFoldRules)) {
    --rule;
    if (code <= rule->last && (code - rule->first) % rule->stride == 0) {
      out.push_back(static_cast<char32_t>(static_cast<int64_t>(code) + rule->delta));
      return;
    }
  }
  out.push_back(code);
}

std::vector<unsigned char> decode_base64(std::string_view text) {
  std::array<int, 256> value{};
  value.fill(-1);
  constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (size_t i = 0; i < alphabet.size(); ++i) value[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
  std::vector<unsigned char> out;
  out.reserve(text.size() / 4 * 3);
  uint32_t bits = 0;
  int count = 0;
  for (const char c : text) {
    if (c == '=') break;
    const int v = value[static_cast<unsigned char>(c)];
    if (v < 0) throw std::runtime_error("invalid Cohere normalizer data");
    bits = (bits << 6) | static_cast<uint32_t>(v);
    if ((count += 6) >= 8) {
      count -= 8;
      out.push_back(static_cast<unsigned char>(bits >> count));
    }
  }
  return out;
}

// SentencePiece's precompiled character map: a double-array trie of UTF-8 rules into a pool of replacements.
class CharMap {
 public:
  explicit CharMap(std::string_view base64) {
    const auto blob = decode_base64(base64);
    if (blob.size() < 4) throw std::runtime_error("invalid Cohere normalizer data");
    uint32_t trie_bytes = 0;
    for (int i = 3; i >= 0; --i) trie_bytes = (trie_bytes << 8) | blob[i];
    if (trie_bytes % 4 || trie_bytes > blob.size() - 4) throw std::runtime_error("invalid Cohere normalizer trie");
    cells_.resize(trie_bytes / 4);
    for (size_t i = 0; i < cells_.size(); ++i) {
      const auto* p = blob.data() + 4 + 4 * i;
      cells_[i] = p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
    pool_.assign(blob.begin() + 4 + trie_bytes, blob.end());
  }

  std::string apply(std::string_view text) const {
    std::string mapped;
    mapped.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
      size_t length = 0;
      uint32_t replacement = 0;
      longest_rule(text.substr(i), &length, &replacement);
      if (length) {
        const auto end = pool_.find('\0', replacement);
        if (replacement >= pool_.size() || end == std::string::npos) {
          throw std::runtime_error("invalid Cohere normalizer replacement");
        }
        mapped.append(pool_, replacement, end - replacement);
        i += length;
        continue;
      }
      // No rule: keep one UTF-8 character, or U+FFFD for an invalid byte.
      const auto decoded = decode_utf8(text.substr(i, std::min<size_t>(4, text.size() - i)));
      const auto code = decoded.front();
      if (code == 0xFFFD && text.compare(i, 3, "\xEF\xBF\xBD") != 0) {
        mapped += "\xEF\xBF\xBD";
        ++i;
      } else {
        const size_t size = code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
        mapped.append(text.substr(i, size));
        i += size;
      }
    }
    return mapped;
  }

 private:
  static uint32_t jump(uint32_t unit) { return (unit >> 10) << ((unit & (1u << 9)) >> 6); }
  static uint32_t cell_label(uint32_t unit) { return unit & ((1u << 31) | 0xFF); }
  static bool ends_key(uint32_t unit) { return (unit >> 8) & 1; }

  void longest_rule(std::string_view text, size_t* length, uint32_t* replacement) const {
    if (cells_.empty()) return;  // a tokenizer without character rules
    uint32_t node = jump(cells_.front());
    for (size_t i = 0; i < text.size(); ++i) {
      const auto byte = static_cast<unsigned char>(text[i]);
      node ^= byte;
      if (node >= cells_.size() || cell_label(cells_[node]) != byte) return;
      const auto unit = cells_[node];
      node ^= jump(unit);
      if (node >= cells_.size()) return;
      if (ends_key(unit)) {
        *length = i + 1;
        *replacement = cells_[node] & ((1u << 31) - 1);
      }
    }
  }

  std::vector<uint32_t> cells_;
  std::string pool_;
};

// A checkpoint tokenizer: its character map, then byte-pair encoding of the whole text (no pre-tokenizer).
class Tokenizer {
 public:
  explicit Tokenizer(const Json& tokenizer) {
    const auto& normalizers = tokenizer.at("normalizer").at("normalizers");
    for (const auto& step : normalizers) {
      if (step.at("type") == "Precompiled") {
        map_ = std::make_unique<CharMap>(step.at("precompiled_charsmap").get<std::string>());
      }
    }
    if (!map_) throw std::runtime_error("Cohere tokenizer has no character map");
    const auto& model = tokenizer.at("model");
    const auto& vocab = model.at("vocab");
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
      const auto id = it.value().get<int>();
      if (id < 0 || id > (1 << 20)) throw std::runtime_error("invalid Cohere token ID");
      if (static_cast<size_t>(id) >= tokens_.size()) tokens_.resize(id + 1);
      tokens_[id] = it.key();
      ids_.emplace(it.key(), id);
    }
    unknown_ = id("<unk>");
    for (int byte = 0; byte < 256; ++byte) {
      char name[8];
      std::snprintf(name, sizeof(name), "<0x%02X>", byte);
      bytes_[byte] = id(name);
    }
    int rank = 0;
    for (const auto& merge : model.at("merges")) {
      std::string left, right;
      if (merge.is_array()) {
        left = merge.at(0).get<std::string>();
        right = merge.at(1).get<std::string>();
      } else {
        const auto text = merge.get<std::string>();
        const auto space = text.find(' ');
        left = text.substr(0, space);
        right = text.substr(space + 1);
      }
      const int a = id(left), b = id(right), merged = id(left + right);
      if (a < 0 || b < 0 || merged < 0) throw std::runtime_error("invalid Cohere tokenizer merge");
      merges_.emplace(pair_key(a, b), std::make_pair(rank++, merged));
    }
  }

  std::string normalize(std::string_view text) const { return map_->apply(text); }

  int id(std::string_view token) const {
    const auto it = ids_.find(std::string(token));
    return it == ids_.end() ? -1 : it->second;
  }
  const std::string& token(int id) const { return tokens_.at(id); }

  // Byte-pair encoding of already-normalized text: the lowest-ranked adjacent pair merges first, leftmost on ties.
  std::vector<int> encode(std::string_view text) const {
    std::vector<int> symbols;
    bool unknown_run = false;
    const auto characters = decode_utf8(text);
    for (const auto code : characters) {
      std::string character;
      append_utf8(character, code);
      if (const int found = id(character); found >= 0) {
        symbols.push_back(found);
        unknown_run = false;
        continue;
      }
      if (std::all_of(character.begin(), character.end(),
                      [&](char byte) { return bytes_[static_cast<unsigned char>(byte)] >= 0; })) {
        for (const char byte : character) symbols.push_back(bytes_[static_cast<unsigned char>(byte)]);
        unknown_run = false;
        continue;
      }
      if (!unknown_run) symbols.push_back(unknown_);
      unknown_run = true;
    }
    struct Candidate {
      int rank;
      int position;
      int merged;
    };
    const auto later = [](const Candidate& a, const Candidate& b) {
      return a.rank != b.rank ? a.rank > b.rank : a.position > b.position;
    };
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(later);
    const int count = static_cast<int>(symbols.size());
    std::vector<int> next(count), previous(count);
    std::vector<bool> removed(count);
    for (int i = 0; i < count; ++i) {
      next[i] = i + 1 < count ? i + 1 : -1;
      previous[i] = i - 1;
    }
    const auto consider = [&](int position) {
      if (position < 0 || next[position] < 0) return;
      const auto it = merges_.find(pair_key(symbols[position], symbols[next[position]]));
      if (it != merges_.end()) queue.push({it->second.first, position, it->second.second});
    };
    for (int i = 0; i + 1 < count; ++i) consider(i);
    while (!queue.empty()) {
      const auto top = queue.top();
      queue.pop();
      if (removed[top.position] || next[top.position] < 0) continue;
      const int right = next[top.position];
      const auto it = merges_.find(pair_key(symbols[top.position], symbols[right]));
      if (it == merges_.end() || it->second.second != top.merged) continue;
      symbols[top.position] = top.merged;
      removed[right] = true;
      next[top.position] = next[right];
      if (next[right] >= 0) previous[next[right]] = top.position;
      consider(previous[top.position]);
      consider(top.position);
    }
    std::vector<int> ids;
    for (int i = 0; i < count; ++i) {
      if (!removed[i]) ids.push_back(symbols[i]);
    }
    return ids;
  }

 private:
  static uint64_t pair_key(int a, int b) { return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b); }

  std::unique_ptr<CharMap> map_;
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int> ids_;
  std::unordered_map<uint64_t, std::pair<int, int>> merges_;
  std::array<int, 256> bytes_{};
  int unknown_ = -1;
};

// The text a single token decodes to on its own: word-start markers become spaces, one leading space is dropped,
// and a byte token is its character if it is ASCII, otherwise U+FFFD.
std::string token_text(std::string token) {
  if (token.size() == 6 && token.starts_with("<0x") && token.back() == '>') {
    const int byte = std::stoi(token.substr(3, 2), nullptr, 16);
    token = byte < 0x80 ? std::string(1, static_cast<char>(byte)) : std::string("\xEF\xBF\xBD");
  }
  for (size_t i = token.find(kWordStart); i != std::string::npos; i = token.find(kWordStart, i + 1)) {
    token.replace(i, kWordStart.size(), " ");
  }
  if (!token.empty() && token.front() == ' ') token.erase(0, 1);
  return token;
}

std::string replace_spaces(std::string text) {
  for (size_t i = text.find(' '); i != std::string::npos; i = text.find(' ', i + kWordStart.size())) {
    text.replace(i, 1, kWordStart);
  }
  return text;
}

}  // namespace

std::string fold_case(std::string_view text) {
  std::u32string folded;
  for (const auto code : decode_utf8(text)) fold_into(folded, code);
  return encode_utf8(folded);
}

class WordTimer::Text {
 public:
  Text(const Json& tokenizer, const Json& alignment) : words_(tokenizer), labels_(alignment) {
    blank_ = labels_.id(kWordStart);  // the CTC blank is the alignment vocabulary's word-start marker
    if (blank_ < 0) throw std::runtime_error("the Cohere alignment vocabulary lacks its word-start marker");
  }

  int blank() const { return blank_; }

  std::vector<std::pair<std::string, std::vector<int>>> words(std::string_view text, std::string_view language) const {
    std::vector<std::pair<std::string, std::vector<int>>> result;
    for (auto& word : split(text, no_space(text, language))) {
      auto ids = labels_.encode(label_text(word));
      std::erase(ids, blank_);
      result.emplace_back(std::move(word), std::move(ids));
    }
    return result;
  }

 private:
  // True when words are not separated by spaces: zh and ja requests, and requests without a language whose letters
  // are mostly Han or kana.
  static bool no_space(std::string_view text, std::string_view language) {
    if (language == "zh" || language == "ja") return true;
    if (!language.empty() && language != "auto") return false;
    int letters = 0, han_or_kana = 0;
    for (const auto code : decode_utf8(text)) {
      if (!in_ranges(kLetterRanges, code)) continue;
      ++letters;
      han_or_kana += in_ranges(kHanAndKana, code);
    }
    return 2 * han_or_kana > letters;
  }

  // The tokenizer's normalized text split before each word-start marker, or its tokens for text without spaces.
  std::vector<std::string> split(std::string_view text, bool tokens) const {
    auto normalized = words_.normalize(text);
    if (!normalized.empty()) normalized = std::string(kWordStart) + normalized;
    normalized = replace_spaces(std::move(normalized));
    std::vector<std::string> pieces;
    if (tokens) {
      for (const int id : words_.encode(normalized)) pieces.push_back(token_text(words_.token(id)));
      return pieces;
    }
    size_t begin = 0;
    while (begin < normalized.size()) {
      auto end = normalized.find(kWordStart, begin + (normalized.compare(begin, kWordStart.size(), kWordStart) ? 0 : kWordStart.size()));
      if (end == std::string::npos) end = normalized.size();
      pieces.push_back(token_text(normalized.substr(begin, end - begin)));
      begin = end;
    }
    return pieces;
  }

  // What the CTC head spells for a word: folded case, no punctuation, symbols or control characters (a full stop
  // survives only inside a number), then the alignment tokenizer's own normalization.
  std::string label_text(std::string_view word) const {
    std::u32string folded;
    for (const auto code : decode_utf8(word)) fold_into(folded, code);
    // Each whitespace run becomes one space.
    std::u32string collapsed;
    for (size_t i = 0; i < folded.size(); ++i) {
      if (is_space(folded[i])) {
        if (i == 0 || !is_space(folded[i - 1])) collapsed.push_back(U' ');
      } else {
        collapsed.push_back(folded[i]);
      }
    }
    const auto digit_at = [&](size_t i) { return i < collapsed.size() && is_digit(collapsed[i]); };
    for (size_t i = 0; i < collapsed.size(); ++i) {
      if (collapsed[i] == 0x066B && i > 0 && digit_at(i - 1) && digit_at(i + 1)) collapsed[i] = U'.';
    }
    std::u32string kept;
    for (size_t i = 0; i < collapsed.size(); ++i) {
      const auto code = collapsed[i];
      if (code == U'.') {
        if (i > 0 && digit_at(i - 1) && digit_at(i + 1)) kept.push_back(code);
      } else if (!in_ranges(kRemovedRanges, code)) {
        kept.push_back(code);
      }
    }
    const auto first = kept.find_first_not_of(U' ');
    if (first == std::u32string::npos) return {};
    kept = kept.substr(first, kept.find_last_not_of(U' ') - first + 1);
    auto normalized = labels_.normalize(encode_utf8(kept));
    if (normalized.empty()) return {};
    return replace_spaces(std::string(kWordStart) + normalized);
  }

  Tokenizer words_;
  Tokenizer labels_;
  int blank_ = -1;
};


std::vector<int> best_ctc_path(std::span<const float* const> rows, int classes, std::span<const int> targets) {
  const int frames = static_cast<int>(rows.size());
  const int labels = static_cast<int>(targets.size());
  const int blank = classes - 1;
  const int states = 2 * labels + 1;
  int repeats = 0;
  for (int i = 1; i < labels; ++i) repeats += targets[i] == targets[i - 1];
  if (!labels || frames < labels + repeats) return {};
  constexpr float none = -std::numeric_limits<float>::infinity();
  const auto label_of = [&](int state) { return state % 2 ? targets[state / 2] : blank; };
  std::vector<float> previous(states, none), current(states, none);
  std::vector<int8_t> back(static_cast<size_t>(frames) * states, 0);
  previous[0] = rows[0] ? rows[0][blank] : 0.f;
  previous[1] = rows[0] ? rows[0][targets[0]] : 0.f;
  for (int t = 1; t < frames; ++t) {
    const float* emit = rows[t];
    auto* steps = back.data() + static_cast<size_t>(t) * states;
    for (int s = 0; s < states; ++s) {
      const float stay = previous[s];
      const float advance = s > 0 ? previous[s - 1] : none;
      const float skip = s % 2 && s > 1 && targets[s / 2] != targets[s / 2 - 1] ? previous[s - 2] : none;
      // torchaudio's preference: a skip or an advance only when strictly better than both alternatives.
      float best = stay;
      int8_t step = 0;
      if (skip > advance && skip > stay) {
        best = skip;
        step = 2;
      } else if (advance > stay && advance > skip) {
        best = advance;
        step = 1;
      }
      current[s] = best + (emit ? emit[label_of(s)] : 0.f);
      steps[s] = step;
    }
    std::swap(previous, current);
  }
  int state = previous[states - 1] > previous[states - 2] ? states - 1 : states - 2;
  std::vector<int> path(frames);
  for (int t = frames - 1; t >= 0; --t) {
    path[t] = label_of(state);
    state -= back[static_cast<size_t>(t) * states + state];
  }
  return path;
}

std::vector<std::pair<int, int>> label_runs(std::span<const int> path, int blank) {
  std::vector<std::pair<int, int>> spans;
  for (int start = 0, end; start < static_cast<int>(path.size()); start = end) {
    for (end = start + 1; end < static_cast<int>(path.size()) && path[end] == path[start]; ++end) {}
    if (path[start] != blank) spans.emplace_back(start, end);
  }
  return spans;
}

std::vector<std::pair<int, int>> place_boundaries(std::span<const double> start_scores,
                                                  std::span<const double> end_scores,
                                                  std::span<const std::pair<int, int>> anchors,
                                                  const EdgeSettings& settings) {
  if (anchors.empty()) return {};
  const int positions = static_cast<int>(start_scores.size());
  // Edges are taken in reading order: the start of the first word, its end, the start of the second word, and so on.
  // For each position an edge can take, `total` is the best score of the edges so far with this one there, and
  // `before` is the position its predecessor then takes.
  struct Option {
    bool valid = false;
    double total = 0;
    int before = -1;
  };
  struct Edge {
    int first = 0;  // the first position the edge can take
    std::vector<Option> options;
  };
  std::vector<Edge> edges(2 * anchors.size());
  for (size_t e = 0; e < edges.size(); ++e) {
    const bool closes_word = e % 2 == 1;
    const int anchor = closes_word ? anchors[e / 2].second : anchors[e / 2].first;
    auto& edge = edges[e];
    edge.first = std::max(0, anchor - settings.reach);
    const int last = std::min(positions - 1, anchor + settings.reach);
    if (edge.first > last) return {};
    edge.options.resize(last - edge.first + 1);
    const auto scores = closes_word ? end_scores : start_scores;
    // A word's end sits at least `shortest` frames after its start; a start may share the frame of the end before.
    const int gap = closes_word ? settings.shortest : 0;
    const Edge* previous = e ? &edges[e - 1] : nullptr;
    // The predecessor positions allowed only grow with the position, so one forward sweep over the previous edge's
    // options finds the best for every position; among equal totals the later position wins.
    size_t swept = 0;
    std::optional<std::pair<double, int>> best;
    bool placeable = false;
    for (int at = edge.first; at <= last; ++at) {
      const double own = scores[at] - settings.move_cost * std::abs(at - anchor);
      auto& option = edge.options[at - edge.first];
      if (!previous) {
        option = {true, own, -1};
        placeable = true;
        continue;
      }
      for (; swept < previous->options.size() && previous->first + static_cast<int>(swept) <= at - gap; ++swept) {
        const auto& candidate = previous->options[swept];
        if (candidate.valid && (!best || candidate.total >= best->first)) {
          best.emplace(candidate.total, previous->first + static_cast<int>(swept));
        }
      }
      if (!best) continue;
      option = {true, own + best->first, best->second};
      placeable = true;
    }
    if (!placeable) return {};
  }
  // The last edge goes where the total is highest (the earlier position on a tie); the rest follow the links back.
  const auto& closing = edges.back();
  int at = -1;
  for (size_t i = 0; i < closing.options.size(); ++i) {
    const auto& option = closing.options[i];
    if (option.valid && (at < 0 || option.total > closing.options[at - closing.first].total)) {
      at = closing.first + static_cast<int>(i);
    }
  }
  std::vector<int> chosen(edges.size());
  for (size_t e = edges.size(); e-- > 0;) {
    chosen[e] = at;
    at = edges[e].options[at - edges[e].first].before;
  }
  std::vector<std::pair<int, int>> words(anchors.size());
  for (size_t w = 0; w < words.size(); ++w) words[w] = {chosen[2 * w], chosen[2 * w + 1]};
  return words;
}

namespace {

constexpr int kSubsampling = 8;  // 10 ms spectrogram frames per CTC frame
// Forced alignment normally settles at the first silent chunk border. If eight borders in a row are not silent, it
// settles at the next one anyway, which bounds the Viterbi lattice for text that does not match the audio.
constexpr int kMaxOpenBorders = 8;

size_t repeated_neighbours(std::span<const int> labels) {
  size_t count = 0;
  for (size_t i = 1; i < labels.size(); ++i) count += labels[i] == labels[i - 1];
  return count;
}

}  // namespace

LabelAligner::LabelAligner(std::vector<int> labels, int blank, int chunks) : expected_(chunks) {
  if (chunks < 1) throw std::invalid_argument("Cohere alignment needs at least one chunk");
  columns_ = labels;
  std::sort(columns_.begin(), columns_.end());
  columns_.erase(std::unique(columns_.begin(), columns_.end()), columns_.end());
  if (!columns_.empty() && (columns_.front() < 0 || columns_.back() >= blank)) {
    throw std::invalid_argument("Cohere CTC label outside the head's classes");
  }
  columns_.push_back(blank);
  targets_.reserve(labels.size());
  for (const int label : labels) {
    targets_.push_back(static_cast<int>(std::lower_bound(columns_.begin(), columns_.end(), label) - columns_.begin()));
  }
}

void LabelAligner::add(const TimingScores& chunk) {
  if (received_ == expected_) throw std::logic_error("more Cohere chunks than announced");
  if (chunk.classes != columns_.back() + 1) {
    throw std::runtime_error("Cohere CTC head and alignment tokenizer disagree");
  }
  if (chunk.frames < 1 || chunk.ctc.size() != static_cast<size_t>(chunk.frames) * chunk.classes ||
      chunk.log_total.size() != static_cast<size_t>(chunk.frames)) {
    throw std::invalid_argument("Cohere CTC scores do not match their frame count");
  }
  Piece piece{recording_frames_, chunk.spectrogram_frames, chunk.frames, {}};
  recording_frames_ += chunk.spectrogram_frames;
  ++received_;
  if (placed_.size() == targets_.size()) return;  // every label is placed: later chunks change nothing
  const size_t width = columns_.size();
  piece.log_probs.resize(static_cast<size_t>(chunk.frames) * width);
  for (int frame = 0; frame < chunk.frames; ++frame) {
    const float* logits = chunk.ctc.data() + static_cast<size_t>(frame) * chunk.classes;
    float* row = piece.log_probs.data() + static_cast<size_t>(frame) * width;
    for (size_t column = 0; column < width; ++column) row[column] = logits[columns_[column]] - chunk.log_total[frame];
  }
  open_.push_back(std::move(piece));
  if (expected_ > 1) settle_ready_borders();
}

// Tries chunk borders in order while the chunks each try looks at have arrived. A try runs the labels not yet placed
// through the open chunks up to two chunks past the border, at most as many labels as frames (more cannot fit),
// followed by free frames where labels the view cannot hold may land, unless the view reaches the last chunk and
// holds every label left.
// When the path is silent on both frames around the border, the labels before it are placed and their chunks
// released; otherwise the next try moves the border one chunk on with the same open chunks.
void LabelAligner::settle_ready_borders() {
  const int width = static_cast<int>(columns_.size());
  const int blank = width - 1;
  while (placed_.size() < targets_.size() && next_border_ <= expected_) {
    const int view_end = std::min(next_border_ + 2, expected_);
    if (received_ < view_end) return;
    // The rows of the open chunks up to view_end, and the row where each of those chunks begins.
    std::vector<const float*> rows;
    std::vector<int> chunk_rows;
    for (int i = 0; i < view_end - first_open_; ++i) {
      const auto& piece = open_[i];
      chunk_rows.push_back(static_cast<int>(rows.size()));
      for (int frame = 0; frame < piece.frames; ++frame) {
        rows.push_back(piece.log_probs.data() + static_cast<size_t>(frame) * width);
      }
    }
    const size_t viewed = rows.size();
    const size_t placed = placed_.size();
    const std::span<const int> rest(targets_.data() + placed, std::min(targets_.size() - placed, viewed));
    const size_t needed = rest.size() + repeated_neighbours(rest);
    const bool holds_rest = view_end == expected_ && rest.size() == targets_.size() - placed && viewed >= needed;
    if (!holds_rest) rows.resize(viewed + needed, nullptr);
    const auto path = best_ctc_path(rows, width, rest);
    if (path.empty()) throw std::logic_error("Cohere alignment found no CTC path");
    const int border_row = next_border_ < view_end ? chunk_rows[next_border_ - first_open_] : static_cast<int>(viewed);
    const bool silent = next_border_ == expected_ || (path[border_row - 1] == blank && path[border_row] == blank);
    if (!silent && next_border_ - first_open_ <= kMaxOpenBorders) {
      ++next_border_;
      continue;
    }
    // A CTC frame covers 8 spectrogram frames from its chunk's start; a chunk's last CTC frame may overhang the
    // chunk, so a label ending there ends with the chunk.
    const auto chunk_of = [&](int row) {
      return static_cast<size_t>(std::upper_bound(chunk_rows.begin(), chunk_rows.end(), row) - chunk_rows.begin() - 1);
    };
    for (const auto& [start, stop] : label_runs(std::span(path).first(border_row), blank)) {
      const auto& head = open_[chunk_of(start)];
      const auto& tail = open_[chunk_of(stop - 1)];
      const int first = head.offset + kSubsampling * (start - chunk_rows[chunk_of(start)]);
      const int end = tail.offset + kSubsampling * (stop - chunk_rows[chunk_of(stop - 1)]);
      placed_.emplace_back(first, std::min(end, tail.offset + tail.length));
    }
    for (; first_open_ < next_border_; ++first_open_) open_.pop_front();
    ++next_border_;
  }
}

std::vector<std::pair<int, int>> LabelAligner::single_chunk(std::string* problem) const {
  const auto& piece = open_.front();
  // A path needs a frame per label and one more between equal neighbours. When the chunk's 80 ms frames are too
  // few, each is used twice, giving 40 ms steps.
  const size_t needed = targets_.size() + repeated_neighbours(targets_);
  const auto frames = static_cast<size_t>(piece.frames);
  const int uses = needed <= frames ? 1 : needed <= 2 * frames ? 2 : 0;
  if (!uses) {
    *problem = "the text is too long for this audio: its CTC labels need " + std::to_string(needed) +
               " steps, and the audio holds only " + std::to_string(2 * frames) + " steps of 40 ms";
    return {};
  }
  const size_t width = columns_.size();
  std::vector<const float*> rows;
  rows.reserve(frames * uses);
  for (size_t frame = 0; frame < frames; ++frame) {
    for (int use = 0; use < uses; ++use) rows.push_back(piece.log_probs.data() + frame * width);
  }
  const auto path = best_ctc_path(rows, static_cast<int>(width), targets_);
  const int step = kSubsampling / uses;
  std::vector<std::pair<int, int>> spans;
  for (const auto& [start, end] : label_runs(path, static_cast<int>(width) - 1)) {
    spans.emplace_back(piece.offset + start * step, piece.offset + end * step);
  }
  return spans;
}

std::vector<std::pair<int, int>> LabelAligner::finish(std::string* problem) {
  if (received_ != expected_) throw std::logic_error("Cohere alignment finished before its last chunk");
  if (targets_.empty()) return {};
  if (expected_ == 1) return single_chunk(problem);
  settle_ready_borders();
  return std::move(placed_);
}

TextAligner::TextAligner(const WordTimer& timer, std::string_view text, std::string_view language, int chunks)
    : edges_(timer.edges()) {
  std::vector<int> labels;
  for (auto& [word, ids] : timer.words(text, language)) {
    const size_t first = labels.size();
    labels.insert(labels.end(), ids.begin(), ids.end());
    words_.push_back({std::move(word), first, labels.size()});
  }
  labels_ = std::make_unique<LabelAligner>(std::move(labels), timer.blank(), chunks);
}

void TextAligner::add(const TimingScores& chunk) {
  if (chunk.refine && chunk.boundary.size() != 2 * static_cast<size_t>(chunk.spectrogram_frames)) {
    throw std::invalid_argument("Cohere boundary scores do not match the chunk");
  }
  labels_->add(chunk);
  recording_frames_ += chunk.spectrogram_frames;
  if (!chunk.refine) return;
  for (int frame = 0; frame < chunk.spectrogram_frames; ++frame) {
    // log(sigmoid(x)), evaluated in single precision as torch evaluates it; the placement works in double precision.
    const auto log_sigmoid = [](float x) { return std::min(x, 0.f) - std::log1p(std::exp(-std::abs(x))); };
    starts_.push_back(log_sigmoid(chunk.boundary[2 * static_cast<size_t>(frame)]));
    ends_.push_back(log_sigmoid(chunk.boundary[2 * static_cast<size_t>(frame) + 1]));
  }
}

Alignment TextAligner::finish() {
  Alignment result;
  std::string problem;
  const auto spans = labels_->finish(&problem);
  const int recording = recording_frames_;
  // A word is timed when all of its labels were placed, from its first label's start to its last label's end. Words
  // without labels (punctuation) are neither timed nor untimed.
  std::vector<std::pair<int, int>> anchors;
  std::vector<const std::string*> names;
  for (const auto& word : words_) {
    if (word.first_label == word.end_label) continue;
    if (word.end_label > spans.size()) {
      result.untimed.push_back(word.text);
      continue;
    }
    anchors.emplace_back(spans[word.first_label].first, spans[word.end_label - 1].second);
    names.push_back(&word.text);
  }
  if (!problem.empty()) {
    result.warning = problem;
  } else if (!result.untimed.empty()) {
    result.warning = "the audio ended before the last " + std::to_string(result.untimed.size()) +
                     " words of the text were reached, so they are untimed; check that the text matches the recording";
  }
  if (anchors.empty()) return result;
  std::vector<std::pair<int, int>> placed;
  if (!starts_.empty()) {
    if (starts_.size() != static_cast<size_t>(recording)) {
      throw std::logic_error("Cohere boundary refinement must use the same resolution for all chunks");
    }
    // Also score a word ending immediately after the final frame.
    starts_.push_back(starts_.back());
    ends_.push_back(ends_.back());
    placed = place_boundaries(starts_, ends_, anchors, edges_);
  }
  if (!starts_.empty() && placed.empty()) {
    const auto note = "word edges kept their 80 ms CTC times: no edge placement fits " +
                      std::to_string(anchors.size()) + " words of at least " + std::to_string(edges_.shortest) +
                      " frames into " + std::to_string(recording) + " frames of 10 ms";
    result.warning += (result.warning.empty() ? "" : "; ") + note;
  }
  for (size_t i = 0; i < anchors.size(); ++i) {
    const auto [start, end] = placed.empty() ? std::pair(anchors[i].first, std::min(anchors[i].second, recording))
                                             : placed[i];
    result.timed.push_back({*names[i], start, end});
  }
  return result;
}

WordTimer::WordTimer(std::string_view tokenizer_json, std::string_view alignment_tokenizer_json,
                     std::string_view processor_json) {
  text_ = std::make_unique<Text>(Json::parse(tokenizer_json), Json::parse(alignment_tokenizer_json));
  const auto processor = Json::parse(processor_json);
  edges_.reach = processor.at("word_boundary_window_frames").get<int>();
  edges_.move_cost = processor.at("word_boundary_penalty").get<double>();
  edges_.shortest = processor.at("word_boundary_min_duration_frames").get<int>();
  if (processor.at("subsampling_factor") != kSubsampling || edges_.reach < 0 || edges_.shortest < 0) {
    throw std::runtime_error("unsupported Cohere word boundary settings");
  }
}

WordTimer::~WordTimer() = default;

int WordTimer::blank() const { return text_->blank(); }

std::vector<std::pair<std::string, std::vector<int>>> WordTimer::words(std::string_view text,
                                                                       std::string_view language) const {
  return text_->words(text, language);
}

Alignment WordTimer::time(std::string_view text, std::string_view language, const TimingScores& chunk) const {
  TextAligner aligner(*this, text, language, 1);
  aligner.add(chunk);
  return aligner.finish();
}

}  // namespace mm_cohere_asr
