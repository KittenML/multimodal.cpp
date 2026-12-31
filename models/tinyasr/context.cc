// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/context.rs).
#include "context.h"

#include "text.h"
#include "unicode.h"

#include <algorithm>
#include <deque>
#include <set>

namespace tinyasr {
namespace {

constexpr size_t kMaxPhrases = 32;
using std::u32string;

// SentencePiece pieces of one language: the fewest pieces for a word, a tie to the smaller sum of ids.
class Bpe {
 public:
  Bpe(const std::vector<std::string>& pieces, const std::vector<uint32_t>& ids) : pieces_(pieces) {
    const std::set<uint32_t> own(ids.begin(), ids.end());
    for (const uint32_t id : own) {
      if (id != 0 && id != kEouToken && id < pieces.size() && !pieces[id].empty() && pieces[id][0] != '<') {
        allowed_.push_back(id);
      }
    }
  }
  size_t vocabulary() const { return std::max<size_t>(pieces_.size(), 1); }

  // Appends the pieces of `word`; false if a part of it has none.
  bool word(const std::string& word, std::vector<uint32_t>& out) const {
    if (word.empty()) return false;
    const std::string s = "\xe2\x96\x81" + word;  // U+2581
    struct Best {
      size_t count = SIZE_MAX, from = 0;
      uint64_t sum = 0;
      uint32_t id = 0;
    };
    std::vector<Best> best(s.size() + 1);
    best[0].count = 0;
    for (size_t at = 0; at < s.size(); ++at) {
      if (best[at].count == SIZE_MAX) continue;
      for (const uint32_t id : allowed_) {
        const std::string& p = pieces_[id];
        if (s.compare(at, p.size(), p) != 0) continue;
        Best& next = best[at + p.size()];
        const size_t count = best[at].count + 1;
        const uint64_t sum = best[at].sum + id;
        if (count < next.count || (count == next.count && sum < next.sum)) next = {count, at, sum, id};
      }
    }
    if (best.back().count == SIZE_MAX) return false;
    const size_t start = out.size();
    for (size_t at = s.size(); at > 0; at = best[at].from) out.push_back(best[at].id);
    std::reverse(out.begin() + static_cast<std::ptrdiff_t>(start), out.end());
    return true;
  }

 private:
  const std::vector<std::string>& pieces_;
  std::vector<uint32_t> allowed_;  // ascending
};

bool space(char32_t c) {
  return (c >= 0x9 && c <= 0xD) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::vector<u32string> split(const u32string& text) {
  std::vector<u32string> out;
  u32string word;
  for (const char32_t c : text) {
    if (!space(c)) {
      word += c;
    } else if (!word.empty()) {
      out.push_back(std::move(word));
      word.clear();
    }
  }
  if (!word.empty()) out.push_back(std::move(word));
  return out;
}

u32string lower(const u32string& s) {
  u32string out;
  for (const char32_t c : s) out += lowercase_of(c);
  return out;
}

u32string title_case(const u32string& s) {
  u32string out;
  bool first = true;
  for (const char32_t c : s) {
    if (space(c)) {
      out += c;
      first = true;
    } else if (first) {
      out += uppercase_of(c);
      first = false;
    } else {
      out += c;
    }
  }
  return out;
}

u32string trim(const u32string& s) {
  size_t a = 0, b = s.size();
  while (a < b && space(s[a])) ++a;
  while (b > a && space(s[b - 1])) --b;
  return s.substr(a, b - a);
}

// Without opening marks in front and anything but letters and digits behind.
u32string clean(const u32string& s) {
  static const u32string opening = U"@#([{\"'\u00ab\u201c\u2014\u2013-";
  size_t a = 0, b = s.size();
  while (a < b && opening.find(s[a]) != u32string::npos) ++a;
  while (b > a && !is_alphanumeric(s[b - 1])) --b;
  return s.substr(a, b - a);
}

bool pronounceable(const u32string& s) {
  size_t letters = 0, digits = 0;
  for (const char32_t c : s) {
    if (is_alphabetic(c)) ++letters;
    else if (is_numeric(c)) ++digits;
    else if (c != U'-' && c != U'\'' && c != U'\u2019') return false;
  }
  return letters >= 2 && digits <= 2;
}

// What the casing of a word adds to its rank: a capital inside a sentence, CamelCase, an acronym.
struct Casing {
  bool mid_capital = false, camel = false, acronym = false;
};
Casing casing(const u32string& s, bool mid_sentence) {
  const char32_t first = s[0];
  const bool first_upper = is_uppercase(first);
  bool has_lower = is_lowercase(first), inner_upper = false, all_upper = first_upper, later_upper = false;
  size_t letters = is_alphabetic(first) ? 1 : 0;
  for (size_t i = 1; i < s.size(); ++i) {
    const char32_t c = s[i];
    later_upper = later_upper || is_uppercase(c);
    if (!is_alphabetic(c)) continue;
    ++letters;
    if (is_uppercase(c)) {
      inner_upper = inner_upper || has_lower;
    } else {
      all_upper = false;
      has_lower = has_lower || is_lowercase(c);
    }
  }
  return {mid_sentence && first_upper && has_lower, inner_upper || (first_upper && has_lower && later_upper),
          all_upper && letters >= 3 && letters <= 6};
}

}  // namespace

std::vector<std::string> context_phrases(const std::vector<std::string>& pieces, const std::vector<uint32_t>& ids,
                                         const ContextText& text) {
  const Bpe bpe(pieces, ids);
  struct Phrase {
    u32string key;
    std::string shown;
    float score;
  };
  std::vector<Phrase> best;
  const auto add = [&](const u32string& key, const std::string& shown, float score) {
    for (Phrase& p : best) {
      if (p.key != key) continue;
      if (score > p.score) p.shown = shown, p.score = score;
      return;
    }
    best.push_back({key, shown, score});
  };
  const std::pair<const std::string*, float> sources[] = {{&text.title, 2.f}, {&text.caption, 1.3f}, {&text.description, 1.f}};
  for (const auto& [source, weight] : sources) {
    const bool is_title = weight >= 1.8f;
    bool sentence_start = true;
    std::optional<std::pair<u32string, size_t>> previous;  // the title's word before, and its pieces
    for (const u32string& raw : split(from_utf8(*source))) {
      const bool ends = std::u32string_view(U".!?\u2026\n").find(raw.back()) != std::u32string_view::npos;
      const u32string word = clean(raw);
      std::vector<uint32_t> tokens;
      const u32string key = lower(word);
      if (word.size() < 3 || word.size() > 32 || !pronounceable(word) || !bpe.word(to_utf8(key), tokens)) {
        sentence_start = ends;
        previous.reset();
        continue;
      }
      const Casing c = casing(word, !sentence_start);
      const size_t n = tokens.size();
      // a word of one piece is common, and the model knows it; a title's CamelCase name or acronym still counts
      if (n <= 1 ? is_title && (c.camel || c.acronym) : n <= 8) {
        float sum = 0;
        for (const uint32_t id : tokens) sum += static_cast<float>(id);
        const float rank = sum / (static_cast<float>(n) * static_cast<float>(bpe.vocabulary()));
        const float shape = (c.camel ? 1.5f : 0.f) + (c.mid_capital ? 1.f : 0.f) + (c.acronym ? 1.2f : 0.f);
        add(key, to_utf8(word), weight * (static_cast<float>(n) + rank + shape));
      }
      // a title's two words as one name, when one of them is rare
      if (is_title && n <= 6) {
        if (previous && previous->second + n >= 3 && previous->second + n <= 9) {
          const u32string both = previous->first + U' ' + word;
          add(lower(both), to_utf8(both), weight * (static_cast<float>(previous->second + n) + 1.5f));
        }
        previous = {word, n};
      } else {
        previous.reset();
      }
      sentence_start = ends;
    }
  }
  std::stable_sort(best.begin(), best.end(), [](const Phrase& a, const Phrase& b) { return a.score > b.score; });
  std::vector<std::string> out;
  for (size_t i = 0; i < best.size() && i < kMaxPhrases; ++i) out.push_back(best[i].shown);
  return out;
}

std::optional<ContextGraph> ContextGraph::make(const std::vector<std::string>& pieces, const std::vector<uint32_t>& ids,
                                               const ContextText& text) {
  const std::vector<std::string> phrases = text.phrases.empty() ? context_phrases(pieces, ids, text) : text.phrases;
  const float score = text.score > 0 ? text.score : kContextScore;
  const Bpe bpe(pieces, ids);
  std::vector<std::vector<uint32_t>> sequences;
  for (size_t i = 0; i < phrases.size() && i < 2 * kMaxPhrases; ++i) {
    const u32string phrase = trim(from_utf8(phrases[i]));
    if (phrase.empty()) continue;
    // as written, lowercase and title case: a cased model writes a name either way
    const u32string low = lower(phrase), titled = title_case(low);
    std::vector<u32string> forms{phrase};
    if (low != phrase) forms.push_back(low);
    if (titled != phrase && titled != low) forms.push_back(titled);
    for (const u32string& form : forms) {
      std::vector<uint32_t> tokens;
      bool all = true;
      for (const u32string& word : split(form)) all = all && bpe.word(to_utf8(word), tokens);
      if (all && tokens.size() >= 2 && tokens.size() <= 12 &&
          std::find(sequences.begin(), sequences.end(), tokens) == sequences.end()) {
        sequences.push_back(std::move(tokens));
      }
    }
  }
  if (sequences.empty()) return std::nullopt;

  ContextGraph g;
  for (const auto& sequence : sequences) {
    size_t node = 0;
    for (const uint32_t id : sequence) {
      uint16_t next = g.child(node, id);
      if (!next) {
        if (g.nodes_.size() >= UINT16_MAX) break;
        next = static_cast<uint16_t>(g.nodes_.size());
        g.nodes_[node].edges.emplace_back(id, next);
        g.nodes_.emplace_back();
        if (!node) {
          if (id >= g.root_.size()) g.root_.resize(id + 1);
          g.root_[id] = next;
        }
      }
      node = next;
    }
    g.nodes_[node].end = true;
  }
  // breadth first: the bonuses, and where a mismatch goes on from
  std::deque<uint16_t> queue;
  for (const auto& [token, next] : g.nodes_[0].edges) {
    (g.nodes_[next].end ? g.nodes_[next].output : g.nodes_[next].pending) = score;
    queue.push_back(next);
  }
  while (!queue.empty()) {
    const uint16_t u = queue.front();
    queue.pop_front();
    for (const auto& [token, c] : g.nodes_[u].edges) {
      (g.nodes_[c].end ? g.nodes_[c].output : g.nodes_[c].pending) = g.nodes_[u].pending + score;
      size_t f = g.nodes_[u].fail;
      while (f != 0 && !g.child(f, token)) f = g.nodes_[f].fail;
      g.nodes_[c].fail = g.child(f, token);
      queue.push_back(c);
    }
  }
  return g;
}

uint16_t ContextGraph::child(size_t node, uint32_t id) const {
  // the start has an edge per first token of every phrase, and the search asks it for the whole vocabulary
  if (!node) return id < root_.size() ? root_[id] : 0;
  for (const auto& [token, next] : nodes_[node].edges) {
    if (token == id) return next;
  }
  return 0;
}

std::pair<uint16_t, float> ContextGraph::step(uint16_t state, uint32_t id) const {
  uint16_t next = child(state, id);
  // a mismatch: go on from the longest suffix of the tokens that still begins a phrase
  for (size_t at = state; !next && at != 0;) {
    at = nodes_[at].fail;
    next = child(at, id);
  }
  const float kept = next ? nodes_[next].pending + nodes_[next].output : 0.f;
  return {next, kept - nodes_[state].pending};
}

}  // namespace tinyasr
