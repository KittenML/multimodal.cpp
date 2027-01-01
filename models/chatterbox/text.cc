// punc_norm and the two tokenizers of the publisher (chatterbox/tts.py, mtl_tts.py, models/tokenizers/tokenizer.py):
// HF tokenizers BPE behind a Whitespace split, and for the multilingual model lower-casing and NFKD. Chinese is split
// into words (segment.cc) and written as Cangjie codes. Every Unicode property the publisher asks Python for comes from
// tables in the GGUF.
#include <algorithm>
#include <limits>
#include <stdexcept>

#include "model.h"
#include "unicode.h"

namespace mm_chatterbox {
namespace {

void replace_all(std::u32string& text, std::u32string_view from, std::u32string_view to) {
  for (size_t at = text.find(from); at != std::u32string::npos; at = text.find(from, at + to.size()))
    text.replace(at, from.size(), to);
}

}  // namespace

Text::Text(const Pack& pack) {
  multilingual_ = pack.string("chatterbox.variant") != "english";
  word_ = pack.i32("text.word");
  space_ = pack.i32("text.space");
  pyspace_ = pack.i32("text.pyspace");
  lo_ = pack.i32("text.lo");
  const auto load = [&](const std::string& key) {
    Map out;
    const auto cp = pack.i32("text." + key + "_cp"), off = pack.i32("text." + key + "_off"),
               data = pack.i32("text." + key + "_data");
    for (size_t i = 0; i < cp.size(); ++i)
      out.emplace(static_cast<char32_t>(cp[i]), std::u32string(data.begin() + off[i], data.begin() + off[i + 1]));
    return out;
  };
  lower_ = load("lower");
  upper_ = load("upper");
  nfkd_ = load("nfkd");
  const auto marks = pack.i32("text.ccc");
  for (size_t i = 0; i + 1 < marks.size(); i += 2)
    combining_.emplace(static_cast<char32_t>(marks[i]), static_cast<uint8_t>(marks[i + 1]));
  const auto tokens = pack.strings("tokenizer.ggml.tokens"), merges = pack.strings("tokenizer.ggml.merges");
  for (size_t i = 0; i < tokens.size(); ++i) vocab_.emplace(tokens[i], static_cast<int32_t>(i));
  for (size_t i = 0; i < merges.size(); ++i) ranks_.emplace(merges[i], static_cast<int32_t>(i));
  const auto added = pack.strings("tokenizer.added.tokens");
  const auto ids = pack.ints("tokenizer.added.ids");
  if (added.size() != ids.size() || !vocab_.count("[UNK]"))
    throw std::runtime_error("Chatterbox: the tokenizer is damaged");
  for (size_t i = 0; i < added.size(); ++i) added_.emplace_back(added[i], ids[i]);
  std::sort(added_.begin(), added_.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  unknown_ = vocab_.at("[UNK]");
}

bool Text::in(const std::vector<int32_t>& ranges, char32_t c) const {
  // pairs [first, last], sorted
  size_t low = 0, high = ranges.size() / 2;
  while (low < high) {
    const size_t mid = (low + high) / 2;
    if (static_cast<char32_t>(ranges[2 * mid + 1]) < c) low = mid + 1;
    else high = mid;
  }
  return low < ranges.size() / 2 && static_cast<char32_t>(ranges[2 * low]) <= c;
}

std::u32string Text::map(const Map& table, const std::u32string& text) const {
  std::u32string out;
  for (const char32_t c : text) {
    const auto found = table.find(c);
    if (found == table.end()) out.push_back(c);
    else out += found->second;
  }
  return out;
}

std::u32string Text::nfkd(const std::u32string& text) const {
  std::u32string out;
  for (const char32_t c : text) {
    if (c >= 0xAC00 && c < 0xD7A4) {  // Hangul syllables
      const int s = static_cast<int>(c - 0xAC00);
      out.push_back(0x1100 + s / 588);
      out.push_back(0x1161 + (s % 588) / 28);
      if (s % 28) out.push_back(0x11A7 + s % 28);
      continue;
    }
    const auto found = nfkd_.find(c);
    if (found == nfkd_.end()) out.push_back(c);
    else out += found->second;
  }
  // canonical ordering: a stable sort of every run of combining marks by their class
  const auto mark_class = [this](char32_t c) -> int {
    const auto found = combining_.find(c);
    return found == combining_.end() ? 0 : found->second;
  };
  for (size_t i = 0; i < out.size();) {
    size_t j = i;
    while (j < out.size() && mark_class(out[j])) ++j;
    if (j > i + 1)
      std::stable_sort(out.begin() + i, out.begin() + j,
                       [&](char32_t a, char32_t b) { return mark_class(a) < mark_class(b); });
    i = j > i ? j : i + 1;
  }
  return out;
}

void Text::load_chinese(const Pack& pack, const std::filesystem::path& segmenter) {
  const auto cps = pack.i32("text.cangjie_cp");
  const auto codes = pack.strings("chatterbox.cangjie");
  if (cps.empty() || cps.size() != codes.size()) throw std::runtime_error("Chatterbox: the Cangjie table is damaged");
  auto loaded = std::make_unique<Segmenter>(segmenter);
  codes_.reserve(cps.size());
  for (size_t i = 0; i < cps.size(); ++i) codes_.emplace(static_cast<char32_t>(cps[i]), codes[i]);
  segmenter_ = std::move(loaded);
}

// The publisher's ChineseCangjieConverter: pkuseg's words joined by spaces, then every letter with a code becomes one
// token for each character of the code and an end token.
std::u32string Text::cangjie(const std::u32string& text) const {
  if (!segmenter_) throw std::runtime_error("Chatterbox: the Chinese word segmenter is not loaded");
  std::u32string words, piece;
  const auto flush = [&] {
    if (piece.empty()) return;
    for (const auto& word : segmenter_->cut(piece)) {
      if (!words.empty()) words.push_back(U' ');
      words += word;
    }
    piece.clear();
  };
  for (const char32_t c : text) {
    if (in(pyspace_, c)) flush();
    else piece.push_back(c);
  }
  flush();
  std::u32string out;
  for (const char32_t c : words) {
    const auto found = in(lo_, c) ? codes_.find(c) : codes_.end();
    if (found == codes_.end()) {
      out.push_back(c);
      continue;
    }
    for (const char code : found->second) out += U"[cj_" + std::u32string(1, static_cast<char32_t>(code)) + U"]";
    out += U"[cj_.]";
  }
  return out;
}

std::string Text::normalize_punctuation(const std::string& input) const {
  std::u32string text = decode_utf8(input);
  if (text.empty()) return "You need to add some text for me to talk.";
  if (upper_.count(text[0])) text.replace(0, 1, upper_.at(text[0]));
  std::u32string joined;  // " ".join(text.split())
  bool gap = false;
  for (const char32_t c : text) {
    if (in(pyspace_, c)) {
      gap = !joined.empty();
      continue;
    }
    if (gap) joined.push_back(U' ');
    gap = false;
    joined.push_back(c);
  }
  static constexpr std::pair<const char32_t*, const char32_t*> kReplace[] = {
      {U"...", U", "}, {U"\u2026", U", "}, {U":", U","}, {U" - ", U", "}, {U";", U", "}, {U"\u2014", U"-"},
      {U"\u2013", U"-"}, {U" ,", U","}, {U"\u201c", U"\""}, {U"\u201d", U"\""}, {U"\u2018", U"'"},
      {U"\u2019", U"'"}};
  for (const auto& [from, to] : kReplace) replace_all(joined, from, to);
  while (!joined.empty() && joined.back() == U' ') joined.pop_back();
  const std::u32string_view enders = multilingual_ ? U".!?-,\u3001\uff0c\u3002\uff1f\uff01" : U".!?-,";
  if (joined.empty() || enders.find(joined.back()) == std::u32string_view::npos) joined.push_back(U'.');
  return encode_utf8(joined);
}

std::vector<int32_t> Text::encode(const std::string& input, const std::string& language) const {
  std::u32string text = decode_utf8(normalize_punctuation(input));
  if (multilingual_) {
    // Python's lower(), which the publisher uses, writes a capital sigma that ends a word as the final sigma
    const auto cased = [&](char32_t c) { return lower_.count(c) || upper_.count(c); };
    for (size_t i = 1; i < text.size(); ++i)
      if (text[i] == U'\u03a3' && cased(text[i - 1]) && (i + 1 == text.size() || !cased(text[i + 1])))
        text[i] = U'\u03c2';
    text = nfkd(map(lower_, text));
    if (language == "zh") {
      text = cangjie(text);
    } else if (language == "ja") {
      // shortcut: the publisher reads kanji as hiragana with pykakasi (GPL-3.0, not portable); refuse them until
      // this port has its own reading dictionary.
      for (const char32_t c : text)
        if (c >= 0x4E00 && c <= 0x9FFF)
          throw std::invalid_argument("Japanese kanji are not supported yet: write the text in kana");
    } else if (language == "ko") {
      while (!text.empty() && in(pyspace_, text.back())) text.pop_back();
      size_t start = 0;
      while (start < text.size() && in(pyspace_, text[start])) ++start;
      text.erase(0, start);
    }
    text = decode_utf8("[" + language + "]") + text;
  }
  const std::string utf8 = encode_utf8(text);
  std::string spaced;
  for (const char c : utf8) spaced += c == ' ' ? std::string("[SPACE]") : std::string(1, c);

  std::vector<int32_t> ids;
  const auto bpe = [&](const std::u32string& word) {
    std::vector<std::string> parts;
    std::vector<bool> known;
    for (const char32_t c : word) {
      parts.push_back(encode_utf8(std::u32string(1, c)));
      known.push_back(vocab_.count(parts.back()) > 0);
    }
    while (parts.size() > 1) {
      int32_t best = std::numeric_limits<int32_t>::max();
      size_t at = 0;
      for (size_t i = 0; i + 1 < parts.size(); ++i) {
        if (!known[i] || !known[i + 1]) continue;
        const auto rank = ranks_.find(parts[i] + " " + parts[i + 1]);
        if (rank != ranks_.end() && rank->second < best) best = rank->second, at = i;
      }
      if (best == std::numeric_limits<int32_t>::max()) break;
      parts[at] += parts[at + 1];
      parts.erase(parts.begin() + at + 1);
      known.erase(known.begin() + at + 1);
    }
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto found = known[i] ? vocab_.find(parts[i]) : vocab_.end();
      ids.push_back(found == vocab_.end() ? unknown_ : found->second);
    }
  };
  const auto split = [&](const std::string& piece) {  // HF Whitespace: \w+|[^\w\s]+
    const std::u32string chars = decode_utf8(piece);
    std::u32string run;
    bool run_word = false;
    for (const char32_t c : chars) {
      if (in(space_, c)) {
        if (!run.empty()) bpe(run);
        run.clear();
        continue;
      }
      const bool word = in(word_, c);
      if (!run.empty() && word != run_word) {
        bpe(run);
        run.clear();
      }
      run_word = word;
      run.push_back(c);
    }
    if (!run.empty()) bpe(run);
  };
  // added tokens are matched on the raw text first (leftmost, then longest), the rest is split and merged
  size_t start = 0;
  for (size_t i = 0; i < spaced.size();) {
    const std::pair<std::string, int32_t>* hit = nullptr;
    for (const auto& token : added_)
      if (spaced.compare(i, token.first.size(), token.first) == 0) {
        hit = &token;
        break;
      }
    if (!hit) {
      ++i;
      continue;
    }
    if (i > start) split(spaced.substr(start, i - start));
    ids.push_back(hit->second);
    i += hit->first.size();
    start = i;
  }
  if (start < spaced.size()) split(spaced.substr(start));
  return ids;
}

}  // namespace mm_chatterbox
