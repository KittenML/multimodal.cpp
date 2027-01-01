#include "text.h"

#include <algorithm>

namespace mm_qwen3_aligner {
namespace {

constexpr char32_t kHangul = 0xAC00, kLead = 0x1100, kVowel = 0x1161, kTail = 0x11A7;
constexpr char32_t kLeads = 19, kVowels = 21, kTails = 28;
constexpr int64_t kCompatible = 256;  // marks a compatible decomposition's index

bool ideograph(char32_t c) {
  constexpr char32_t kRanges[][2] = {{0x4E00, 0x9FFF},   {0x3400, 0x4DBF},   {0x20000, 0x2A6DF}, {0x2A700, 0x2B73F},
                                     {0x2B740, 0x2B81F}, {0x2B820, 0x2CEAF}, {0xF900, 0xFAFF}};
  return std::any_of(std::begin(kRanges), std::end(kRanges), [c](const auto& r) { return c >= r[0] && c <= r[1]; });
}

void append_utf8(std::string* out, char32_t c) {
  const auto put = [&](char32_t byte) { out->push_back(static_cast<char>(byte)); };
  if (c < 0x80) {
    put(c);
  } else if (c < 0x800) {
    put(0xC0 | c >> 6), put(0x80 | (c & 63));
  } else if (c < 0x10000) {
    put(0xE0 | c >> 12), put(0x80 | (c >> 6 & 63)), put(0x80 | (c & 63));
  } else {
    put(0xF0 | c >> 18), put(0x80 | (c >> 12 & 63)), put(0x80 | (c >> 6 & 63)), put(0x80 | (c & 63));
  }
}

// The length of an English contraction at the start of the text, which the tokenizer keeps apart: 's, 't, 're, 've, 'm, 'll, 'd.
size_t contraction(std::u32string_view text) {
  const auto at = [&](size_t i) {
    const char32_t c = i < text.size() ? text[i] : 0;
    return c == 0x17F ? U's' : c >= 'A' && c <= 'Z' ? c + 32 : c;
  };
  if (at(0) != '\'') return 0;
  const char32_t a = at(1), b = at(2);
  if (a == 's' || a == 't') return 2;
  if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e')) return 3;
  if (a == 'm') return 2;
  if (a == 'l' && b == 'l') return 3;
  return a == 'd' ? 2 : 0;
}

}  // namespace

std::u32string from_utf8(std::string_view text) {
  std::u32string out;
  out.reserve(text.size());
  for (size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    const size_t length = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    char32_t c = length == 1 ? lead : lead & (0x7F >> length);
    for (size_t j = 1; j < length && i + j < text.size(); ++j) c = c << 6 | (static_cast<unsigned char>(text[i + j]) & 63);
    out.push_back(c);
    i += length;
  }
  return out;
}

std::string to_utf8(std::u32string_view text) {
  std::string out;
  for (const char32_t c : text) append_utf8(&out, c);
  return out;
}

int64_t text_key(std::u32string_view text) {  // FNV-1a of the UTF-8 bytes
  std::string bytes;
  uint64_t key = 0xCBF29CE484222325;
  for (const char32_t c : text) {
    bytes.clear();
    append_utf8(&bytes, c);
    for (const char byte : bytes) key = (key ^ static_cast<unsigned char>(byte)) * 0x100000001B3;
  }
  return static_cast<int64_t>(key);
}

Unicode::Unicode(const Pack& pack)
    : classes_(pack.table("unicode.classes")), combining_(pack.table("unicode.combining")), decompose_(pack.table("unicode.decompose")),
      compose_(pack.table("unicode.compose")), lower_(pack.table("unicode.lower")) {}

std::u32string Unicode::normalize(std::u32string_view text, bool compatible) const {
  if (std::all_of(text.begin(), text.end(), [](char32_t c) { return c < 0x80; })) return std::u32string(text);
  std::u32string parts;
  for (const char32_t c : text) {
    if (const char32_t s = c - kHangul; c >= kHangul && s < kLeads * kVowels * kTails) {
      parts += {kLead + s / (kVowels * kTails), kVowel + s % (kVowels * kTails) / kTails};
      if (s % kTails) parts += kTail + s % kTails;
      continue;
    }
    int64_t index = compatible && decompose_.find(pair_key(c, kCompatible)) ? kCompatible : 0;
    const int32_t* part = decompose_.find(pair_key(c, index));
    if (!part) parts += c;
    for (; part; part = decompose_.find(pair_key(c, ++index))) parts += static_cast<char32_t>(*part);
  }
  // Marks after a character are put in their classes' order.
  std::vector<int32_t> marks;
  for (const char32_t c : parts) marks.push_back(combining_.run(c));
  for (size_t i = 1; i < parts.size(); ++i) {
    for (size_t j = i; j > 0 && marks[j] > 0 && marks[j - 1] > marks[j]; --j) {
      std::swap(marks[j], marks[j - 1]);
      std::swap(parts[j], parts[j - 1]);
    }
  }
  std::u32string out;
  size_t starter = std::u32string::npos;  // where the last character with class 0 is
  int32_t last = 0;                       // the class of the one before, if it did not join the starter
  for (size_t i = 0; i < parts.size(); ++i) {
    const char32_t c = parts[i];
    if (starter != std::u32string::npos && (last < marks[i] || (last == 0 && out.size() == starter + 1))) {
      char32_t& base = out[starter];
      if (base - kLead < kLeads && c - kVowel < kVowels) {
        base = kHangul + ((base - kLead) * kVowels + (c - kVowel)) * kTails;
        continue;
      }
      if (base >= kHangul && base - kHangul < kLeads * kVowels * kTails && (base - kHangul) % kTails == 0 && c > kTail &&
          c - kTail < kTails) {
        base += c - kTail;
        continue;
      }
      if (const int32_t* joined = compose_.find(pair_key(base, c))) {
        base = static_cast<char32_t>(*joined);
        continue;
      }
    }
    if (marks[i] == 0) starter = out.size();
    last = marks[i];
    out += c;
  }
  return out;
}

Text::Text(const Pack& pack)
    : unicode_(pack), japanese_(pack), merges_(pack.table("tokenizer.merges")), korean_(pack.table("korean.words")),
      bytes_(pack.integers("tokenizer.bytes")) {
  if (bytes_.size() != 256) Pack::fail("tokenizer.bytes is not complete");
}

std::u32string Text::clean(std::u32string_view word) const {
  std::u32string out;
  for (const char32_t c : word) {
    const auto kind = unicode_.classify(c);
    if (c == '\'' || kind == Unicode::kLetter || kind == Unicode::kNumber) out += c;
  }
  return out;
}

std::vector<std::u32string> Text::words(std::u32string_view text, Splitter splitter) const {
  std::vector<std::u32string> words;
  const auto keep = [&](std::u32string word) {
    if (!word.empty()) words.push_back(std::move(word));
  };
  if (splitter == Splitter::kJapanese) {
    for (const auto& word : japanese_.split(text, unicode_)) keep(clean(word));
    return words;
  }
  for (size_t i = 0; i < text.size();) {
    const auto space = [&](size_t at) { return unicode_.classify(text[at]) == Unicode::kSpace; };
    if (space(i)) {
      ++i;
      continue;
    }
    const size_t begin = i;
    while (i < text.size() && !space(i)) ++i;
    const std::u32string_view token = text.substr(begin, i - begin);
    if (splitter == Splitter::kKorean) {
      // The longest beginning that the dictionary has, of two characters or more, is a word and the rest another.
      size_t length = token.size();
      while (length > 1 && !korean_.find(text_key(token.substr(0, length)))) --length;
      if (length < 2 || token.size() < 3) length = token.size();
      keep(clean(token.substr(0, length)));
      keep(clean(token.substr(length)));
      continue;
    }
    std::u32string word;
    for (const char32_t c : clean(token)) {
      if (ideograph(c)) {
        keep(std::move(word));
        word.clear();
        keep({c});
      } else {
        word += c;
      }
    }
    keep(std::move(word));
  }
  return words;
}

// Byte pairs merge, those with the lowest new token first and from left to right.
void Text::merge(std::vector<int32_t>& tokens) const {
  while (tokens.size() > 1) {
    int32_t best = INT32_MAX;
    std::vector<int32_t> merged(tokens.size() - 1);
    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
      merged[i] = merges_.from(pair_key(tokens[i], tokens[i + 1]), INT32_MAX);
      best = std::min(best, merged[i]);
    }
    if (best == INT32_MAX) return;
    size_t out = 0;
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (i < merged.size() && merged[i] == best) {
        tokens[out++] = best;
        ++i;
      } else {
        tokens[out++] = tokens[i];
      }
    }
    tokens.resize(out);
  }
}

void Text::tokenize(std::u32string_view word, std::vector<int32_t>* tokens) const {
  const std::u32string text = unicode_.normalize(word, false);
  const auto kind = [&](size_t i) { return i < text.size() ? unicode_.classify(text[i]) : Unicode::kSpace; };
  for (size_t i = 0; i < text.size();) {
    size_t end = i + contraction(std::u32string_view(text).substr(i));
    if (end == i) {
      const bool letters = kind(i) == Unicode::kLetter || (kind(i) == Unicode::kOther && kind(i + 1) == Unicode::kLetter);
      ++end;
      if (letters) {
        while (kind(end) == Unicode::kLetter) ++end;
      } else if (kind(i) == Unicode::kOther) {
        while (kind(end) == Unicode::kOther) ++end;
      }
    }
    std::vector<int32_t> piece;
    for (const char byte : to_utf8(std::u32string_view(text).substr(i, end - i))) piece.push_back(bytes_[static_cast<unsigned char>(byte)]);
    merge(piece);
    tokens->insert(tokens->end(), piece.begin(), piece.end());
    i = end;
  }
}

}  // namespace mm_qwen3_aligner
