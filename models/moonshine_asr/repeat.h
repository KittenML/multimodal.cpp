#pragma once

#include <algorithm>
#include <string>
#include <string_view>

namespace mm_moonshine {

// English only. Keep the original byte spans. An apostrophe, dash or quote is significant.
struct Boundary {
  using View = std::string_view;
  std::string left, word;

  static char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 'a' - 'A') : c; }
  static bool plain(View s) {
    return !s.empty() && s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") == View::npos;
  }
  static bool same(View a, View b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](char x, char y) { return lower(x) == lower(y); });
  }
  static View neighbour(View s) {
    // Ignore a closing quote after punctuation, never an apostrophe inside a word.
    constexpr View punctuation = ".,?!:;";
    if (s.size() > 1 && (s.back() == '\'' || s.back() == '"') && punctuation.find(s[s.size() - 2]) != View::npos)
      s.remove_suffix(1);
    if (!s.empty() && punctuation.find(s.back()) != View::npos) s.remove_suffix(1);
    return plain(s) ? s : View{};
  }

  // Don't edit across sentence punctuation, or without a word on either side.
  void remember(View text) {
    word.clear();
    auto end = text.rfind(' ');
    if (end == View::npos || !plain(text.substr(end + 1))) return;
    auto prefix = text.substr(0, end);
    left = neighbour(prefix.substr(prefix.rfind(' ') + 1));
    if (!left.empty()) word = text.substr(end + 1);
  }

  // Once the prefix differs, the worker can publish partial text as usual.
  bool possible(View text) const {
    if (word.empty() || text.empty() || text.front() != ' ') return false;
    text.remove_prefix(1);
    auto first = text.substr(0, text.find(' '));
    return same(first, View(word).substr(0, first.size())) && (first.size() == text.size() || first.size() == word.size());
  }
  View next(View text) const {
    size_t at = 1 + word.size();
    if (!possible(text) || at >= text.size() || text[at] != ' ') return {};
    text.remove_prefix(at + 1);
    return neighbour(text.substr(0, text.find(' ')));
  }

  // Require a single match between the same two neighbours. Another occurrence
  // elsewhere is harmless only if it shares neither neighbour with the match.
  bool confirms(View text, View audio_text) const {
    auto right = next(text);
    if (right.empty()) return false;
    View last;
    bool found = false;
    while (!audio_text.empty()) {
      size_t end = audio_text.find(' ');
      auto part = audio_text.substr(0, end);
      audio_text.remove_prefix(end == View::npos ? audio_text.size() : end + 1);
      if (same(neighbour(part), word)) {
        auto after = neighbour(audio_text.substr(0, audio_text.find(' ')));
        if (same(last, word) || same(after, word)) return false;
        if (same(last, left) || same(after, right)) {
          if (found || !same(part, word) || !same(last, left) || !same(after, right)) return false;
          found = true;
        }
      }
      last = neighbour(part);
    }
    return found;
  }
};

}  // namespace mm_moonshine
