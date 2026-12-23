// How a word sounds, given in the text: [Kokoro](/kˈOkəɹO/).
#pragma once
#include <algorithm>
#include <functional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../marked_words.h"

namespace mm_kokoro {

inline size_t first_vowel(const std::string& sounds, size_t from) {
  size_t first = std::string::npos;
  for (const char* vowel : {"a", "e", "i", "o", "u", "y", "A", "I", "O", "Q", "W", "Y", "æ", "ø", "œ", "ɐ", "ɑ", "ɒ", "ɔ", "ə", "ɘ",
                            "ɚ", "ɛ", "ɜ", "ɤ", "ɨ", "ɪ", "ɯ", "ɵ", "ɶ", "ʉ", "ʊ", "ʌ", "ʏ", "ᵊ", "ᵻ"})
    first = std::min(first, sounds.find(vowel, from));
  return first;
}

// The sounds of a word in the notation of dictionaries as Kokoro writes them. Its own notation stays as it is.
inline std::string kokoro_sounds(std::string sounds, const std::string& lang) {
  const auto replace = [&](const std::string& from, const std::string& to) {
    for (size_t at = 0; (at = sounds.find(from, at)) != std::string::npos; at += to.size()) sounds.replace(at, from.size(), to);
  };
  for (const auto& [from, to] : {std::pair{"\u0361", ""}, {"\u032F", ""}, {"‿", ""}, {"(", ""}, {")", ""}, {":", "ː"}, {"g", "ɡ"},
                                 {"ɫ", "l"}, {"l\u0329", "ᵊl"}, {"m\u0329", "ᵊm"}, {"n\u0329", "ᵊn"}, {"tʃ", "ʧ"}, {"dʒ", "ʤ"}})
    replace(from, to);
  if (lang == "a" || lang == "b")
    for (const auto& [from, to] : {std::pair{"eɪ", "A"}, {"aɪ", "I"}, {"oʊ", "O"}, {"əʊ", "Q"}, {"aʊ", "W"}, {"ɔɪ", "Y"},
                                   {"ɚ", "əɹ"}, {"ɝ", "ɜɹ"}, {"r", "ɹ"}, {"ɾ", "T"}})
      replace(from, to);
  if (lang == "a") replace("ː", "");
  static const std::regex syllable("\\.(?=[^ .])");  // "ˈwʊs.tər": Kokoro would pause at the dot
  sounds = std::regex_replace(sounds, syllable, "");
  // Dictionaries mark the stress before the syllable, "ˈwʊstər". Kokoro learned it before the vowel, "wˈʊstəɹ".
  for (size_t at = 0; at + 1 < sounds.size(); ++at) {
    const std::string stress = sounds.substr(at, 2);
    if (stress != "ˈ" && stress != "ˌ") continue;
    const size_t vowel = first_vowel(sounds, at + 2);
    if (vowel == std::string::npos || sounds.find(' ', at) < vowel) continue;
    sounds.erase(at, 2).insert(vowel - 2, stress);
    at = vowel - 1;
  }
  return sounds;
}

// The phonemes of `text`, where [Kokoro](/kˈOkəɹO/) says how a word sounds, as in Kokoro's Python package. `vocab` has
// the sounds that the model knows, or nothing if they are not known.
inline std::string phonemize(const std::string& text, const std::string& lang, const std::string& vocab,
                             const std::function<std::string(const std::string&)>& g2p) {
  std::vector<std::string> parts, sounds;  // the text before, between and after the marks
  size_t rest = 0;
  while (const auto marked = next_marked_word(text, rest)) {
    parts.push_back(text.substr(rest, marked->open - rest));
    sounds.push_back(kokoro_sounds(text.substr(marked->sounds, marked->close - marked->sounds), lang));
    rest = marked->end;
    const auto& given = sounds.back();
    for (size_t at = 0, size; !vocab.empty() && at < given.size(); at += size) {
      size = 1;
      while (at + size < given.size() && (given[at + size] & 0xC0) == 0x80) ++size;
      if (vocab.find(given.substr(at, size)) == std::string::npos)
        throw std::runtime_error("Kokoro has no sound \"" + given.substr(at, size) + "\" for " + text.substr(marked->open, rest - marked->open));
    }
  }
  parts.push_back(text.substr(rest));
  if (sounds.empty()) return g2p(text);

  // A made-up word stands in for each marked one, because the words around it depend on it: "to" is "tə" before a
  // consonant, "tʊ" before a vowel and "tu" at the end. Then its phonemes are replaced, whatever their stress is.
  std::string plain = text;
  std::transform(plain.begin(), plain.end(), plain.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; });
  const std::string vowel = "akabiki", consonant = "zaviby";  // read alike in every language, whatever is next to them
  if (lang != "j" && lang != "z" && plain.find(vowel) == std::string::npos && plain.find(consonant) == std::string::npos) {
    const auto stand_in = [&](size_t i) {
      const size_t start = sounds[i].compare(0, 2, "ˈ") && sounds[i].compare(0, 2, "ˌ") ? 0 : 2;
      return first_vowel(sounds[i], start) == start ? vowel : consonant;
    };
    std::string whole = parts[0];
    for (size_t i = 0; i < sounds.size(); ++i) whole += stand_in(i) + parts[i + 1];
    const auto unstressed = [](const std::string& phonemes, std::vector<size_t>* from) {
      std::string out;
      for (size_t i = 0; i < phonemes.size(); ++i) {
        if (!phonemes.compare(i, 2, "ˈ") || !phonemes.compare(i, 2, "ˌ")) { ++i; continue; }
        if (from) from->push_back(i);
        out += phonemes[i];
      }
      return out;
    };
    std::vector<size_t> from;
    std::vector<std::pair<size_t, size_t>> found;  // where each made-up word is in the phonemes
    std::string phonemes = g2p(whole);
    const std::string line = unstressed(phonemes, &from), v = unstressed(g2p(vowel), nullptr), c = unstressed(g2p(consonant), nullptr);
    for (size_t i = 0, at = 0; i < sounds.size() && !v.empty() && !c.empty(); ++i) {
      const std::string& word = stand_in(i) == vowel ? v : c;
      if ((at = line.find(word, at)) == std::string::npos) break;
      size_t start = from[at];
      while (start >= 2 && (!phonemes.compare(start - 2, 2, "ˈ") || !phonemes.compare(start - 2, 2, "ˌ"))) start -= 2;
      at += word.size();
      found.push_back({start, from[at - 1] + 1});
    }
    size_t heard = 0;  // a word of the text can sound like a made-up one
    for (const auto* word : {&v, &c})
      for (size_t at = 0; !word->empty() && (at = line.find(*word, at)) != std::string::npos; at += word->size()) ++heard;
    if (found.size() == sounds.size() && heard == sounds.size()) {
      for (size_t i = found.size(); i-- > 0;) phonemes.replace(found[i].first, found[i].second - found[i].first, sounds[i]);
      return phonemes;
    }
  }
  std::string out;  // Chinese, Japanese, or a language that reads the made-up word in several ways
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out += " " + sounds[i - 1] + " ";
    if (parts[i].find_first_not_of(' ') != std::string::npos) out += g2p(parts[i]);
  }
  return out;
}

}  // namespace mm_kokoro
