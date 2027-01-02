#include "written_frontend.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace mm_tiny_voca {
namespace {

struct PhraseMatch {
  const LexicalPronunciation* entry = nullptr;
  std::string spelling;
  std::size_t end = 0;
};

PhraseMatch longest_phrase(std::span<const WrittenToken> tokens, std::size_t begin, std::size_t end,
                           const LexicalTables& lexical, const OverridesWord& overrides) {
  PhraseMatch result;
  std::string spelling;
  const std::size_t limit = begin + std::min(end - begin, lexical.maximum_phrase_words());
  for (std::size_t i = begin; i < limit; ++i) {
    const auto& word = std::get<WrittenWord>(tokens[i]);
    if (word.inline_phones || word.spell || (word.attach && i != begin) || (overrides && overrides(word.spelling))) break;
    if (i != begin) spelling += ' ';
    spelling += word.spelling;
    if (i != begin) {
      if (const auto* entry = lexical.phrase(spelling)) result = {entry, spelling, i + 1};
    }
  }
  return result;
}

std::vector<std::vector<Phone>> pronounce_clause(std::span<const WrittenToken> tokens, std::size_t begin,
                                                std::size_t end, const LexicalTables& lexical,
                                                const WordPronunciation& pronounce, const OverridesWord& overrides,
                                                const NamePronunciation& name) {
  std::vector<ClauseUnit> units;
  std::vector<std::string> phrase_spellings;
  units.reserve(end - begin);
  phrase_spellings.reserve(end - begin);
  for (std::size_t i = begin; i < end;) {
    const auto& word = std::get<WrittenWord>(tokens[i]);
    if (name && !word.inline_phones && !word.spell) {
      auto named = name(i, end);
      if (!named.empty()) {
        if (named.size() < 2 || named.size() > end - i) throw std::invalid_argument("invalid Dizione name span");
        for (std::size_t j = 0; j < named.size(); ++j) {
          units.push_back({std::get<WrittenWord>(tokens[i + j]).spelling, std::move(named[j]),
                           StressClass::AsWritten, std::nullopt, j == 0 && word.attach});
        }
        i += named.size();
        continue;
      }
    }
    auto match = longest_phrase(tokens, i, end, lexical, overrides);
    if (!match.entry) {
      if (word.inline_phones) {
        units.push_back({word.spelling, *word.inline_phones, StressClass::AsWritten, std::nullopt, word.attach});
      } else {
        const auto* entry = word.spell ? nullptr : lexical.function_word(word.spelling);
        auto unit = pronounce(word, i, entry);
        unit.word = word.spelling;
        unit.attach = word.attach;
        units.push_back(std::move(unit));
      }
      ++i;
      continue;
    }
    const auto& entry = *match.entry;
    if (entry.words.size() == 1) {
      phrase_spellings.push_back(std::move(match.spelling));
      units.push_back({phrase_spellings.back(), entry.words.front(), entry.stress_class, entry.final, word.attach});
    } else {
      for (std::size_t j = 0; j < entry.words.size(); ++j) {
        units.push_back({std::get<WrittenWord>(tokens[i + j]).spelling, entry.words[j], entry.stress_class,
                         std::nullopt, j == 0 && word.attach});
      }
    }
    i = match.end;
  }
  return resolve_clause(units);
}

}  // namespace

PronunciationTokens pronounce_written_tokens(std::span<const WrittenToken> tokens, const LexicalTables& lexical,
                                            const WordPronunciation& pronounce, const OverridesWord& overrides, const NamePronunciation& name) {
  std::vector<PronunciationPiece> pieces;
  std::vector<std::vector<std::vector<Phone>>> clauses;
  pieces.reserve(tokens.size());
  clauses.reserve(tokens.size());
  std::size_t begin = 0;
  for (std::size_t i = 0; i <= tokens.size(); ++i) {
    const auto* mark = i < tokens.size() ? std::get_if<std::string_view>(&tokens[i]) : nullptr;
    if (i != tokens.size() && !mark) continue;
    if (begin < i) {
      clauses.push_back(pronounce_clause(tokens, begin, i, lexical, pronounce, overrides, name));
      pieces.emplace_back(std::span<const std::vector<Phone>>(clauses.back()));
    }
    if (mark) pieces.emplace_back(*mark);
    begin = i + 1;
  }
  return tokenize_pronunciation(pieces);
}

}  // namespace mm_tiny_voca
