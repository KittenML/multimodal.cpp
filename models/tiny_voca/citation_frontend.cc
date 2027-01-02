#include "citation_frontend.h"

#include "morphology.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace mm_tiny_voca {
namespace {

void settle_stress(std::span<Phone> phones) {
  std::vector<size_t> vowels;
  size_t primary = phones.size();
  for (size_t i = 0; i < phones.size(); ++i) {
    if (!is_vowel(phones[i].token)) continue;
    vowels.push_back(i);
    if (phones[i].stress == 1) {
      if (primary != phones.size()) phones[primary].stress = 2;
      primary = i;
    }
  }
  for (size_t i = 0; i < vowels.size(); ++i) {
    auto& phone = phones[vowels[i]];
    if (phone.stress == 2 && ((i > 0 && phones[vowels[i - 1]].stress == 1) ||
                             (i + 1 < vowels.size() && phones[vowels[i + 1]].stress == 1))) phone.stress = 0;
  }
}

bool lower_letter(char c) { return c >= 'a' && c <= 'z'; }

}  // namespace

CitationFrontend::CitationFrontend(const Lexicon& lexicon, const LexicalTables& lexical, const Exceptions& exceptions,
                                   const G2PAlignment& alignment, const G2PLetterNames& letter_names,
                                   UnknownWord guess, const Homographs* homographs)
    : lexicon_(lexicon), lexical_(lexical), exceptions_(exceptions), alignment_(alignment), letter_names_(letter_names),
      guess_(std::move(guess)), homographs_(homographs), exception_revision_(exceptions.revision()) {
  if (!guess_) throw std::invalid_argument("Dizione citation resolver requires an unknown-word callback");
}

std::optional<std::vector<Phone>> CitationFrontend::known(std::string_view spelling) const {
  if (auto found = exceptions_.word(spelling, alignment_)) return std::move(found->pronunciation.front());
  if (auto found = lexicon_.pronunciation(spelling)) return parse_pronunciation(*found);
  return std::nullopt;
}

std::optional<Citation> CitationFrontend::from_parts(std::string_view spelling) {
  if (spelling.ends_with("'s") && spelling.size() > 3) {
    auto head = from_parts(spelling.substr(0, spelling.size() - 2));
    if (head) head->phones = plural_phones(head->phones);
    return head;
  }
  const auto root = spelling.ends_with('s') ? spelling.substr(0, spelling.size() - 1) : spelling;
  if (root.ends_with("leigh") && root.size() >= 7 && lower_letter(root[root.size() - 6]) &&
      lower_letter(root[root.size() - 7])) {
    auto replacement = std::string(root.substr(0, root.size() - 5)) + "ley";
    if (root.size() != spelling.size()) replacement += 's';
    return word(replacement);
  }
  for (std::string_view tail : {"viruses", "virus"}) {
    if (!spelling.ends_with(tail) || spelling.size() <= tail.size() + 2) continue;
    if (auto second = known(tail)) {
      auto first = word(spelling.substr(0, spelling.size() - tail.size()));
      auto joined = compound_phones(first.phones, *second);
      settle_stress(joined);
      promote_word_stress(joined);
      return Citation{std::move(joined), first.source == CitationSource::model ? CitationSource::model : CitationSource::ending};
    }
  }
  return std::nullopt;
}

void CitationFrontend::clear_cache() {
  cache_.clear();
  exception_revision_ = exceptions_.revision();
}

Citation CitationFrontend::word(std::string_view spelling) {
  if (exception_revision_ != exceptions_.revision()) clear_cache();
  if (const auto found = cache_.find(spelling); found != cache_.end()) return found->second;
  const auto resolve = [&]() -> Citation {
    if (auto item = known(spelling)) return {std::move(*item), CitationSource::dictionary};
    const auto lookup = [&](std::string_view word) { return known(word); };
    const auto ordinary = [&](std::string_view word) -> std::optional<std::vector<Phone>> {
      if (word.size() < 3) return std::nullopt;
      for (std::string_view ending : {"s", "es", "ed", "ing"}) {
        if (lexicon_.pronunciation(std::string(word) + std::string(ending))) return known(word);
      }
      return std::nullopt;
    };
    if (auto derived = derive_phones(spelling, lookup, ordinary)) {
      settle_stress(*derived);
      return {std::move(*derived), CitationSource::ending};
    }
    if (auto item = from_parts(spelling)) return std::move(*item);
    if (spelling.size() > 3 && spelling.ends_with("'s")) {
      return {plural_phones(guess_(spelling.substr(0, spelling.size() - 2))), CitationSource::model};
    }
    return {guess_(spelling), CitationSource::model};
  };
  auto result = resolve();
  cache_.emplace(std::string(spelling), result);
  return result;
}

PronunciationTokens CitationFrontend::pronounce(std::span<const WrittenToken> tokens) {
  std::vector<std::string> written;
  written.reserve(tokens.size());
  for (const auto& token : tokens) {
    if (const auto* mark = std::get_if<std::string_view>(&token)) written.emplace_back(*mark);
    else {
      const auto& item = std::get<WrittenWord>(token);
      written.emplace_back(!item.raw.empty() ? item.raw : !item.spelling.empty() ? item.spelling : "x");
    }
  }
  const auto overrides = [&](std::string_view spelling) { return exceptions_.contains_override(spelling); };
  const auto name = [&](size_t first, size_t end) -> std::vector<std::vector<Phone>> {
    std::vector<ExceptionWord> context;
    const auto limit = std::min(end - first, exceptions_.maximum_name_words());
    context.reserve(limit);
    for (size_t offset = 0; offset < limit; ++offset) {
      const auto i = first + offset;
      const auto& item = std::get<WrittenWord>(tokens[i]);
      context.push_back({item.spelling, item.inline_phones.has_value(), item.spell, item.attach});
    }
    auto chosen = exceptions_.name(context, alignment_);
    return chosen ? std::move(chosen->pronunciation) : std::vector<std::vector<Phone>>{};
  };
  const auto pronunciation = [&](const WrittenWord& item, size_t index, const LexicalPronunciation* lexical) -> ClauseUnit {
    auto result = [&](std::vector<Phone> phones) {
      return ClauseUnit{item.spelling, std::move(phones), StressClass::AsWritten, std::nullopt, item.attach};
    };
    if (item.spell) return result(spell_g2p_word(item.spelling, letter_names_));
    if (overrides(item.spelling)) return result(std::move(exceptions_.word(item.spelling, alignment_)->pronunciation.front()));
    if (homographs_ && !exceptions_.contains_builtin(item.spelling)) {
      if (auto choice = homographs_->choose(item.spelling, written, index, item.attach)) {
        auto phones = parse_pronunciation(choice->phones);
        if (choice->plural) phones = plural_phones(phones);
        return result(std::move(phones));
      }
    }
    if (lexical) return {item.spelling, lexical->words.front(), lexical->stress_class, lexical->final, item.attach};
    return result(word(item.spelling).phones);
  };
  return pronounce_written_tokens(tokens, lexical_, pronunciation, overrides, name);
}

}  // namespace mm_tiny_voca
