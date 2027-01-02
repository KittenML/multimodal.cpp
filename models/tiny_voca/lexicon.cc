#include "lexicon.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mm_tiny_voca {
namespace {

using namespace std::string_view_literals;

// Append-only inventory from dizione.
constexpr int32_t bos = 1, eos = 2, space = 3, unknown = 4;
constexpr int32_t first_punctuation = 5;
constexpr std::array punctuation{","sv, "."sv, "?"sv, "!"sv, ";"sv, ":"sv,
                                 "\""sv, "'"sv, "("sv, ")"sv, "—"sv, "…"sv};
constexpr int32_t first_phone = first_punctuation + punctuation.size();
constexpr std::ptrdiff_t first_vowel = 26;
constexpr std::array phones{
    "p"sv, "b"sv, "t"sv, "d"sv, "k"sv, "ɡ"sv, "f"sv, "v"sv, "θ"sv, "ð"sv, "s"sv, "z"sv, "ʃ"sv, "ʒ"sv,
    "h"sv, "m"sv, "n"sv, "ŋ"sv, "l"sv, "ɹ"sv, "j"sv, "w"sv, "tʃ"sv, "dʒ"sv, "ɾ"sv, "ʔ"sv,
    "ə"sv, "ɐ"sv, "ɚ"sv, "ᵻ"sv, "ɪ"sv, "i"sv, "iː"sv, "ɛ"sv, "æ"sv, "ʌ"sv, "ɑː"sv, "ɔ"sv, "ɔː"sv,
    "ʊ"sv, "uː"sv, "ɜː"sv, "eɪ"sv, "aɪ"sv, "ɔɪ"sv, "oʊ"sv, "aʊ"sv, "iə"sv, "oː"sv,
    "ɑːɹ"sv, "ɔːɹ"sv, "oːɹ"sv, "ɪɹ"sv, "ɛɹ"sv, "ʊɹ"sv, "aɪɚ"sv, "aɪə"sv, "əl"sv, "n̩"sv,
};
static_assert(first_phone + phones.size() == 76);
constexpr auto primary = "ˈ"sv;
constexpr auto secondary = "ˌ"sv;
constexpr auto whitespace = " \t\r\n\v\f"sv;

}  // namespace

int32_t phone_token(std::string_view symbol) {
  const auto it = std::find(phones.begin(), phones.end(), symbol);
  if (it == phones.end()) throw std::invalid_argument("unknown tiny-voca phoneme");
  return first_phone + static_cast<int32_t>(it - phones.begin());
}

bool is_vowel(int32_t token) {
  return token >= first_phone + first_vowel && token < first_phone + static_cast<int32_t>(phones.size());
}

void promote_word_stress(std::span<Phone> word) {
  if (std::any_of(word.begin(), word.end(), [](const Phone& phone) { return phone.stress == 1; })) return;
  const auto secondary = std::find_if(word.rbegin(), word.rend(), [](const Phone& phone) { return phone.stress == 2; });
  if (secondary != word.rend()) {
    secondary->stress = 1;
    return;
  }
  const auto vowel = std::find_if(word.begin(), word.end(), [](const Phone& phone) { return is_vowel(phone.token); });
  if (vowel != word.end()) vowel->stress = 1;
}

Lexicon::Lexicon(std::string tsv) : tsv_(std::move(tsv)) {
  if (tsv_.size() > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("Tiny-voca dictionary exceeds the indexed file size");
  }
  const std::string_view source(tsv_);
  for (std::size_t start = 0; start < source.size();) {
    const auto newline = source.find('\n', start);
    const auto finish = std::min(newline, source.size());
    auto end = finish;
    if (end > start && source[end - 1] == '\r') --end;
    if (end > start) {
      const auto line = source.substr(start, end - start);
      const auto tab = line.find('\t');
      if (tab == 0 || tab == std::string_view::npos || tab + 1 == line.size()) {
        throw std::invalid_argument("Malformed tiny-voca pronunciation row");
      }
      const Row row{static_cast<uint32_t>(start), static_cast<uint32_t>(start + tab),
                    static_cast<uint32_t>(end)};
      if (!rows_.empty() && word(rows_.back()) >= word(row)) {
        throw std::invalid_argument("Tiny-voca dictionary words are duplicated or unsorted");
      }
      rows_.push_back(row);
    }
    start = newline == std::string_view::npos ? source.size() : newline + 1;
  }
}

std::string_view Lexicon::word(const Row& row) const {
  return std::string_view(tsv_).substr(row.begin, row.separator - row.begin);
}

std::optional<std::string_view> Lexicon::pronunciation(std::string_view key) const {
  const auto entry = std::lower_bound(rows_.begin(), rows_.end(), key,
                                      [&](const Row& row, std::string_view target) { return word(row) < target; });
  if (entry == rows_.end() || word(*entry) != key) return std::nullopt;
  return std::string_view(tsv_).substr(entry->separator + 1, entry->end - entry->separator - 1);
}

std::vector<Phone> parse_pronunciation(std::string_view pronunciation) {
  std::vector<Phone> result;
  while (true) {
    const auto first = pronunciation.find_first_not_of(whitespace);
    if (first == std::string_view::npos) break;
    pronunciation.remove_prefix(first);
    const auto length = pronunciation.find_first_of(whitespace);
    auto symbol = pronunciation.substr(0, length);
    pronunciation.remove_prefix(std::min(length, pronunciation.size()));

    int32_t stress = 0;
    if (symbol.starts_with(primary)) {
      stress = 1;
      symbol.remove_prefix(primary.size());
    } else if (symbol.starts_with(secondary)) {
      stress = 2;
      symbol.remove_prefix(secondary.size());
    }
    const auto token = phone_token(symbol);
    if (stress && !is_vowel(token)) throw std::invalid_argument("Invalid stress in tiny-voca pronunciation");
    result.push_back({token, stress});
  }
  return result;
}

PronunciationTokens tokenize_pronunciation(std::span<const PronunciationPiece> pieces) {
  PronunciationTokens result;
  const auto append = [&](int32_t id, int32_t stress = 0) {
    result.ids.push_back(id);
    result.stress.push_back(stress);
  };
  append(bos);
  bool pronounced = false;
  for (const auto& piece : pieces) {
    if (const auto* mark = std::get_if<std::string_view>(&piece)) {
      const auto it = std::find(punctuation.begin(), punctuation.end(), *mark);
      if (it == punctuation.end()) throw std::invalid_argument("invalid tiny-voca punctuation");
      const int32_t token = first_punctuation + static_cast<int32_t>(it - punctuation.begin());
      if (result.ids.back() != token) append(token);
      continue;
    }
    for (const auto& word : std::get<std::span<const std::vector<Phone>>>(piece)) {
      if (result.ids.back() >= first_phone || result.ids.back() == unknown) append(space);
      for (const auto& phone : word) {
        if (phone.token == unknown) {
          append(unknown);
        } else {
          if (phone.token < first_phone || phone.token >= first_phone + static_cast<int32_t>(phones.size()) ||
              phone.stress < 0 || phone.stress > 2) {
            throw std::invalid_argument("invalid tiny-voca phone token");
          }
          append(phone.token, phone.stress);
        }
        pronounced = true;
      }
    }
  }
  if (!pronounced) throw NothingToPronounce("the text has nothing to pronounce");
  append(eos);
  return result;
}

}  // namespace mm_tiny_voca
