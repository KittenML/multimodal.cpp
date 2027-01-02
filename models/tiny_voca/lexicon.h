#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace mm_tiny_voca {

struct Phone {
  int32_t token;
  int32_t stress;
};

int32_t phone_token(std::string_view symbol);
bool is_vowel(int32_t token);
void promote_word_stress(std::span<Phone> phones);

// Holds the pinned dizione TSV in a single buffer. Lookup takes an already
// normalized word. Its returned view is valid for the lifetime of the lexicon.
class Lexicon {
 public:
  explicit Lexicon(std::string tsv);
  std::optional<std::string_view> pronunciation(std::string_view word) const;
  std::size_t size() const { return rows_.size(); }

 private:
  struct Row {
    uint32_t begin;
    uint32_t separator;
    uint32_t end;
  };

  std::string_view word(const Row& row) const;

  std::string tsv_;
  std::vector<Row> rows_;
};

// The upstream TSV spells phones in IPA and prefixes vowel stress with ˈ or ˌ.
std::vector<Phone> parse_pronunciation(std::string_view pronunciation);

using PronunciationPiece = std::variant<std::string_view, std::span<const std::vector<Phone>>>;

struct PronunciationTokens {
  std::vector<int32_t> ids;
  std::vector<int32_t> stress;
};

class NothingToPronounce : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

// Each piece is one normalized punctuation mark or a sequence of pronounced words.
PronunciationTokens tokenize_pronunciation(std::span<const PronunciationPiece> pieces);

}  // namespace mm_tiny_voca
