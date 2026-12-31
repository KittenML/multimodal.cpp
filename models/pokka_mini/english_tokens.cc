#include "english_tokens.h"

#include <kt2n/textplan.h>

#include "json.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace mm_pokka {
namespace {

using kt2n::json::Value;
using kt2n::textplan::from_utf8;
using kt2n::textplan::py_isalpha;
using kt2n::textplan::py_isspace;
using kt2n::textplan::to_utf8;

using IdMap = std::unordered_map<std::string, int32_t>;

const Value& member(const Value& root, std::string_view key) {
  const auto* item = root.get(key);
  if (!item || !item->is_object()) throw std::runtime_error("missing Pokka frontend table " + std::string(key));
  return *item;
}

IdMap ids(const Value& object) {
  IdMap result;
  for (const auto& [key, value] : object.members()) {
    if (!value.is_int() || value.as_int() < 0 || value.as_int() >= 12160) {
      throw std::runtime_error("invalid Pokka frontend token ID for " + key);
    }
    result.emplace(key, static_cast<int32_t>(value.as_int()));
  }
  return result;
}

std::string lower(std::string_view word) {
  auto points = from_utf8(word);
  for (auto& point : points) {
    if ((point >= U'A' && point <= U'Z') || (point >= U'À' && point <= U'Ö') || (point >= U'Ø' && point <= U'Þ')) {
      point += 32;
    }
  }
  return to_utf8(points);
}

bool starts_word(std::string_view text) {
  if (text.empty()) return false;
  const auto points = from_utf8(text);
  return py_isalpha(points.front());
}

bool whitespace(std::string_view text) {
  const auto points = from_utf8(text);
  return !points.empty() && std::all_of(points.begin(), points.end(), py_isspace);
}

bool latin_letter(char32_t ch) {
  return (ch >= U'A' && ch <= U'Z') || (ch >= U'a' && ch <= U'z') || (ch >= U'À' && ch <= U'Ö')
      || (ch >= U'Ø' && ch <= U'ö') || (ch >= U'ø' && ch <= U'ÿ');
}

std::size_t override_end(std::u32string_view text, std::size_t i) {
  const auto close = text.find_first_of(U"[]", i + 1);
  if (close == std::u32string_view::npos || close == i + 1 || !text.substr(close).starts_with(U"](/")) return i;
  const auto slash = text.find(U'/', close + 3);
  if (slash == std::u32string_view::npos || slash == close + 3 || !text.substr(slash).starts_with(U"/)")) return i;
  return slash + 2;
}

std::size_t part_end(std::u32string_view text, std::size_t i) {
  if (text[i] == U'[') {
    return std::max(i + 1, override_end(text, i));
  }
  if (text[i] == U'<') {
    auto j = i + 1;
    while (j < text.size() && j - i <= 32 && text[j] != U'>' && !py_isspace(text[j])) ++j;
    return j < text.size() && text[j] == U'>' && j > i + 1 && j - i <= 33 ? j + 1 : i + 1;
  }
  auto j = i + 1;
  if (latin_letter(text[i])) {
    while (j < text.size()) {
      if (latin_letter(text[j])) ++j;
      else if ((text[j] == U'\'' || text[j] == U'-') && j + 1 < text.size() && latin_letter(text[j + 1])) j += 2;
      else break;
    }
    return j;
  }
  while (j < text.size() && !latin_letter(text[j]) && text[j] != U'[' && text[j] != U'<') ++j;
  return j;
}

std::optional<std::pair<std::string_view, std::string_view>> inline_reading(std::string_view part) {
  if (!part.starts_with('[') || !part.ends_with("/)")) return std::nullopt;
  const auto split = part.rfind("](/");
  if (split == std::string_view::npos || split < 2 || split + 5 >= part.size()) return std::nullopt;
  const auto word = part.substr(1, split - 1);
  const auto ipa = part.substr(split + 3, part.size() - split - 5);
  if (word.find_first_of("[]") != std::string_view::npos || ipa.find('/') != std::string_view::npos) return std::nullopt;
  return std::pair{word, ipa};
}

std::string ipa_spelling(std::string_view source) {
  auto text = kt2n::textplan::py_strip(from_utf8(source));
  const auto start = text.find_first_not_of(U"/[]");
  if (start == std::u32string::npos) return {};
  text = text.substr(start, text.find_last_not_of(U"/[]") - start + 1);
  std::erase_if(text, [](char32_t ch) { return ch == U'.' || ch == U' '; });

  using Substitution = std::pair<std::u32string_view, std::u32string_view>;
  constexpr Substitution substitutions[] = {
      {U"tʃ", U"ʧ"}, {U"t͡ʃ", U"ʧ"}, {U"dʒ", U"ʤ"}, {U"d͡ʒ", U"ʤ"},
      {U"eɪ", U"A"}, {U"aɪ", U"I"}, {U"oʊ", U"O"}, {U"əʊ", U"Q"}, {U"aʊ", U"W"}, {U"ɔɪ", U"Y"},
      {U"ɜr", U"ɜɹ"}, {U"ɝ", U"ɜɹ"}, {U"ɚ", U"əɹ"},
  };
  for (const auto& [standard, misaki] : substitutions) {
    for (std::size_t at = text.find(standard); at != std::u32string::npos; at = text.find(standard, at + misaki.size())) {
      text.replace(at, standard.size(), misaki);
    }
  }
  constexpr std::u32string_view standard = U"rgɫɨeoɐʉɵ";
  constexpr std::u32string_view misaki = U"ɹɡlᵻɛɔʌuə";
  for (auto& symbol : text) {
    if (const auto at = standard.find(symbol); at != std::u32string_view::npos) symbol = misaki[at];
  }
  return to_utf8(text);
}

class Dictionary {
 public:
  explicit Dictionary(std::string_view json) : contents_(kt2n::json::parse(json)) {
    if (!contents_.is_object()) throw std::runtime_error("Pokka English lexicon must be a JSON object");
    words_.reserve(contents_.members().size());
    for (const auto& [word, reading] : contents_.members()) {
      if (!reading.is_object() && !reading.is_string()) continue;
      words_.emplace(word, &reading);
      if (reading.is_string() && word.find(' ') != std::string::npos) {
        phrases_.insert_or_assign(lower(word), &reading.as_string());
      }
    }
  }

  Dictionary(const Dictionary&) = delete;
  Dictionary& operator=(const Dictionary&) = delete;

  const std::string* phrase(const std::string& phrase) const {
    auto at = phrases_.find(lower(phrase));
    return at == phrases_.end() ? nullptr : at->second;
  }

  bool tag_needed(std::string_view spelling) const {
    const auto* entry = find_word(spelling);
    if (entry) return entry->is_object() && can_tag(*entry);
    if (spelling.find('-') == std::string_view::npos || spelling.starts_with('-') || spelling.ends_with('-')
        || spelling.find("--") != std::string_view::npos) return false;
    while (!spelling.empty()) {
      const auto dash = spelling.find('-');
      if (tag_needed(spelling.substr(0, dash))) return true;
      if (dash == std::string_view::npos) break;
      spelling.remove_prefix(dash + 1);
    }
    return false;
  }

  std::optional<std::string> word(std::string_view spelling, std::string_view pos, std::string_view next) const {
    std::vector<std::string_view> suffixes;
    const auto* entry = find_word(spelling, &suffixes);
    std::string reading;
    if (entry && entry->is_string()) {
      reading = entry->as_string();
    } else if (entry) {
      if (pos.empty()) return std::nullopt;
      const auto* resolved = heteronym(*entry, spelling, pos, suffixes.empty() ? next : std::string_view{});
      if (!resolved) return std::nullopt;
      reading = resolved->as_string();
    } else {
      if (spelling.find('-') == std::string_view::npos) return std::nullopt;
      while (!spelling.empty()) {
        const auto dash = spelling.find('-');
        const auto part = spelling.substr(0, dash);
        if (part.empty() || dash == spelling.size() - 1) return std::nullopt;
        const auto item = word(part, pos, {});
        if (!item) return std::nullopt;
        if (!reading.empty()) reading.push_back(' ');
        reading.append(*item);
        if (dash == std::string_view::npos) break;
        spelling.remove_prefix(dash + 1);
      }
    }

    for (auto suffix = suffixes.rbegin(); suffix != suffixes.rend(); ++suffix) {
      if (*suffix == "'s") {
        const auto points = from_utf8(reading);
        const auto last = points.empty() ? U'\0' : points.back();
        if (std::u32string_view(U"szʃʒʧʤ").find(last) != std::u32string_view::npos) reading += "ɪz";
        else if (std::u32string_view(U"ptkfθ").find(last) != std::u32string_view::npos) reading += "s";
        else reading += "z";
      } else {
        reading += *suffix == "'ll" ? "l" : (*suffix == "'d" ? "d" : "v");
      }
    }
    return reading;
  }

 private:
  const Value* find_word(std::string_view& spelling, std::vector<std::string_view>* removed = nullptr) const {
    constexpr std::array<std::string_view, 4> endings{"'s", "'ll", "'d", "'ve"};
    while (true) {
      if (auto at = words_.find(spelling); at != words_.end()) return at->second;
      const auto folded = lower(spelling);
      if (auto at = words_.find(folded); at != words_.end()) return at->second;
      const auto ending = std::find_if(endings.begin(), endings.end(), [&](auto suffix) {
        return folded.size() > suffix.size() && folded.ends_with(suffix);
      });
      if (ending == endings.end()) return nullptr;
      if (removed) removed->push_back(*ending);
      spelling.remove_suffix(ending->size());
    }
  }

  static bool can_tag(const Value& entry) {
    constexpr std::array<std::string_view, 7> non_pos{"STRONG", "CONSONANT", "VOWEL", "ARGUE", "DRAIN", "SEW", "None"};
    return std::none_of(non_pos.begin(), non_pos.end(), [&](auto label) { return entry.get(label) != nullptr; });
  }

  static const Value* heteronym(const Value& entry, std::string_view spelling, std::string_view pos,
                                std::string_view next) {
    if (!can_tag(entry)) return nullptr;
    const auto reading = [&](std::string_view tag) {
      const auto* value = entry.get(tag);
      return value && value->is_string() ? value : nullptr;
    };
    if (lower(spelling) == "used") return reading(lower(next) == "to" ? "VBD" : "DEFAULT");
    if (lower(spelling) == "polish") return reading(spelling == "Polish" && !pos.starts_with("VB") ? "ADJ" : "VERB");
    if (pos == "VBD" || pos == "VBN" || pos == "DT") {
      if (const auto* value = reading(pos)) return value;
    }
    const auto tag = pos.starts_with("NN") ? "NOUN" : pos.starts_with("VB") ? "VERB"
                     : pos.starts_with("JJ") ? "ADJ" : pos.starts_with("RB") ? "ADV" : "";
    if (const auto* value = reading(tag)) return value;
    return reading("DEFAULT");
  }

  Value contents_;
  std::unordered_map<std::string_view, const Value*> words_;
  std::unordered_map<std::string, const std::string*> phrases_;
};

}  // namespace

bool speakable_english(const EnglishPart& part) {
  const auto points = from_utf8(part.text);
  return std::any_of(points.begin(), points.end(),
                     [](char32_t ch) { return latin_letter(ch) || (ch >= U'0' && ch <= U'9'); });
}

bool has_letter_or_digit(const EnglishPart& part) {
  const auto points = from_utf8(part.text);
  return std::any_of(points.begin(), points.end(),
                     [](char32_t ch) { return py_isalpha(ch) || (ch >= U'0' && ch <= U'9'); });
}

std::vector<EnglishPart> split_normalized_english(std::string_view normalized) {
  const auto points = from_utf8(normalized);
  std::vector<std::size_t> offsets;
  offsets.reserve(points.size() + 1);
  for (std::size_t i = 0; i < normalized.size(); ++i) {
    if ((static_cast<unsigned char>(normalized[i]) & 0xc0) != 0x80) offsets.push_back(i);
  }
  if (offsets.size() != points.size()) throw std::invalid_argument("Pokka English normalized input is invalid UTF-8");
  offsets.push_back(normalized.size());
  std::vector<EnglishPart> result;
  for (std::size_t i = 0; i < points.size();) {
    const auto end = part_end(points, i);
    result.push_back({normalized.substr(offsets[i], offsets[end] - offsets[i]), {}});
    i = end;
  }
  return result;
}

struct EnglishTokens::Data {
  Data(std::string_view tokenizer, const Value& pin, std::string_view en_us, std::string_view en_gb)
      : literal(kt2n::textplan::Tokenizer::from_gpt2_literals(tokenizer)),
        us(en_us), gb(en_gb), language(ids(member(pin, "lang_token_ids")).at("en")),
        varieties(ids(member(pin, "variety_token_ids"))), space(literal.encode(" ")) {
    for (const auto& [token, id] : ids(member(pin, "phonetic_token_ids"))) {
      if (!token.starts_with("<en:") || !token.ends_with('>')) continue;
      const auto symbol = from_utf8(std::string_view(token).substr(4, token.size() - 5));
      if (symbol.size() == 1) phonemes.emplace(symbol.front(), id);
    }
    if (phonemes.size() != 50 || literal.size() != 12160 || space.empty()) {
      throw std::runtime_error("Pokka Mini English token inventory differs from the pinned frontend");
    }
  }

  const Dictionary& dictionary(std::string_view variety) const {
    return variety == "en-GB" || variety == "en-AU" ? gb : us;
  }

  kt2n::textplan::Tokenizer literal;
  Dictionary us;
  Dictionary gb;
  int32_t language;
  IdMap varieties;
  std::vector<int32_t> space;
  std::unordered_map<char32_t, int32_t> phonemes;
};

EnglishTokens::EnglishTokens(std::string_view tokenizer_json, std::string_view frontend_pin,
                             std::string_view us_dictionary, std::string_view gb_dictionary)
    : data_(std::make_shared<Data>(tokenizer_json, kt2n::json::parse(frontend_pin), us_dictionary, gb_dictionary)) {}

bool EnglishTokens::requires_pos(std::span<const EnglishPart> parts, std::string_view variety) const {
  const auto& dictionary = data_->dictionary(variety);
  return std::any_of(parts.begin(), parts.end(), [&](const EnglishPart& part) {
    return starts_word(part.text) && dictionary.tag_needed(part.text);
  });
}

std::vector<int32_t> EnglishTokens::encode(std::span<const EnglishPart> parts, std::string_view variety) const {
  const auto& dictionary = data_->dictionary(variety);
  std::vector<int32_t> output{data_->language};
  if (auto var = data_->varieties.find(std::string(variety)); var != data_->varieties.end()) output.push_back(var->second);

  std::string literal;
  const auto emit = [&](const std::vector<int32_t>& ids) { output.insert(output.end(), ids.begin(), ids.end()); };
  const auto flush = [&] {
    if (literal.empty()) return;
    emit(data_->literal.encode(literal));
    literal.clear();
  };
  const auto pronounce = [&](std::string_view reading) {
    const bool space = literal.ends_with(' ');
    if (space) literal.pop_back();
    flush();
    if (space) emit(data_->space);
    for (auto phone : from_utf8(reading)) {
      if (phone == U' ') emit(data_->space);
      else if (auto it = data_->phonemes.find(phone); it != data_->phonemes.end()) output.push_back(it->second);
    }
  };

  for (std::size_t i = 0; i < parts.size();) {
    const auto& part = parts[i];
    if (const auto tagged = inline_reading(part.text)) {
      const auto [word, ipa] = *tagged;
      const auto reading = ipa_spelling(ipa);
      const auto symbols = from_utf8(reading);
      if (!symbols.empty() && std::all_of(symbols.begin(), symbols.end(),
                                          [&](auto ch) { return data_->phonemes.contains(ch); })) {
        pronounce(reading);
      } else {
        literal.append(word);
      }
      ++i;
      continue;
    }
    if (!starts_word(part.text)) {
      literal.append(part.text);
      ++i;
      continue;
    }
    bool matched = false;
    for (const std::size_t length : {5, 3}) {
      if (i + length > parts.size()) continue;
      std::string phrase;
      for (std::size_t j = 0; j < length; ++j) {
        const auto text = parts[i + j].text;
        if ((j % 2 && text != " ") || (j % 2 == 0 && !starts_word(text))) {
          phrase.clear();
          break;
        }
        phrase.append(text);
      }
      if (const auto* reading = dictionary.phrase(phrase)) {
        pronounce(*reading);
        i += length;
        matched = true;
        break;
      }
    }
    if (matched) continue;

    const auto next = i + 2 < parts.size() && whitespace(parts[i + 1].text) && starts_word(parts[i + 2].text)
                          ? parts[i + 2].text : std::string_view{};
    if (const auto reading = dictionary.word(part.text, part.pos, next)) pronounce(*reading);
    else literal.append(part.text);
    ++i;
  }
  flush();
  return output;
}

}  // namespace mm_pokka
