#include "exceptions.h"

#include "g2p_convert.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <variant>

namespace mm_tiny_voca {
namespace {

using Text = std::string_view;
using Pronunciation = std::variant<std::vector<Phone>, std::vector<std::string>>;
using Entries = std::map<std::string, Pronunciation, std::less<>>;
using Names = std::map<std::vector<std::string>, std::vector<Pronunciation>>;
constexpr Text whitespace = " \t\n\r\v\f";

Text strip(Text text) {
  const auto first = text.find_first_not_of(whitespace);
  return first == Text::npos ? Text{} : text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

std::vector<std::string> split_words(Text text) {
  std::vector<std::string> result;
  for (text = strip(text); !text.empty(); text = strip(text)) {
    const auto end = text.find_first_of(whitespace);
    result.emplace_back(text.substr(0, end));
    text.remove_prefix(std::min(end, text.size()));
  }
  return result;
}

Pronunciation parse_form(Text text) {
  auto symbols = split_words(text);
  if (is_dizione_arpabet(symbols)) return symbols;
  return parse_pronunciation(text);
}

// Match tables.rows(): columns split on runs of tabs or two or more spaces.
std::vector<Text> columns(Text row) {
  std::vector<Text> result;
  size_t begin = 0;
  for (size_t i = 0; i < row.size();) {
    const char c = row[i];
    if (c != '\t' && (c != ' ' || i + 1 == row.size() || row[i + 1] != ' ')) {
      ++i;
      continue;
    }
    result.push_back(strip(row.substr(begin, i - begin)));
    while (i < row.size() && row[i] == c) ++i;
    begin = i;
  }
  result.push_back(strip(row.substr(begin)));
  return result;
}

struct Parsed {
  Entries words;
  Names names;
  size_t max_name = 0;
};

Parsed parse(Text table) {
  Parsed parsed;
  for (size_t number = 1; !table.empty(); ++number) {
    const auto end = table.find('\n');
    const auto row = strip(table.substr(0, end));
    table.remove_prefix(end == Text::npos ? table.size() : end + 1);
    if (row.empty() || row.starts_with('#')) continue;
    const auto values = columns(row);
    auto words = split_words(values[0]);
    if (values.size() != 2 || words.empty()) {
      throw std::invalid_argument("invalid Dizione exception row " + std::to_string(number));
    }
    for (auto& word : words) {
      for (char& c : word) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    }
    if (words.size() == 1) {
      parsed.words.insert_or_assign(words[0], parse_form(values[1]));
      continue;
    }
    std::vector<Pronunciation> forms;
    auto pronunciation = values[1];
    while (true) {
      const auto bar = pronunciation.find('|');
      forms.push_back(parse_form(strip(pronunciation.substr(0, bar))));
      if (bar == Text::npos) break;
      pronunciation.remove_prefix(bar + 1);
    }
    if (forms.size() != words.size()) {
      throw std::invalid_argument("wrong number of Dizione taught-name pronunciations at row " + std::to_string(number));
    }
    parsed.max_name = std::max(parsed.max_name, words.size());
    parsed.names.insert_or_assign(std::move(words), std::move(forms));
  }
  return parsed;
}

std::vector<Phone> resolve(Text word, const Pronunciation& pronunciation, const G2PAlignment& alignment) {
  if (const auto* phones = std::get_if<std::vector<Phone>>(&pronunciation)) return *phones;
  const auto& arpabet = std::get<std::vector<std::string>>(pronunciation);
  return convert_g2p_pronunciation(word, arpabet, align_g2p_arpabet(word, arpabet, alignment));
}

}  // namespace

struct Exceptions::Data {
  Parsed builtin;
  Parsed taught;
  size_t revision = 0;
};

Exceptions::Exceptions(std::string_view builtin_table) : data_(std::make_unique<Data>()) {
  data_->builtin = parse(builtin_table);
}

Exceptions::~Exceptions() = default;

void Exceptions::add_overrides(std::string_view table) {
  auto entries = parse(table);
  for (auto& [word, pronunciation] : entries.words) data_->taught.words.insert_or_assign(word, std::move(pronunciation));
  for (auto& [name, pronunciation] : entries.names) data_->taught.names.insert_or_assign(name, std::move(pronunciation));
  data_->taught.max_name = std::max(data_->taught.max_name, entries.max_name);
  ++data_->revision;
}

size_t Exceptions::revision() const { return data_->revision; }

size_t Exceptions::maximum_name_words() const {
  return std::max(data_->builtin.max_name, data_->taught.max_name);
}

bool Exceptions::contains_builtin(std::string_view word) const { return data_->builtin.words.contains(word); }
bool Exceptions::contains_override(std::string_view word) const { return data_->taught.words.contains(word); }

std::optional<ExceptionMatch> Exceptions::word(std::string_view normalized, const G2PAlignment& alignment) const {
  const auto taught = data_->taught.words.find(normalized);
  if (taught != data_->taught.words.end()) return ExceptionMatch{ExceptionSource::taught, {resolve(normalized, taught->second, alignment)}};
  const auto builtin = data_->builtin.words.find(normalized);
  if (builtin != data_->builtin.words.end()) return ExceptionMatch{ExceptionSource::builtin, {resolve(normalized, builtin->second, alignment)}};
  return std::nullopt;
}

std::optional<ExceptionMatch> Exceptions::name(std::span<const ExceptionWord> tokens, const G2PAlignment& alignment) const {
  std::vector<std::string> key;
  const size_t limit = std::min(tokens.size(), maximum_name_words());
  bool word_override = false;
  const std::vector<Pronunciation>* best = nullptr;
  ExceptionSource source = ExceptionSource::builtin;
  for (size_t i = 0; i < limit; ++i) {
    const auto& token = tokens[i];
    if (token.inline_phones || token.spell || (i > 0 && token.attached)) break;
    key.emplace_back(token.word);
    word_override = word_override || contains_override(token.word);
    if (key.size() < 2) continue;
    if (const auto entry = data_->taught.names.find(key); entry != data_->taught.names.end()) {
      best = &entry->second;
      source = ExceptionSource::taught;
    } else if (!word_override) {
      if (const auto entry = data_->builtin.names.find(key); entry != data_->builtin.names.end()) {
        best = &entry->second;
        source = ExceptionSource::builtin;
      }
    }
  }
  if (!best) return std::nullopt;
  ExceptionMatch match{source, {}};
  for (size_t i = 0; i < best->size(); ++i) match.pronunciation.push_back(resolve(key[i], (*best)[i], alignment));
  return match;
}

}  // namespace mm_tiny_voca
