#include "lexical_tables.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace mm_tiny_voca {
namespace {

constexpr std::string_view whitespace = " \t\n\r\f\v";

std::string_view trim(std::string_view text) {
  const auto start = text.find_first_not_of(whitespace);
  if (start == std::string_view::npos) return {};
  return text.substr(start, text.find_last_not_of(whitespace) + 1 - start);
}

// Match the publisher's column delimiters: one or more tabs or at least two spaces.
std::vector<std::string_view> columns(std::string_view line) {
  std::vector<std::string_view> result;
  while (true) {
    const auto boundary = std::min(line.find('\t'), line.find("  "));
    result.push_back(trim(line.substr(0, boundary)));
    if (boundary == std::string_view::npos) return result;
    const auto next = line.find_first_not_of(" \t", boundary);
    if (next == std::string_view::npos) return result;
    line.remove_prefix(next);
  }
}

std::string join_spelling(std::string_view key) {
  std::string result;
  while (true) {
    const auto start = key.find_first_not_of(whitespace);
    if (start == std::string_view::npos) return result;
    key.remove_prefix(start);
    const auto end = key.find_first_of(whitespace);
    if (!result.empty()) result += ' ';
    result += key.substr(0, end);
    if (end == std::string_view::npos) return result;
    key.remove_prefix(end);
  }
}

StressClass stress_class(std::string_view name) {
  if (name == "u") return StressClass::Unstressed;
  if (name == "uf") return StressClass::UnstressedUnlessFinal;
  if (name == "ur") return StressClass::UnstressedBeforePrimary;
  if (name == "s") return StressClass::SecondaryUnlessNoPrimary;
  if (name == "si") return StressClass::SecondaryAtStart;
  if (name == "pf") return StressClass::PrimaryIfFinal;
  if (name == "p" || name == "ss") return StressClass::AsWritten;
  throw std::invalid_argument("invalid tiny-voca lexical stress class");
}

template <class AddRow>
void read_table(std::string_view source, AddRow&& add) {
  while (!source.empty()) {
    const auto boundary = source.find('\n');
    const auto line = trim(source.substr(0, boundary));
    if (!line.empty() && !line.starts_with('#')) {
      const auto fields = columns(line);
      if (fields.size() != 3 && fields.size() != 4) {
        throw std::invalid_argument("invalid tiny-voca lexical row");
      }
      LexicalPronunciation entry{stress_class(fields[1]), {}, std::nullopt};
      if (fields.size() == 4) entry.final = parse_pronunciation(fields[3]);
      add(fields, std::move(entry));
    }
    if (boundary == std::string_view::npos) return;
    source.remove_prefix(boundary + 1);
  }
}

}  // namespace

LexicalTables::LexicalTables(std::string_view function_words, std::string_view phrases) {
  read_table(function_words, [&](const auto& fields, LexicalPronunciation entry) {
    entry.words.push_back(parse_pronunciation(fields[2]));
    words_.insert_or_assign(std::string(fields[0]), std::move(entry));
  });
  read_table(phrases, [&](const auto& fields, LexicalPronunciation entry) {
    auto form = fields[2];
    while (true) {
      const auto separator = form.find('|');
      entry.words.push_back(parse_pronunciation(form.substr(0, separator)));
      if (separator == std::string_view::npos) break;
      form.remove_prefix(separator + 1);
    }
    auto key = join_spelling(fields[0]);
    const std::size_t count = std::count(key.begin(), key.end(), ' ') + 1;
    if (entry.words.size() > 1 && (fields[1] != "p" || entry.words.size() != count)) {
      throw std::invalid_argument("invalid tiny-voca lexical phrase boundaries");
    }
    maximum_phrase_words_ = std::max(maximum_phrase_words_, count);
    phrases_.insert_or_assign(std::move(key), std::move(entry));
  });
}

const LexicalPronunciation* LexicalTables::function_word(std::string_view spelling) const {
  const auto row = words_.find(spelling);
  return row == words_.end() ? nullptr : &row->second;
}

const LexicalPronunciation* LexicalTables::phrase(std::string_view normalized_phrase) const {
  const auto row = phrases_.find(normalized_phrase);
  return row == phrases_.end() ? nullptr : &row->second;
}

}  // namespace mm_tiny_voca
