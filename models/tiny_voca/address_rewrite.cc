#include "address_rewrite.h"

#include "numbers.h"
#include "../mithi/phone/frontend/pystr.h"

#include <algorithm>
#include <regex>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;

bool contains(Text values, char32_t ch) { return values.find(ch) != Text::npos; }
bool ascii_letter(char32_t ch) { return (ch >= U'A' && ch <= U'Z') || (ch >= U'a' && ch <= U'z'); }
bool ascii_alnum(char32_t ch) { return ascii_letter(ch) || (ch >= U'0' && ch <= U'9'); }
bool address_char(char32_t ch) { return !mfe::isspace(ch) && !contains(U"<>\"'", ch); }
bool word_dash(char32_t ch) { return mfe::isword(ch) || ch == U'-'; }

template<class Predicate>
size_t run(Text text, size_t pos, Predicate predicate) {
  while (pos < text.size() && predicate(text[pos])) ++pos;
  return pos;
}

struct Match {
  size_t end = 0;
  Text ending;
  Text stem;
  bool marked = false;
};

Match match_address(Text text, size_t begin) {
  const auto source = text.substr(begin);
  for (Text prefix : {U"https://", U"http://", U"www."}) {
    if (!source.starts_with(prefix)) continue;
    const auto start = begin + prefix.size();
    const auto end = run(text, start, address_char);
    if (end > start) return {end, {}, {}, false};
  }
  const auto at = run(text, begin, [](char32_t c) { return word_dash(c) || contains(U".+", c); });
  if (at > begin && at < text.size() && text[at] == U'@') {
    auto end = run(text, at + 1, word_dash);
    const auto host = end;
    if (host > at + 1) {
      while (end < text.size() && text[end] == U'.') {
        const auto next = run(text, end + 1, word_dash);
        if (next == end + 1) break;
        end = next;
      }
      if (end > host) return {end, {}, {}, false};
    }
  }

  if (begin > 0 && (mfe::isword(text[begin - 1]) || contains(U"@./-", text[begin - 1]))) return {};
  std::vector<size_t> stems{begin};
  auto folder = source.starts_with(U'/') ? begin + 1 : begin;
  for (;;) {
    const auto end = run(text, folder, [](char32_t c) { return word_dash(c) || c == U'~'; });
    if (end == folder || end >= text.size() || text[end] != U'/') break;
    folder = end + 1;
    stems.push_back(folder);
  }
  for (auto stem = stems.rbegin(); stem != stems.rend(); ++stem) {
    auto dot = run(text, *stem, word_dash);
    if (dot == *stem) continue;
    std::vector<size_t> dots;
    while (dot < text.size() && text[dot] == U'.') {
      dots.push_back(dot);
      const auto next = run(text, dot + 1, word_dash);
      if (next == dot + 1) break;
      dot = next;
    }
    for (auto candidate = dots.rbegin(); candidate != dots.rend(); ++candidate) {
      const auto start = *candidate + 1;
      if (start >= text.size() || !ascii_letter(text[start])) continue;
      const auto extension_end = run(text, start, ascii_alnum);
      // Shortening the extension cannot satisfy (?![\w-]) within the same run.
      if (extension_end - start > 10 || (extension_end < text.size() && word_dash(text[extension_end]))) continue;
      const bool path = extension_end < text.size() && text[extension_end] == U'/';
      const auto end = path ? run(text, extension_end + 1, address_char) : extension_end;
      return {end, text.substr(start, extension_end - start), text.substr(*stem, *candidate - *stem), *stem != begin || path};
    }
  }
  return {};
}

std::string folded(Text text) { return mfe::to_utf8(mfe::lower(String(text))); }

String spelled(Text text) {
  String out(1, U'\ue000');
  out += text;
  out += U'\ue001';
  return out;
}

void append(String& out, Text piece) {
  if (piece.empty()) return;
  if (!out.empty()) out += U' ';
  out += piece;
}

String digits(Text input) {
  std::string ascii;
  for (const auto c : input) {
    const auto value = mfe::decimal_value(c);
    if (value < 0) throw std::invalid_argument("invalid Dizione decimal in an address");
    ascii += static_cast<char>('0' + value);
  }
  auto kind = NumberReading::Digits;
  if (input.size() <= 2 && !(input.size() == 2 && input.front() == U'0')) kind = NumberReading::Cardinal;
  if (input.size() == 4 && ascii >= "1900" && ascii <= "2099") kind = NumberReading::Year;
  return mfe::from_utf8(speak_number(ascii, kind));
}

Text separator(Text piece) {
  constexpr std::pair<Text, Text> options[] = {{U".",U"dot"},{U"/",U"slash"},{U"@",U"at"},{U"-",U"dash"},
      {U"_",U"underscore"},{U":",U"colon"},{U"=",U"equals"},{U"&",U"and"},{U"+",U"plus"}};
  for (const auto& [symbol, speech] : options) if (piece == symbol) return speech;
  return {};
}

bool address_letters(Text part, const IsWrittenWord& known) {
  const auto lower = folded(part);
  constexpr std::string_view short_words[] = {"my","to","in","on","of","go","up","no","do","me","we","us","it","is","at",
      "by","be","so","or","an","as","if","he","hi","ok"};
  const bool lexical = part.size() > 1 && known(lower) &&
      (part.size() > 2 || std::find(std::begin(short_words), std::end(short_words), lower) != std::end(short_words));
  return !lexical && part.size() <= 3;
}

void camel(String& out, Text piece, const IsWrittenWord& known) {
  static const std::regex pattern("[A-Z]?[a-z]+|[A-Z]+(?![a-z])");
  const auto ascii = mfe::to_utf8(String(piece));
  String pending;
  for (std::sregex_iterator it(ascii.begin(), ascii.end(), pattern), end; it != end; ++it) {
    auto part = mfe::from_utf8(it->str());
    if (address_letters(part, known)) {
      pending += part;
    } else {
      if (!pending.empty()) {
        append(out, spelled(pending));
        pending.clear();
      }
      append(out, part);
    }
  }
  if (!pending.empty()) append(out, spelled(pending));
}

String spoken(Text core, const AddressEndings& endings, const IsWrittenWord& known) {
  std::vector<Text> pieces;
  for (size_t start = 0; start < core.size();) {
    auto end = start + 1;
    if (ascii_letter(core[start])) end = run(core, end, ascii_letter);
    else if (mfe::isdecimal(core[start])) end = run(core, end, mfe::isdecimal);
    pieces.push_back(core.substr(start, end - start));
    start = end;
  }
  const bool mail = contains(core, U'@');
  bool host = false;
  String result;
  for (size_t i = 0; i < pieces.size(); ++i) {
    const auto part = pieces[i];
    if (part == U"@") host = true;
    if (std::all_of(part.begin(), part.end(), mfe::isdigit)) {
      append(result, digits(part));
    } else if (!std::all_of(part.begin(), part.end(), static_cast<bool(*)(char32_t)>(mfe::isalpha))) {
      append(result, separator(part));
    } else {
      const auto next = i + 1 < pieces.size() ? pieces[i + 1] : Text{};
      const auto lower = folded(part);
      const auto ending = endings.find(lower);
      if (i && pieces[i - 1] == U"." && (host || !mail) &&
          (next.empty() || next == U"/" || next == U":" || next == U"?" || next == U"#" ||
           (part.size() <= 3 && (ending != endings.end() || !known(lower))))) {
        append(result, ending != endings.end() && ending->second == "word" ? mfe::from_utf8(lower) : spelled(part));
      } else {
        camel(result, part, known);
      }
    }
  }
  return result;
}

}  // namespace

std::u32string rewrite_addresses(std::u32string_view text, const AddressEndings& endings, const IsWrittenWord& known) {
  String out;
  size_t begin = 0;
  while (begin < text.size()) {
    const auto match = match_address(text, begin);
    if (!match.end) {
      out += text[begin++];
      continue;
    }
    const auto whole = text.substr(begin, match.end - begin);
    begin = match.end;
    if (!match.ending.empty()) {
      const auto lower = folded(match.ending);
      const auto ending = String(match.ending);
      if (!endings.contains(lower) && !((match.marked || contains(match.stem, U'_')) && ending.size() <= 5 &&
          (mfe::islower(ending) || mfe::isupper(ending)) && !known(lower))) {
        out += whole;
        continue;
      }
    }
    auto core = whole;
    while (!core.empty() && contains(U".,;:!?)", core.back())) core.remove_suffix(1);
    const auto tail = whole.substr(core.size());
    if (core.starts_with(U"https://")) core.remove_prefix(8);
    else if (core.starts_with(U"http://")) core.remove_prefix(7);
    if (core.starts_with(U"www.")) core.remove_prefix(4);
    while (core.ends_with(U'/')) core.remove_suffix(1);
    out += U' ';
    out += spoken(core, endings, known);
    out += U' ';
    out += tail;
  }
  return out;
}

}  // namespace mm_tiny_voca
