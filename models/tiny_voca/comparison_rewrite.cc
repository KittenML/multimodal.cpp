#include "comparison_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
using Regex = mfe::Regex32;
using Match = Regex::Match;

constexpr auto mark = U'\ue006';
constexpr auto angle = U'\ue005';

std::unique_ptr<Regex> compile(std::string_view pattern, unsigned flags = 0) {
  std::string error;
  auto value = std::make_unique<Regex>(std::string(pattern), &error, flags);
  if (!value->ok()) throw std::invalid_argument("invalid Dizione comparison pattern: " + error);
  return value;
}

bool word_in(std::string_view list, std::string_view word) {
  if (word.empty()) return false;
  for (auto start = list.find(word); start != list.npos; start = list.find(word, start + 1)) {
    const auto end = start + word.size();
    if ((start == 0 || list[start - 1] == ' ') && (end == list.size() || list[end] == ' ')) return true;
  }
  return false;
}

String without_angles(String source) {
  static const auto tags = compile(R"DZ((?<![\w)\uE001\uE006])<[A-Za-z0-9/!?][^<>(){}+*;|\n]*>|(?<=[\w\uE001\uE006])<[^<>(){}+*;|\n]{1,80}>(?![\w$])|</?[A-Za-z][\w-]+/?>)DZ");
  while (source.find(U'<') != String::npos && source.find(U'>') != String::npos) {
    auto updated = tags->sub_fn(source, [](const String& text, const Match& m) {
      return angle + text.substr(m.s + 1, m.e - m.s - 2) + angle;
    });
    if (updated == source) break;
    source = std::move(updated);
  }
  return source;
}

String comparison(const String& source, const Match& match, Text words) {
  auto previous = match.s;
  while (previous && source[previous - 1] == U' ') --previous;
  const bool copula = source[match.s] == mark || (previous && source[previous - 1] == mark);
  return String(copula ? U" is " : U" ") + String(words) + U' ';
}

String spelled(Text word) { return U"\ue000" + String(word) + U"\ue001"; }

String name_letters(const String& source) {
  if (source.find_first_of(U"=<>+*/^()≤≥≠≈×÷±") == String::npos) return source;
  static const auto patterns = [] {
    const std::string sign = "[<>+*/^≤≥≠≈×÷±]";
    const std::string spaced = " [<>+*≤≥≠≈×÷±] ";
    const std::string no_phrase = R"((?![\w'’-]|\s+(?!(?:and|or|then|if|when|where|while|for|is|are|was|but|so|in|to)\b)[A-Za-z]))";
    return std::array{
        compile(R"((?<![\w'’.-])([Aakur])(?=\uE006?\s?[<>!=]?=))"),
        compile(R"([<>!=]?=\s?([Aakur]))" + no_phrase),
        compile(R"((?<![\w'’.-])([Aakur])(?=\uE006?)" + sign + R"((?:[\w($]|\.\d)))"),
        compile(R"DZ((?<=[\w)\uE006])DZ" + sign + R"()(?<![Ww]/)([Aakur])(?![\w'’-]))"),
        compile(R"((?<![\w'’.-])([Aakur])(?=\uE006?)" + spaced + R"((?:[A-Za-z]|\d[\d.,]*)(?![\w'’])))"),
        compile(R"((?<![\w'’.])(?:[A-Za-z]|\d[\d.,]*)\uE006?)" + spaced + R"(([Aakur]))" + no_phrase),
        compile(R"DZ((?<=\()([Aakur])(?=\)|, ))DZ"), compile(R"DZ((?<=, )([Aakur])(?=\)))DZ"),
        compile(R"DZ((?:(?<=\s)|^)([akur])(?=\)\s))DZ"),
    };
  }();
  const auto plain = without_angles(source);
  std::vector<bool> selected(source.size(), false);
  for (const auto& pattern : patterns) {
    for (const auto& match : pattern->finditer(plain)) selected[static_cast<std::size_t>(match.g[1].first)] = true;
  }
  String result;
  result.reserve(source.size());
  for (std::size_t i = 0; i < source.size(); ++i) {
    if (selected[i]) result += spelled(mfe::upper(String(1, source[i])));
    else result += source[i];
  }
  return result;
}

String joined(const String& source) {
  static const auto signs = compile(R"DZ((?<=[\w)\uE001\uE006])[<>](?=[\w(\uE000]|\.\d| minus \d))DZ");
  static const auto figure_before = compile(R"((?<![\w.,])\d[\d.,]*%?$)");
  static const auto figure_after = compile(R"((?:\d[\d.,]*%?(?!\w)|\.\d| minus \d))");
  static const auto letter_before = compile(R"DZ((?:(?<![\w'’.])[A-Za-z]|[)\uE001])$)DZ");
  static const auto letter_after = compile(R"((?:[A-Za-z](?![\w'’])|[(\uE000]))");
  const auto plain = without_angles(source);
  return signs->sub_fn(source, [&](const String& text, const Match& match) {
    const auto sign = text[match.s];
    if (plain[match.s] != sign) return match.group(text, 0);
    auto before = text.substr(0, match.s);
    while (before.ends_with(mark)) before.pop_back();
    const auto after = text.substr(match.e);
    Match scratch;
    const bool quantity = figure_before->search(before, 0, &scratch) || figure_after->search(after, 0, &scratch, true);
    const bool letters = letter_before->search(before, 0, &scratch) && letter_after->search(after, 0, &scratch, true);
    if (!quantity && !letters) return match.group(text, 0);
    return comparison(text, match, sign == U'<' ? U"less than" : U"greater than");
  });
}

}  // namespace

String mark_comparison_copulas(Text text) {
  if (text.find_first_of(U"<>≥≤≠") == Text::npos && text.find(U"!=") == Text::npos) return String(text);
  static const auto compared = compile(R"((?<gap>[ \t]?)(?<sign>>=|<=|!=|[<>≥≤≠])\k<gap>)");
  static const auto left = compile(R"DZ((?:(?<![\w.,])\d[\d.,]*%?|(?<![\w'’.-])[A-Za-z]|[)\]])$)DZ");
  static const auto right = compile(R"((?:[-+]?[$£€¥₹]?\d[\d.,]*%?(?!\w)|\.\d|[A-Za-z](?![\w'’])|[(\[]))");
  static const auto preceding_word = compile(R"([A-Za-z']+$)");
  constexpr std::string_view openers = "if elif while when whenever where whether that because since as and or but so then think thinks "
      "thought know knows say says said suppose assume means implies hence thus therefore although though unless until once else also "
      "clearly obviously indeed here now again first next finally similarly otherwise however moreover";
  const String source(text);
  const auto plain = without_angles(source);
  return compared->sub_fn(source, [&](const String& original, const Match& match) {
    const auto before = plain.substr(0, match.s);
    const auto after = plain.substr(match.e);
    const auto sign_start = static_cast<std::size_t>(match.g[2].first);
    Match left_value;
    Match scratch;
    if (plain[sign_start] != original[sign_start] || !left->search(before, 0, &left_value) || !right->search(after, 0, &scratch, true)) {
      return match.group(original, 0);
    }
    auto start = left_value.s;
    const auto captured = left_value.group(before, 0);
    if (captured == U")" || captured == U"]") {
      int depth = 0;
      while (true) {
        depth += (before[start] == U')' || before[start] == U']') - (before[start] == U'(' || before[start] == U'[');
        if (!depth || start == 0) break;
        --start;
      }
      while (start && (mfe::isalnum(before[start - 1]) || before[start - 1] == U'_' || before[start - 1] == U'.')) --start;
    }
    const auto context = mfe::rstrip(before.substr(0, start));
    if (preceding_word->search(context, 0, &scratch) &&
        !word_in(openers, mfe::to_utf8(mfe::lower(scratch.group(context, 0))))) {
      return match.group(original, 0);
    }
    return mark + match.group(original, 0);
  });
}

String rewrite_early_signs(Text text) {
  auto source = name_letters(String(text));
  if (source.find_first_of(U"<>") != String::npos) source = joined(source);
  static const auto sizes = compile(R"((?<![\w-])(XXXL|XXL|XXS|XL|XS|S|M|L)-(XXXL|XXL|XXS|XL|XS|S|M|L)(?![\w-]))");
  static const auto number_sign = compile(R"(#(?=\d|[A-Z]{1,4}-?\d))");
  static const auto hashtag = compile(R"(#(?=[A-Za-z]))");
  static const auto tilde = compile(R"(~(?=\s?\d))");
  static const auto compound = compile(R"((?<=[\w\s\uE001\uE006])(>=|<=|!=)(?=[\w\s\uE000]))");
  static const auto titanium = compile(R"((?<=\d) Ti\b)");
  static const auto reference = compile(R"(\b([Rr])ef\.\s?[Nn]o\.(?=\s))");
  source = sizes->sub_fn(source, [](const String& original, const Match& match) {
    return U' ' + spelled(match.group(original, 1)) + U" to " + spelled(match.group(original, 2)) + U' ';
  });
  source = number_sign->sub(source, U" number ");
  source = hashtag->sub(source, U" hashtag ");
  source = tilde->sub(source, U" about ");
  source = compound->sub_fn(source, [](const String& original, const Match& match) {
    constexpr std::array<Text, 3> words{U"greater than or equal to", U"less than or equal to", U"not equal to"};
    const auto sign = original[match.s];
    return comparison(original, match, words[sign == U'>' ? 0 : sign == U'<' ? 1 : 2]);
  });
  source = titanium->sub(source, U' ' + spelled(U"TI"));
  return reference->sub(source, U"\\1eference number");
}

String rewrite_final_signs(Text text) {
  static const auto slash = compile(R"((?<=[A-Za-z])/(?=[A-Za-z]))");
  static const auto simple = compile(R"((?<=\d)\uE006?\s?[<>]\s?(?=\d)|(?<=\s)[<>](?=\s))");
  static const auto symbols = compile(R"([&@+=%×÷±©§°≥≤≠≈∞√π])");
  auto source = slash->sub(String(text), U" ");
  source = simple->sub_fn(source, [](const String& original, const Match& match) {
    return comparison(original, match, match.group(original, 0).find(U'<') != String::npos ? U"less than" : U"greater than");
  });
  source = symbols->sub_fn(source, [](const String& original, const Match& match) {
    constexpr Text signs = U"&@+=%×÷±©§°≥≤≠≈∞√π";
    constexpr std::array<Text, signs.size()> words{
        U"and", U"at", U"plus", U"equals", U"percent", U"times", U"divided by", U"plus or minus",
        U"copyright", U"section", U"degrees", U"greater than or equal to", U"less than or equal to",
        U"not equal to", U"approximately", U"infinity", U"square root of", U"pi",
    };
    const auto sign = original[match.s];
    const auto word = words[signs.find(sign)];
    if (sign == U'≥' || sign == U'≤' || sign == U'≠') return comparison(original, match, word);
    return U' ' + String(word) + U' ';
  });
  std::erase(source, mark);
  return source;
}

}  // namespace mm_tiny_voca
