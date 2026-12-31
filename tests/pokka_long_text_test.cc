// Pokka Mini: where a text too long for one synthesis is cut, and when speech counts as cut short.
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "../models/pokka_mini/long_text.h"

namespace {
int failures = 0;

// Splits text into words, spaces and marks, then into pieces of at most `max` characters.
std::vector<std::string> pieces(std::string_view text, std::size_t max) {
  std::vector<std::string_view> parts;
  for (std::size_t i = 0; i < text.size();) {
    std::size_t end = i + 1;
    const auto word = [](char ch) { return ch != ' ' && ch != ',' && ch != '.'; };
    while (word(text[i]) && end < text.size() && word(text[end])) ++end;
    parts.push_back(text.substr(i, end - i));
    i = end;
  }
  const auto joined = [&](std::size_t begin, std::size_t end) {
    std::string out;
    for (std::size_t i = begin; i < end; ++i) out += parts[i];
    return out;
  };
  std::vector<std::string> out;
  std::size_t begin = 0;
  for (const auto end : mm_pokka::split_points(parts, max, [&](auto from, auto to) { return joined(from, to).size(); })) {
    while (begin < end && parts[begin] == " ") ++begin;
    out.push_back(joined(begin, end));
    begin = end;
  }
  return out;
}

void expect(std::string_view text, std::size_t max, const std::vector<std::string>& want) {
  const auto got = pieces(text, max);
  if (got == want) return;
  ++failures;
  std::fprintf(stderr, "split of \"%.*s\" at %zu:\n", static_cast<int>(text.size()), text.data(), max);
  for (const auto& piece : got) std::fprintf(stderr, "  [%s]\n", piece.c_str());
}

void check(bool ok, const char* what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "%s\n", what);
}
}  // namespace

int main() {
  expect("Short text.", 40, {"Short text."});
  expect("One two three. Four five six seven.", 22, {"One two three.", "Four five six seven."});
  expect("alpha beta, gamma delta epsilon", 20, {"alpha beta,", "gamma delta epsilon"});
  expect("one two three four five", 10, {"one two", "three four", "five"});
  expect("It is 3.14 exactly today", 9, {"It is", "3.14", "exactly", "today"});
  expect("aaaaaaaaaaaaaaaaaaaa bb", 8, {"aaaaaaaaaaaaaaaaaaaa", "bb"});
  // nothing is lost, and no piece is over the limit
  std::string numbers;
  for (int year = 1900; year < 1945; ++year) numbers += "nineteen hundred " + std::to_string(year) + ", ";
  std::string joined;
  for (const auto& piece : pieces(numbers, 160)) {
    check(piece.size() <= 160, "a piece is over the limit");
    joined += piece;
  }
  const auto spaceless = [](std::string text) {
    std::erase(text, ' ');
    return text;
  };
  check(spaceless(joined) == spaceless(numbers), "words were lost");

  check(mm_pokka::cut_error(300, -1, 300).find("300 frames") != std::string::npos, "a cut must be an error");
  check(mm_pokka::cut_error(300, 298, 300).empty(), "speech the model ended is complete");
  check(mm_pokka::cut_error(120, 115, 300).empty(), "an ended speech is complete");
  check(mm_pokka::cut_error(32, -1, 32).find("32 frames") != std::string::npos, "a short text can be cut too");
  return failures ? 1 : 0;
}
