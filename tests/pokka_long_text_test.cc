// Pokka Mini: where a text too long for one synthesis is cut, and when speech counts as cut short.
// The text goes through the number reader and the tokenizer's own split into parts; a token here is one byte.
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "../models/pokka_mini/long_text.h"

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "%s\n", what.c_str());
}

// The pieces of a text, at most `max` bytes each. Checks what holds for every text: no word is lost, no cut falls
// inside what the number reader wrote for one number, and a piece over `max` has no place to cut.
std::vector<std::string> pieces(std::string_view text, std::size_t max, std::size_t longest = std::size_t(-1)) {
  std::vector<mm_pokka::TextSpan> expansions;
  const auto normalized =
      mm_pokka::normalize_english_numbers(mm_pokka::clean_english_text(text), true, &expansions);
  const auto parts = mm_pokka::split_normalized_english(normalized);
  const auto length = [](std::span<const mm_pokka::EnglishPart> piece) {
    std::size_t bytes = 0;
    for (const auto& part : piece) bytes += part.text.size();
    return bytes;
  };
  std::vector<std::string> out;
  std::string spoken, all(normalized);
  for (const auto& piece : mm_pokka::split_pieces(normalized, parts, expansions, max, length, longest)) {
    const auto begin = static_cast<std::size_t>(piece.front().text.data() - normalized.data());
    const auto end = begin + length(piece);
    out.push_back(normalized.substr(begin, end - begin));
    spoken += out.back();
    for (const auto& span : expansions) {
      check(!(span.begin < begin && begin < span.end) && !(span.begin < end && end < span.end),
            "a number was cut: [" + out.back() + "]");
    }
    if (end - begin <= max) continue;
    for (auto at = begin; at < end; ++at) {
      const auto digit = [&](std::size_t i) { return normalized[i] >= '0' && normalized[i] <= '9'; };
      const bool after_mark = at > begin && mm_pokka::mark_length(normalized, at - 1) == 1 &&
                              !mm_pokka::mark_length(normalized, at) && !(at >= 2 && digit(at) && digit(at - 2));
      bool inside = normalized[at] != ' ' && !after_mark;
      for (const auto& span : expansions) inside = inside || (span.begin <= at && at < span.end);
      inside = inside || out.back().starts_with('[');
      check(inside, "a piece over the limit could have been cut: [" + out.back() + "]");
    }
  }
  std::erase(spoken, ' ');
  std::erase(all, ' ');
  check(spoken == all, "words were lost: " + std::string(text));
  return out;
}

void expect(std::string_view text, std::size_t max, const std::vector<std::string>& want) {
  const auto got = pieces(text, max);
  if (got == want) return;
  std::string shown = "split of \"" + std::string(text) + "\" at " + std::to_string(max) + ":";
  for (const auto& piece : got) shown += "\n  [" + piece + "]";
  check(false, shown);
}

// Whether the text is refused because of a word or number that cannot be cut.
bool refused(std::string_view text) {
  try {
    pieces(text, mm_pokka::kPartTokens, mm_pokka::kLongestPiece);
  } catch (const mm_pokka::TextTooLong&) {
    return true;
  }
  return false;
}

// Every piece fits, and every piece but the last ends with `mark`.
void expect_cuts_after(char mark, std::string_view text, std::size_t max) {
  const auto got = pieces(text, max);
  check(got.size() > 1, "not split: " + std::string(text));
  for (std::size_t i = 0; i < got.size(); ++i) {
    check(got[i].size() <= max, "over the limit: [" + got[i] + "]");
    check(i + 1 == got.size() || got[i].back() == mark, "cut elsewhere: [" + got[i] + "]");
  }
}
}  // namespace

int main() {
  expect("Short text.", 40, {"Short text."});
  expect("One two three. Four five six seven.", 22, {"One two three.", "Four five six seven."});
  expect("alpha beta, gamma delta epsilon", 20, {"alpha beta,", "gamma delta epsilon"});
  expect("one two three four five", 10, {"one two", "three four", "five"});
  expect("aaaaaaaaaaaaaaaaaaaa bb", 8, {"aaaaaaaaaaaaaaaaaaaa", "bb"});

  // lists are cut at their commas, sentences at their full stops
  expect_cuts_after(',', "socks, shoes, shirts, hats, belts, ties, scarves, gloves, boots, bags, maps, cups", 30);
  expect_cuts_after(',', "Pack a torch, a map, two batteries, a raincoat, warm socks, a water bottle, sunscreen, a hat, "
                         "gloves, a first aid kit, matches, a knife, rope, a compass, spare boots, a towel, soap, "
                         "toothpaste, a notebook, pencils, and tea.", 100);
  expect_cuts_after('.', "The cat sat here. The dog ran off. The bird flew away. It was done.", 30);
  expect_cuts_after(',', "1984, 1985, 1986, 1987, 1988, 1989, 1990, 1991", 60);
  expect_cuts_after(',', "555-010-4400, 555-010-4437, 555-010-4474", 70);

  // and also where no space follows the comma or semicolon
  expect_cuts_after(';', "$12;$45;$7;$19;$33;$8;$21;$50;$64;$2;$90;$11", 40);
  expect_cuts_after(',', "apple,banana,cherry,dates,elder,figs,grapes,honey,kiwi,lemon,mango,nuts", 30);
  expect_cuts_after(',', "1984,1985,1986,1987,1988,1989,1990,1991", 60);
  expect_cuts_after(':', "alpha:beta:gamma:delta:epsilon:zeta:eta:theta", 20);
  expect_cuts_after('.', "The cat sat here.The dog ran off.The bird flew away.It was done.", 30);
  // any other mark only when nothing else fits
  expect("aaaa-bbbb-cccc-dddd", 10, {"aaaa-bbbb-", "cccc-dddd"});
  expect("alpha beta gamma-delta epsilon", 20, {"alpha beta", "gamma-delta epsilon"});
  // never between two digits; a run too long for a product name keeps its digits, and so does what follows its slash
  expect("abcdefghijklmnopqrstuvwxyz1/2345 x", 6, {"abcdefghijklmnopqrstuvwxyz1/2345", "x"});
  std::string prices, words, numbers, dates;
  for (int i = 0; i < 12; ++i) prices += "$" + std::to_string(11 + i) + ";";
  for (int i = 0; i < 40; ++i) words += "apple,";
  for (int i = 0; i < 60; ++i) numbers += std::to_string(i % 10) + ",";
  for (int i = 0; i < 40; ++i) dates += std::to_string(1951 + i) + ",";
  for (const auto& text : {prices, words, numbers, dates})
    for (const auto& piece : pieces(text, mm_pokka::kPartTokens))
      check(piece.size() <= mm_pokka::kPartTokens, "an unspaced list was not split: " + piece);

  // what cannot be cut is refused past half as long again, not spoken with words missing
  check(refused(std::string(40000, 'a')), "40,000 letters are refused");
  check(refused(std::string(3000, '7')), "a 3,000-digit number is refused");
  check(refused("Go " + std::string(241, 'a') + " now"), "a word of 241 letters is refused");
  check(!refused("Go " + std::string(240, 'a') + " now"), "a word of 240 letters is spoken");
  check(!refused("It cost $777,777,777,777,777.77 in all."), "a large sum is spoken");

  // a number, its reading and its unit or scale stay together
  expect("It is 3.14 exactly today", 9, {"It is", "three point one four", "exactly", "today"});
  expect("We saw 12 million birds", 15, {"We saw", "twelve million", "birds"});
  expect("555-010-4400 555-010-4437", 60,
         {"five five five, zero one zero, four four zero zero", "five five five, zero one zero, four four three seven"});
  expect("$1,234,567.89 $2,235,566.88", 40,
         {"one million two hundred thirty-four thousand five hundred sixty-seven dollars and eighty-nine cents",
          "two million two hundred thirty-five thousand five hundred sixty-six dollars and eighty-eight cents"});
  std::string years, phones, money;
  for (int i = 0; i < 45; ++i) years += std::to_string(1951 + i) + " ";
  for (int i = 0; i < 16; ++i) phones += "555-010-" + std::to_string(4400 + i * 37) + " ";
  for (int i = 0; i < 12; ++i)
    money += "$" + std::to_string(1 + i) + "," + std::to_string(234 + i) + "," + std::to_string(567 - i) + "." +
             std::to_string(89 - i) + " ";
  const std::string mixed = "It cost $1.2 billion, or +1 (555) 010-4477 on 12/04/2025 at 7:45 PM, 3 - 5 km from 221B "
                            "in the 1990s; see [New York](/nˈu jˈɔɹk/) before the 3rd of June.";
  for (const auto& text : {years, phones, money, mixed})
    for (std::size_t max = 8; max <= 200; max += 3) pieces(text, max);
  expect("I love [New York](/nˈu jˈɔɹk/) a lot", 8, {"I love", "[New York](/nˈu jˈɔɹk/)", "a lot"});

  // a piece of another script is spoken, one of marks alone is not
  check(mm_pokka::has_letter_or_digit({"привет", {}}) && mm_pokka::has_letter_or_digit({"你好", {}}) &&
            !mm_pokka::has_letter_or_digit({"... — !", {}}),
        "letters of any script count");

  // text read from its spelling has few tokens, so its characters bound a piece too
  using mm_pokka::piece_size;
  check(piece_size(150, std::string(140, 'a')) == 150, "tokens count");
  check(piece_size(40, std::string(300, 'a')) == 300, "characters count when the tokens are few");
  std::string russian, chinese;
  for (int i = 0; i < 120; ++i) russian += "да ", chinese += "你好";
  check(piece_size(1, russian) == 360 && piece_size(1, chinese) == 600, "a letter of another script counts once");

  using mm_pokka::boundary_at;
  check(boundary_at("He left.", "Then") == 2 && boundary_at("\"Go!\"", "she") == 2, "a sentence ends here");
  check(boundary_at("Ask Prof.", "Lee") == 0 && boundary_at("J.", "Smith") == 0 && boundary_at("e.g.", "this") == 0 &&
            boundary_at("at 5 p.m.", "and") == 0, "an abbreviation does not end a sentence");
  check(boundary_at("apples,", "pears") == 1 && boundary_at("one thing;", "or") == 1 &&
            boundary_at("this (too)", "and") == 1 && boundary_at("wait -", "no") == 1, "a clause ends here");
  check(boundary_at("plain", "words") == 0 && boundary_at("[a](/b/)", "c") == 0, "nothing ends here");

  check(mm_pokka::cut_error(300, -1, 300).find("300 frames") != std::string::npos, "a cut must be an error");
  check(mm_pokka::cut_error(300, 298, 300).empty(), "speech the model ended is complete");
  check(mm_pokka::cut_error(120, 115, 300).empty(), "an ended speech is complete");
  check(mm_pokka::cut_error(32, -1, 32).find("32 frames") != std::string::npos, "a short text can be cut too");
  return failures ? 1 : 0;
}
