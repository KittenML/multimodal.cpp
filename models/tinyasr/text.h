// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/text.rs): words out of tokens, word times, sentence ends, capitals and paired quotes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace tinyasr {

struct Token {
  uint32_t id;
  uint32_t frame;  // 40 ms output frames
  float logp;
};

// A language of the model and how its text is written, from the model file.
struct Lang {
  std::string code;
  std::u32string full_stop = U".";      // the mark a sentence gets when the model wrote none
  std::u32string quotes;                // what « » are shown as (empty: as written)
  std::u32string own;                   // letters only this language may write
  std::u32string ends;                  // sentence ends besides . ? ! … ។ ؟
  std::u32string trim;                  // trailing marks dropped before a full stop besides , ; : — – - ، ؛
  std::string units = "word";           // timed units: word, char (Chinese) or khmer
};

struct TextWord {
  std::string w;
  double t = 0, te = 0, tw = 0;  // first and last token; last token with a letter or digit (s)
  float lp = 0;
  std::vector<std::pair<size_t, double>> ts;  // each token's byte offset in w and its time
  bool join = false;                          // no space before it
};

constexpr uint32_t kEouToken = 12;  // the model's end-of-utterance token: not text

std::u32string from_utf8(const std::string& s);
std::string to_utf8(const std::u32string& s);
bool is_alphanumeric(char32_t c);
// The character properties of Rust's char, as the publisher uses them.
bool is_alphabetic(char32_t c);
bool is_numeric(char32_t c);
bool is_space(char32_t c);  // Unicode White_Space
bool is_uppercase(char32_t c);
bool is_lowercase(char32_t c);
std::u32string uppercase_of(char32_t c);
std::u32string lowercase_of(char32_t c);

std::vector<TextWord> words(const std::vector<std::string>& pieces, const std::vector<Token>& tokens, double t0);
std::vector<TextWord> units(std::vector<TextWord> ws, const std::string& mode);
// Word times (s) from emission times. voiced(frame): the voice detector's flag of a 40 ms frame, -1 when unknown.
std::vector<std::pair<float, float>> spans(const std::vector<TextWord>& ws, double from, const std::function<int(int64_t)>& voiced);
void heard_until(TextWord& w, double t);
bool is_end(const std::string& w, const Lang& lang);
std::string show_quotes(const std::string& w, const Lang& lang);
std::string trim_trail(const std::string& w, const Lang& lang);
std::string cap(const std::string& w);
std::string norm(const std::string& w);
std::vector<TextWord> balance_quotes(std::vector<TextWord> ws);
// A last word the end-of-turn head may still close, and how it closes it.
bool open_end(const std::string& w, const Lang& lang);
std::string close_word(const std::string& w, bool finished, const Lang& lang);

}  // namespace tinyasr
