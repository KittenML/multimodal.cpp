#include "script.h"

#include "../../core/src/registry/json_lite.h"

#include <algorithm>
#include <cstdio>
#include <string_view>

namespace mm_gigaam {
namespace {
constexpr std::string_view kMark = "\xe2\x96\x81";  // U+2581, a word's start in SentencePiece
}

bool Script::starts_word(const Token& token) const {
  const std::string& piece = (*pieces_)[token.id];
  return piece.starts_with(kMark) || piece == " ";
}

void Script::add(const Token& token, double start, double frame) {
  std::string piece = (*pieces_)[token.id];
  const bool starts = piece.starts_with(kMark);
  if (starts) piece.erase(0, kMark.size());
  const double from = start + token.frame * frame, to = start + (token.frame + 1) * frame;
  if (begin < 0) begin = from;
  end = to;
  if (with_words_) {
    if (starts || piece == " ") end_word();
    if (piece != " ") {
      if (word_begin_ < 0) word_begin_ = from;
      word_ += piece;
      word_end_ = to;
    }
  }
  if (characters_) {
    text += piece;
  } else {
    if (starts && !text.empty()) text += ' ';
    text += token.id == 0 ? " \xe2\x81\x87 " : piece;  // SentencePiece writes an unknown piece as U+2047
  }
}

void Script::end_word() {
  if (const size_t from = word_.find_first_not_of(' '); from != std::string::npos) {
    word_ = word_.substr(from, word_.find_last_not_of(' ') + 1 - from);
    char times[80];
    std::snprintf(times, sizeof(times), ",\"start\":%.3f,\"end\":%.3f}", word_begin_, std::min(word_end_, limit));
    words += (words.empty() ? "{\"word\":" : ",{\"word\":") + vc::json::quote(word_) + times;
  }
  word_.clear();
  word_begin_ = -1;
}

void Script::clear() {
  text.clear();
  words.clear();
  begin = -1;
}

}  // namespace mm_gigaam
