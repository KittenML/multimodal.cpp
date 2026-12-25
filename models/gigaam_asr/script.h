// What is written of a recording: its text and, on request, the words with their times, put together from the tokens as the
// publisher's tokenizer and timestamps_utils.py do.
#pragma once

#include "search.h"

#include <string>
#include <vector>

namespace mm_gigaam {

class Script {
 public:
  // characters: the pieces are letters, else SentencePiece's
  Script(const std::vector<std::string>& pieces, bool characters, bool with_words)
      : pieces_(&pieces), characters_(characters), with_words_(with_words) {}

  bool starts_word(const Token& token) const;
  // start: when frame 0 begins; frame: how long one takes, both in seconds.
  void add(const Token& token, double start, double frame);
  void end_word();  // the last one; words end by themselves where another one starts
  void clear();     // for a new passage

  std::string text, words;       // words: JSON objects, comma separated
  double begin = -1, end = 0;    // of the pieces so far, in seconds
  double limit = 1e9;            // no word ends later

 private:
  const std::vector<std::string>* pieces_;
  bool characters_, with_words_;
  std::string word_;
  double word_begin_ = -1, word_end_ = 0;  // of its pieces, a lone word mark too
};

}  // namespace mm_gigaam
