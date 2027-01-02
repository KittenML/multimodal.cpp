#pragma once

#include "sentence.h"

#include <map>

namespace mm_tiny_voca {

struct LexicalPronunciation {
  StressClass stress_class;
  std::vector<std::vector<Phone>> words;
  std::optional<std::vector<Phone>> final;
};

class LexicalTables {
 public:
  LexicalTables(std::string_view function_words, std::string_view phrases);

  const LexicalPronunciation* function_word(std::string_view spelling) const;
  const LexicalPronunciation* phrase(std::string_view normalized_phrase) const;
  std::size_t maximum_phrase_words() const { return maximum_phrase_words_; }

 private:
  std::map<std::string, LexicalPronunciation, std::less<>> words_;
  std::map<std::string, LexicalPronunciation, std::less<>> phrases_;
  std::size_t maximum_phrase_words_ = 1;
};

}  // namespace mm_tiny_voca
