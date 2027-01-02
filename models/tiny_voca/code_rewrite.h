#pragma once

#include "number_rewrite.h"

#include <memory>
#include <span>

namespace mm_tiny_voca {

bool short_code_number(std::u32string_view digits);
bool code_reads_as_word(std::u32string_view letters, const NumberDictionary& known);

class CodeRewrite {
 public:
  explicit CodeRewrite(std::span<const std::string> unit_names);
  ~CodeRewrite();
  // Dizione hyphenated codes, slashed digit groups and spaced identifiers.
  std::u32string rewrite(std::u32string_view text, const NumberDictionary& known) const;

 private:
  struct Patterns;
  std::unique_ptr<Patterns> patterns_;
};

}  // namespace mm_tiny_voca
