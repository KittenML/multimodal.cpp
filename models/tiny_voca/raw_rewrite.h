#pragma once

#include "text_surface.h"
#include "word_interpretation.h"

#include <memory>

namespace mm_tiny_voca {

struct RawRewriteTables {
  std::string_view abbreviations;
  std::string_view chat;
  std::string_view endings;
  std::string_view units;
};

class RawRewrite {
 public:
  explicit RawRewrite(const RawRewriteTables& tables);
  ~RawRewrite();

  // Run Dizione's raw rewrite without tokenizing or resolving words. Inline
  // entries are owned by each returned result and indexed by its markers.
  InlineRewrite rewrite(std::string_view text, const IsWrittenWord& known) const;
  const ChatWords& chat_words() const;

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

}  // namespace mm_tiny_voca
