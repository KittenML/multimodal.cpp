#pragma once

#include "word_interpretation.h"

#include <memory>

namespace mm_tiny_voca {

class MeasurementRewrite {
 public:
  explicit MeasurementRewrite(std::string_view unit_table);
  ~MeasurementRewrite();
  std::vector<std::string> unit_names() const;

  // Dizione's ordered figure passes between code grouping and fractions.
  std::u32string rewrite(std::u32string_view text, const ChatWords& chat) const;

 private:
  struct Tables;
  std::unique_ptr<Tables> tables_;
};

}  // namespace mm_tiny_voca
