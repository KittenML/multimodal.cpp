#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace mm_tiny_voca {

struct CalendarContext {
  bool day_first = false;
  bool dated = false;
};

struct CalendarResult {
  std::u32string text;
  CalendarContext context;
};

class CalendarRewrite {
 public:
  CalendarRewrite();
  ~CalendarRewrite();

  // Dizione's date block following time and ratio handling.
  CalendarResult rewrite(std::u32string_view text) const;

 private:
  struct Patterns;
  std::unique_ptr<Patterns> patterns_;
};

// Called at the later fraction pass. A missing return value leaves the
// candidate to the fraction rules, which use the same tentative match.
std::optional<std::u32string> short_date(std::u32string_view text, size_t position,
                                         std::u32string_view first, std::u32string_view second,
                                         CalendarContext context);

}  // namespace mm_tiny_voca
