#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace mm_tiny_voca {

class ClockRewrite {
 public:
  // Pass the publisher unit names that disambiguate dotted clock ranges.
  explicit ClockRewrite(std::span<const std::string> units);
  ~ClockRewrite();

  // Dizione's ordered clock, duration and ratio pass. Date and currency
  // processing belongs to the surrounding rewrite stages.
  std::u32string rewrite(std::u32string_view text) const;

 private:
  struct Patterns;
  std::unique_ptr<Patterns> patterns_;
};

}  // namespace mm_tiny_voca
