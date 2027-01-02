#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mm_tiny_voca {

struct HomographCondition {
  std::string kind;
  std::vector<std::string> words;
};

struct HomographRule {
  std::string word;
  std::string sense;
  std::vector<HomographCondition> conditions;
};

struct HomographChoice {
  std::string sense;
  std::string phones;
  bool plural = false;
};

class Homographs {
 public:
  Homographs(std::string_view json, std::vector<HomographRule> rules);
  ~Homographs();

  // Context is tokenized as Dizione written tokens, with ASCII word casing
  // preserved and sentence marks separate. Non-ASCII context is punctuation.
  std::optional<HomographChoice> choose(std::string_view word, std::span<const std::string> tokens,
                                        size_t index, bool joined = false) const;

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

}  // namespace mm_tiny_voca
