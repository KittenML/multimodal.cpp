#pragma once

#include "g2p_postprocess.h"

#include <memory>

namespace mm_tiny_voca {

enum class ExceptionSource { builtin, taught };

struct ExceptionWord {
  std::string_view word;
  bool inline_phones = false;
  bool spell = false;
  bool attached = false;
};

struct ExceptionMatch {
  ExceptionSource source;
  std::vector<std::vector<Phone>> pronunciation;
};

class Exceptions {
 public:
  explicit Exceptions(std::string_view builtin_table);
  ~Exceptions();
  void add_overrides(std::string_view table);
  size_t revision() const;
  size_t maximum_name_words() const;
  bool contains_builtin(std::string_view word) const;
  bool contains_override(std::string_view word) const;
  std::optional<ExceptionMatch> word(std::string_view normalized, const G2PAlignment& alignment) const;
  std::optional<ExceptionMatch> name(std::span<const ExceptionWord> tokens, const G2PAlignment& alignment) const;

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

}  // namespace mm_tiny_voca
