#pragma once

#include <memory>
#include <span>
#include <string_view>

namespace mm_pokka {

struct EnglishPart;

class EnglishPosTagger {
 public:
  // The PPOS v1 payload from the pinned asset after gzip decompression.
  explicit EnglishPosTagger(std::string_view model);

  // Copies tags into the parts as views. This tagger must outlive those views.
  void tag(std::span<EnglishPart> parts) const;

 private:
  struct Data;
  std::shared_ptr<const Data> data_;
};

}  // namespace mm_pokka
