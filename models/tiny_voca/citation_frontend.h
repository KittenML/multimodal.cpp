#pragma once

#include "exceptions.h"
#include "homographs.h"
#include "written_frontend.h"

#include <map>

namespace mm_tiny_voca {

using UnknownWord = std::function<std::vector<Phone>(std::string_view)>;

enum class CitationSource { dictionary, ending, model };

struct Citation {
  std::vector<Phone> phones;
  CitationSource source;
};

class CitationFrontend {
 public:
  CitationFrontend(const Lexicon& lexicon, const LexicalTables& lexical, const Exceptions& exceptions,
                   const G2PAlignment& alignment, const G2PLetterNames& letter_names,
                   UnknownWord guess, const Homographs* homographs = nullptr);

  Citation word(std::string_view spelling);
  PronunciationTokens pronounce(std::span<const WrittenToken> tokens);
  void clear_cache();

 private:
  std::optional<std::vector<Phone>> known(std::string_view spelling) const;
  std::optional<Citation> from_parts(std::string_view spelling);

  const Lexicon& lexicon_;
  const LexicalTables& lexical_;
  const Exceptions& exceptions_;
  const G2PAlignment& alignment_;
  const G2PLetterNames& letter_names_;
  UnknownWord guess_;
  const Homographs* homographs_;
  size_t exception_revision_;
  std::map<std::string, Citation, std::less<>> cache_;
};

}  // namespace mm_tiny_voca
