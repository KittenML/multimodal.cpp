// maya_norm.h: port of mithi_tts.text_norm.normalise_text (Maya Research text normaliser @ fe5e6ec, rules=True).
// Check: `mithi_fe_cli norm --data <pack>/mithi_fe_data --inp tests/norm_cases.jsonl` compares with the reference's output.
// One intended difference: English "$0.01" reads "one cent" (the reference says "one cents").
#pragma once

#include <string>

#include "pystr.h"

namespace mfe {

struct MayaImpl;

class MayaNormalizer {
 public:
  MayaNormalizer();
  ~MayaNormalizer();
  bool init(const std::string& data_dir, std::string* err);
  U32 normalise_text(const U32& text, const std::string& lang) const;

 private:
  MayaImpl* impl_ = nullptr;
};

}  // namespace mfe
