// misaki_en.h: port of misaki 0.9.4 en.G2P(trf=False, british=False, fallback=EspeakFallback) (Apache-2.0).
// Tokens and tags come from spacy_en (en_core_web_sm port); the espeak fallback is a callback into the
// out-of-process GPL helper. Known gaps (reported by the parity test, never silent): markdown link features
// ([text](feature)) are ignored, numbers that reach misaki (none after the Maya normaliser) produce no phonemes.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "pystr.h"

namespace mfe {

class SpacyEn;
class Regex32;

using EnFallback = std::function<bool(const U32& word, bool* ok, U32* ps, std::string* err)>;

class MisakiEn {
 public:
  MisakiEn();
  ~MisakiEn();
  bool init(const std::string& data_dir, EnFallback fallback, std::string* err);
  bool g2p(const U32& text, U32* ps, std::string* err);  // en.G2P(text)[0]
  const SpacyEn* spacy() const { return spacy_.get(); }

  struct Entry {
    bool is_dict = false;
    std::optional<U32> s;                                  // plain string value
    std::vector<std::pair<std::string, std::optional<U32>>> d;  // tag -> value (null allowed)
    const std::optional<U32>* get(const std::string& k) const {
      for (auto& kv : d) if (kv.first == k) return &kv.second;
      return nullptr;
    }
  };

 private:
  std::unique_ptr<SpacyEn> spacy_;
  std::unique_ptr<Regex32> subtok_;
  std::unordered_map<U32, Entry> golds_, silvers_;
  EnFallback fallback_;
  friend struct MisakiImpl;
};

}  // namespace mfe
