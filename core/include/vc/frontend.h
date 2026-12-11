// vc/frontend.h: text front ends. Normalisers, tokenizers and G2P providers.
// The default build links no GPL code. The optional Mithi eSpeak-ng helper runs out of process.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "vc/status.h"

namespace vc {

class TextNormalizer {
 public:
  virtual ~TextNormalizer() = default;
  virtual Status normalize(std::string_view text, std::string_view language, std::string* out) = 0;
};

class Tokenizer {
 public:
  virtual ~Tokenizer() = default;
  virtual Status encode(std::string_view text, std::vector<int32_t>* ids) = 0;
  virtual Status decode(const std::vector<int32_t>& ids, std::string* text) = 0;
};

// Phonemes as the model's symbol ids (and the phoneme string for parity tests).
struct Phonemes {
  std::string text;
  std::vector<int32_t> ids;
};

class G2P {
 public:
  virtual ~G2P() = default;
  virtual const char* name() const = 0;  // e.g. "misaki-cpp", "espeak-ng(helper)"
  virtual bool out_of_process() const = 0;
  virtual Status phonemize(std::string_view text, std::string_view language, Phonemes* out) = 0;
};

// The out-of-process GPL G2P transport: length-prefixed JSON frames over the helper's stdin/stdout.
// Request:  {"id": n, "lang": "en-us", "text": "..."}   Response: {"id": n, "phonemes": "...", "error": null}
struct G2PHelperSpec {
  std::string executable;           // path of multimodal-gpl-g2p
  std::vector<std::string> args;
  int32_t instances = 1;            // helper processes (one per concurrent caller; no process-wide mutex)
  int32_t timeout_ms = 2000;
};

std::unique_ptr<G2P> make_helper_g2p(const G2PHelperSpec& spec);

}  // namespace vc
