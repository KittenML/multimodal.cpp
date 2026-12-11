// mithi_fe.h: native Mithi text front end (port of mithi_tts/frontend.py + indic_encoder.preprocess/pieces).
//
//   text -> Maya normaliser (maya_norm) -> G2P per run: misaki-C++ for Latin runs (misaki_en), espeak-ng through the
//   out-of-process GPL helper for Indic runs (+ misaki's EspeakG2P post-processing) -> Kokoro phoneme string,
//   plus the words IndicBERT reads, the token->word map and the SentencePiece ids/owners.
// Every function mirrors the publisher's Python line by line; parity is measured on the corpus (tools/fe_compare.py).
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "g2p_client.h"
#include "pystr.h"

namespace sentencepiece { class SentencePieceProcessor; }

namespace mfe {

class MayaNormalizer;
class MisakiEn;

struct FrontEndConfig {
  std::string assets;       // Mithi model folder (vocab.json, kokoro_config.json, indic_encoder/spiece.model, old2new)
  std::string data;         // exported front-end data (misaki lexicons, spaCy tables/weights): mithi_fe_data/
  std::string helper_exe;   // multimodal-gpl-g2p
  std::string espeak_data;  // espeak-ng-data folder (the reference's, from espeakng-loader 0.2.4)
};

struct Products {
  U32 norm, ps;
  std::vector<int> ids;          // Kokoro ids with BOS/EOS 0
  std::vector<U32> words;        // words_of(text, norm)
  std::vector<int> tok_word;     // token_words(ids)
  int n_groups = 0;
  std::vector<int> sp_ids, sp_owner;   // IndicBERT pieces after old2new (CLS ... SEP), word owner per piece
  std::vector<int> sp_raw;
};

class MithiFrontEnd {
 public:
  MithiFrontEnd();
  ~MithiFrontEnd();
  bool init(const FrontEndConfig& cfg, std::string* err);

  // fe.phonemes(text, lang) -> (norm, ps); memoised (the G2P is deterministic, so the cache is exact)
  bool phonemes(const U32& text, const std::string& lang, U32* norm, U32* ps, std::string* err);
  std::vector<U32> words_of(const U32& text, const U32& norm) const;
  void token_words(const std::vector<int>& ids, std::vector<int>* tw, int* n_groups) const;
  bool split_text(const U32& text, const std::string& lang, int limit, std::vector<U32>* out, std::string* err);
  bool pieces(const std::vector<U32>& words, std::vector<int>* raw, std::vector<int>* ids, std::vector<int>* owner);
  // everything synth_sentence needs from the text for one piece
  bool run(const U32& text, const std::string& lang, Products* p, std::string* err);

  // G2P entry points (exposed for parity tests)
  bool g2p_en(const U32& text, U32* ps, std::string* err);
  bool g2p_espeak(const std::string& lang, const U32& text, U32* ps, std::string* err);
  bool espeak_fallback_en(const U32& word, bool* ok, U32* ps, std::string* err);
  MayaNormalizer* normalizer() { return norm_.get(); }
  MisakiEn* english() { return en_.get(); }
  // _phonemize(text, text_norm, lang) with a given normaliser output (stage-isolated parity)
  bool phonemize_norm(const U32& text, const U32& norm, const std::string& lang, U32* ps, std::string* err) {
    return phonemize_(text, norm, lang, ps, err);
  }

  static const std::vector<std::string>& languages();
  int kokoro_id(char32_t c) const;

 private:
  bool phonemize_(const U32& text, const U32& text_norm, const std::string& lang, U32* out, std::string* err);
  bool phonemize_hi_(const U32& chunk, U32* out, std::string* err);

  FrontEndConfig cfg_;
  std::unique_ptr<G2PHelpers> helpers_;
  std::unique_ptr<MayaNormalizer> norm_;
  std::unique_ptr<MisakiEn> en_;
  std::unique_ptr<sentencepiece::SentencePieceProcessor> sp_;
  std::vector<int> old2new_;
  std::unordered_map<char32_t, int> fe_vocab_;   // vocab.json + breath (filter)
  std::unordered_map<char32_t, int> k_vocab_;    // kokoro_config vocab (ids)
  std::mutex cache_mu_;
  std::map<std::pair<std::string, U32>, std::pair<U32, U32>> cache_;
};

// re-implementations of the small regex helpers of frontend.py (exposed for the normaliser and tests)
U32 restore_nukta(const U32& text, const U32& text_norm);
U32 fix_matras(const U32& t);
U32 hyphen_between_words(const U32& t);   // re.sub(r"(?<=\w)-(?=\w)", " ", t)
U32 sub_quote_dash(const U32& t);         // re.sub(r"['\-–]+", " ", t)
std::vector<U32> split_capture(const U32& t, bool (*is_sep)(char32_t));  // re.split(r"([...])", t)
U32 collapse_ws_runs(const U32& t);       // re.sub(r"\s+", " ", t)

}  // namespace mfe
