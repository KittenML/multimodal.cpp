// models/vieneu/cuda/vn_frontend.h: native VieNeu text front end (VIENEU-20), no Python in the serving path.
// A line-by-line port of the vendor's v3 Turbo text path (vieneu_utils @ 22dd2ef: phonemize_text.py
// normalize_to_chunks_v3_with_gaps / phonemize_text_with_emotions, core_utils.py split_into_sentences /
// pack_sentences_into_chunks / max_expected_frames / gaps_to_silence) over sea-g2p's own C ABI (Apache-2.0,
// v0.10.0 = v0.9.1 + the C ABI; the vendor ships 0.9.1), plus the byte-level BPE phoneme tokenizer from the pack.
// Strings are handled as code points (std::u32string) so lengths match Python's len().
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "vn_conductor.h"

namespace vn {

class SeaG2p {
 public:
  ~SeaG2p();
  std::string open(const std::string& library, const std::string& dict);  // "" or an error
  std::string phonemize(const std::string& text, bool punc_norm) const;
  std::string normalize(const std::string& text, bool punc_norm) const;
  std::string punc_norm(const std::string& text) const;

 private:
  void* lib_ = nullptr;
  void* h_ = nullptr;
  int (*abi_)() = nullptr;
  const char* (*err_)() = nullptr;
  void* (*open_)(const char*) = nullptr;
  void (*close_)(void*) = nullptr;
  void (*free_)(char*) = nullptr;
  char* (*phon_)(const void*, const char*, int) = nullptr;
  char* (*norm_)(const void*, const char*, int) = nullptr;
  char* (*punc_)(const char*) = nullptr;
  std::string call(char* r) const;
};

struct FrontendResult {
  std::vector<Chunk> chunks;
  std::vector<std::string> phonemes;  // per chunk (diagnostics / parity)
  std::vector<std::string> texts;     // per chunk, normalised text
};

class Frontend {
 public:
  // `tokenizer` = the pack header's "tokenizer" object; style/tps/tpe ids from its config.
  std::string load(const std::string& g2p_library, const std::string& g2p_dict, const vc::json::Value& tokenizer,
                   int style_id, int tps_id, int tpe_id);
  // text -> chunks with prompt ids, frame caps and the pause after each chunk (vendor max_chars 256,
  // max_new_frames 300). Thread-safe if each thread uses its own Frontend (sea-g2p handles are not).
  std::string prepare(const std::string& text, int max_chars, int max_new_frames, FrontendResult* out) const;
  std::vector<int> encode(const std::string& phonemes) const;  // BPE ids, specials first
  static int max_expected_frames(const std::string& phonemes);
  static int syllable_count(const std::string& phonemes);

 private:
  std::string phonemize_with_emotions(const std::string& text) const;
  std::vector<std::vector<std::string>> sentences_by_para(const std::string& text, bool keep_cues) const;
  SeaG2p g2p_;
  std::map<std::string, int> vocab_;
  std::map<std::pair<std::string, std::string>, int> merges_;
  std::vector<std::pair<std::string, int>> added_;  // special tokens, longest first
  std::string byte_char_[256];
  int style_ = 16, tps_ = 3, tpe_ = 4;
};

// Vendor pause_pad_samples: zeros to insert so tail silence of prev + zeros + lead silence of next >= pause_s.
int pause_pad_samples(const std::vector<float>& prev, const std::vector<float>& next, int sr, float pause_s);

}  // namespace vn
