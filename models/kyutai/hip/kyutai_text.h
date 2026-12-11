// kyutai_text.h: Kyutai TTS text front end in C++ (no Python in the serving path).
// A line-by-line port of moshi e6a55d27 models/tts.py: script_to_entries (word split, <break time="Xs"/> tags,
// speaker token, padding_between) and StateMachine.process (the per-step text-stream state machine), plus the
// SentencePiece tokenizer (libsentencepiece, the same model file the reference loads).
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace kyh {

struct TokenIds {
  int card = 8001;
  int new_word = 0;
  int pad = 3;
  int main = 1;
  int other = 2;
  int zero = -1;
  int ungenerated = -2;
};

struct Entry {
  std::vector<int> tokens;
  std::string text;
  int padding = 0;
};

struct FsmState {
  std::deque<Entry> entries;
  int remaining_padding = 0;
  int forced_padding = 0;
  std::deque<int> queued;
  std::deque<int> lookahead_queued;
  int end_step = -1;  // -1 = None
  std::vector<int> consumption_times;
  std::vector<std::pair<std::string, int>> transcript;
};

struct StateMachine {
  TokenIds ids;
  int second_stream_ahead = 0;
  int max_padding = 6;
  int initial_padding = 2;

  FsmState new_state(const std::vector<Entry>& entries) const;
  // Returns the output token (text input for the next step); *consumed = a new word was consumed.
  int process(int step, FsmState& st, int token, bool* consumed = nullptr) const;
};

class Tokenizer {
 public:
  Tokenizer();
  ~Tokenizer();
  bool load(const std::string& path, std::string* err);
  std::vector<int> encode(const std::string& word) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// moshi script_to_entries for one turn list. `script` = turns (the TTS service passes one turn: the input text).
std::vector<Entry> script_to_entries(const Tokenizer& tok, const TokenIds& ids, double frame_rate,
                                     const std::vector<std::string>& script, bool multi_speaker,
                                     int padding_between);

std::string entries_json(const std::vector<Entry>& e);

}  // namespace kyh
