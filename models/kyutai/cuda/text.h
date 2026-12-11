// Kyutai TTS text front end: C++ port of moshi/models/tts.py script_to_entries + StateMachine (moshi e6a55d27).
// The Python versions stay the parity reference (tools/entries_ref.py compares token entries on the fixtures).
#pragma once

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace sentencepiece {
class SentencePieceProcessor;
}

namespace kyutai {

struct TokenIds {
  int card = 0;  // text cardinality incl. the initial token (demux modulus)
  int new_word = 0, pad = 3, main = 1, other = 2, zero = -1, ungenerated = -2;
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
  int words = 0;      // words consumed (diagnostics)
};

struct StateMachine {
  TokenIds ids;
  int second_stream_ahead = 0;
  int max_padding = 6;
  int initial_padding = 2;

  FsmState new_state(std::vector<Entry> entries) const;
  // Returns the text input token for the next step (multiplexed when second_stream_ahead > 0).
  int process(int step, FsmState& s, int token) const;
};

class Tokenizer {
 public:
  Tokenizer();
  ~Tokenizer();
  bool load(const std::string& model_path, std::string* err);
  std::vector<int> encode(const std::string& word) const;

 private:
  std::unique_ptr<sentencepiece::SentencePieceProcessor> sp_;
};

// script = one turn (the main speaker), as the board and the reference server use it.
std::vector<Entry> script_to_entries(const Tokenizer& tok, const TokenIds& ids, double frame_rate,
                                     const std::vector<std::string>& script, bool multi_speaker,
                                     int padding_between);

}  // namespace kyutai
