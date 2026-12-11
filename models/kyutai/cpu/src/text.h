// Kyutai DSM-TTS text front end and state machine: C++ ports of moshi models/tts.py (pinned e6a55d27)
// script_to_entries() and StateMachine.process(), checked string-for-string against Python.
#pragma once
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sentencepiece { class SentencePieceProcessor; }

namespace mm_kyutai {

struct TokenIds {
  int64_t card = 8001, new_word = 0, pad = 3, main = 1, other = 2, zero = -1, ungenerated = -2;
};

struct Entry {
  std::vector<int64_t> tokens;
  std::string text;
  int64_t padding = 0;
};

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& model_path);
  ~Tokenizer();
  std::vector<int64_t> encode(const std::string& word) const;

 private:
  std::unique_ptr<sentencepiece::SentencePieceProcessor> sp_;
};

// Returns false (with *err) where Python would raise (e.g. a malformed <break time="..."> value).
bool script_to_entries(const Tokenizer& tok, const TokenIds& ids, double frame_rate, const std::vector<std::string>& script,
                       bool multi_speaker, int64_t padding_between, std::vector<Entry>* out, std::string* err);

struct MachineState {
  std::deque<Entry> entries;
  int64_t remaining_padding = 0, forced_padding = 0;
  std::deque<int64_t> queued, lookahead_queued;
  std::optional<int64_t> end_step;
};

struct StateMachine {
  TokenIds ids;
  int64_t second_stream_ahead = 2, max_padding = 8, initial_padding = 2;
  MachineState new_state(std::vector<Entry> entries) const;
  // Returns the text input token for the next step (muxed with the lookahead stream).
  int64_t process(int64_t step, MachineState& st, int64_t token) const;
};

}  // namespace mm_kyutai
