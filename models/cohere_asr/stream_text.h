#pragma once

#include <string>
#include <string_view>

namespace mm_cohere_asr {

// Turns the transcript of each chunk, decoded again after every generated token, into append-only text deltas.
// A request's deltas add up to its chunk transcripts joined as the server joins final segments: one space between
// two chunks unless either side already has whitespace there. Until a chunk is final, a delta never ends inside a
// UTF-8 character, so byte tokens that spell one character together arrive together.
class StreamText {
 public:
  // Starts the next chunk.
  void next_chunk();
  // Returns what `decoded`, the current chunk's transcript so far, adds to the text already returned. With `final`,
  // `decoded` is the chunk's whole transcript and everything left of it is returned.
  std::string update(std::string_view decoded, bool final = false);

 private:
  std::string chunk_;     // this chunk's transcript returned so far
  bool spaced_ = false;   // this chunk's separator was decided
  bool started_ = false;  // some text was returned
  char last_ = 0;         // the last byte returned
};

}  // namespace mm_cohere_asr
