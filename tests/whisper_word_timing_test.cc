#undef NDEBUG
#include <cassert>
#include <stdexcept>

#include "../models/whisper/ggml/word_timing.h"

int main() {
  using vc::whisper::words_from_tokens;
  int64_t previous = 0;
  // t_dtw is a token's end: a word starts where the token before it ended.
  auto words = words_from_tokens({{" And", 40}, {" so", 60}, {" Amer", 90}, {"icans", 150}, {",", 160}},
                                 20, 1000, false, &previous);
  assert(words.size() == 3 && previous == 160);
  assert(words[0].text == "And" && words[0].start == 20 && words[0].end == 40);
  assert(words[1].text == "so" && words[1].start == 40 && words[1].end == 60);
  assert(words[2].text == "Americans," && words[2].start == 60 && words[2].end == 160);
  // The next segment starts no earlier than its own start time, and ends are capped at the audio length.
  words = words_from_tokens({{" ask", 320}, {" not", 1200}}, 300, 1000, false, &previous);
  assert(words[0].start == 300 && words[0].end == 320 && words[1].start == 320 && words[1].end == 1000);
  // Unspaced languages split at every token.
  previous = 0;
  assert(words_from_tokens({{"\xe4\xbd\xa0", 10}, {"\xe5\xa5\xbd", 20}}, 0, 100, true, &previous).size() == 2);
  previous = 50;
  bool threw = false;
  try {
    words_from_tokens({{" x", 10}}, 0, 100, false, &previous);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
}
