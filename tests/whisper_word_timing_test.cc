#undef NDEBUG
#include <cassert>
#include <sstream>
#include <stdexcept>

#include "../models/whisper/ggml/context_memory.h"
#include "../models/whisper/ggml/languages.h"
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
  // Silence before a word is not part of it: at the start of a segment, and after a sentence end.
  previous = 0;
  words = words_from_tokens({{" And", 650}, {" so,", 700}, {" ask.", 740}, {" Now", 1200}, {" go", 1230}},
                            0, 2000, false, &previous);
  assert(words[0].start == 550 && words[0].end == 650 && words[3].start == 1100 && words[3].end == 1200);
  assert(words[1].start == 650 && words[4].start == 1200);
  // Unspaced languages split at every token.
  previous = 0;
  assert(words_from_tokens({{"\xe4\xbd\xa0", 10}, {"\xe5\xa5\xbd", 20}}, 0, 100, true, &previous).size() == 2);
  // A segment that ends inside a character: the word stays valid text and the next segment's first word gets the rest.
  previous = 0;
  std::string unfinished;
  words = words_from_tokens({{" \xe0\xa4\x95\xe0\xa5", 10}}, 0, 100, false, &previous);
  vc::whisper::complete_words(words, unfinished);
  assert(words.size() == 1 && words[0].text == "\xe0\xa4\x95" && words[0].end == 10);
  words = words_from_tokens({{"\x80", 20}, {" \xe0\xa4\xae", 30}, {" \xe0", 40}}, 10, 100, false, &previous);
  vc::whisper::complete_words(words, unfinished);
  assert(words.size() == 2 && words[0].text == "\xe0\xa5\x80" && words[1].text == "\xe0\xa4\xae" && unfinished == "\xe0");
  previous = 50;
  bool threw = false;
  try {
    words_from_tokens({{" x", 10}}, 0, 100, false, &previous);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);

  // yue is language 99. base and small (51865 tokens) stop at 98; large-v3 and large-v3-turbo (51866) have it.
  using vc::whisper::has_language;
  assert(has_language(98, 51865) && !has_language(99, 51865) && has_language(99, 51866) && !has_language(100, 51866));
  assert(has_language(0, 51864) && !has_language(1, 51864) && !has_language(-1, 51866));

  // A second context is refused unless its weights and 1 GiB of working memory fit.
  constexpr uint64_t gib = uint64_t{1} << 30;
  assert(vc::whisper::context_bytes(2 * gib, false) == 3 * gib && vc::whisper::context_bytes(2 * gib, true) == 5 * gib);
  assert(vc::whisper::beam_cache_bytes(4, 1280) == 10 << 20 && vc::whisper::beam_cache_bytes(32, 1280) == 80 << 20);
  const auto host = [](const char* meminfo, const char* max, const char* current, const char* stat) {
    std::istringstream a(meminfo), b(max), c(current), d(stat);
    return vc::whisper::available_host_bytes(a, b, c, d);
  };
  const char* meminfo = "MemTotal: 9000 kB\nMemAvailable:    4000 kB\n";
  assert(host(meminfo, "max\n", "100", "") == 4000 * 1024);  // no cgroup limit
  assert(host(meminfo, "3000000", "2500000", "anon 1\ninactive_file 400000\nactive_file 100000\n") == 1000000);
  assert(host(meminfo, "100", "200", "") == 0);              // already over the limit
  assert(host("", "", "", "") == UINT64_MAX);                // unknown: do not refuse
}
