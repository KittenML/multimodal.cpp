#undef NDEBUG
#include <cassert>

#include "../models/whisper/ggml/segment_text.h"

int main() {
  using vc::whisper::complete_characters;
  using vc::whisper::fills_a_window;
  constexpr size_t rate = 16000;
  // Clips of up to 29.5 s are decoded as before; a full window of 30 s and anything longer needs timestamps and the
  // temperature fallback.
  assert(!fills_a_window(5 * rate, rate));
  assert(!fills_a_window(29 * rate + rate / 2, rate));
  assert(fills_a_window(29 * rate + rate / 2 + 1, rate));
  assert(fills_a_window(30 * rate, rate));
  assert(fills_a_window(300 * rate, rate));

  // Text that is complete stays as it is.
  std::string unfinished;
  const std::string hindi = " \xe0\xa4\x95\xe0\xa5\x80", emoji = "\xf0\x9f\x98\x80";
  assert(complete_characters(unfinished, " And so" + hindi + emoji) == " And so" + hindi + emoji && unfinished.empty());
  // A segment that ends inside a character keeps the bytes back, and the next one completes it.
  assert(complete_characters(unfinished, hindi.substr(0, 6)) == hindi.substr(0, 4) && unfinished == "\xe0\xa5");
  assert(complete_characters(unfinished, "\x80 k") == "\xe0\xa5\x80 k" && unfinished.empty());
  for (size_t cut = 1; cut < 4; ++cut) {
    assert(complete_characters(unfinished, emoji.substr(0, cut)).empty());
    assert(complete_characters(unfinished, emoji.substr(cut)) == emoji && unfinished.empty());
  }
  // The next segment starts a new character: the unfinished one is dropped.
  assert(complete_characters(unfinished, "a\xe0\xa4") == "a" && complete_characters(unfinished, " b") == " b");
  // Bytes that are not UTF-8 are dropped: stray continuations, overlong forms, surrogates, too large values.
  assert(complete_characters(unfinished, "a\x80" "b\xc0\xaf" "c\xed\xa0\x80" "d\xf5" "e\xf4\x90\x80\x80" "f") == "abcdef");
  assert(unfinished.empty());
}
