#undef NDEBUG
#include <cassert>

#include "vc/words.h"

int main() {
  // Nothing to say: ASCII signs, an ellipsis, a dash, CJK and full-width punctuation, emoji.
  for (const char* text : {"", ".", "!!!", "?! ... --", " \n", "\xe2\x80\xa6", "\xe2\x80\x94", "\xe3\x80\x82",
                           "\xef\xbc\x81\xef\xbc\x81", "\xf0\x9f\x98\x80"})
    assert(!vc::has_words(text));
  // Words: ASCII letters and digits, accented, Chinese, Hindi, and words among signs.
  for (const char* text : {"a", "7", "Hello.", "\xc3\xa9", "\xe4\xb8\xad", "\xe0\xa4\xa8", "... ok", "\xf0\x9f\x98\x80 yes"})
    assert(vc::has_words(text));
}
