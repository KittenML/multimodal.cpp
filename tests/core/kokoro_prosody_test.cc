#include "../../models/kokoro/prosody_only.h"

int main() {
  using mm_kokoro::reject_prosody_only;
  if (!reject_prosody_only({"...!!!???"}, "...!!!???")) return 1;
  if (!reject_prosody_only({"!!!"}, "!!!")) return 2;
  if (!reject_prosody_only({"\xe2", "\x80\xa6 \xe2\x80", "\x94\n\xe2\x80\xa6"}, "...")) return 3;
  if (reject_prosody_only({" ", "\n"}, " ")) return 4;
  if (reject_prosody_only({"hello", "!!!", "goodbye"}, "hello\n!!!\ngoodbye")) return 5;
  if (reject_prosody_only({",!"}, ",!")) return 6;
  if (reject_prosody_only({"!!!"}, "[x](/!!!/)")) return 7;
  if (reject_prosody_only({"\xff!"}, "!")) return 8;
  return 0;
}
