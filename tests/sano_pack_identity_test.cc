#include "../models/sano/src/pack_identity.h"
#include <cassert>
int main() {
  using sano::matches_pack;
  assert(matches_pack("amy", "en-us", "amy", "en", 22050));
  assert(matches_pack("hfc", "en", "hfc", "en_US", 22050));
  assert(matches_pack("cs", "cs-CZ", "cs", "cs", 22050));
  assert(!matches_pack("hfc", "en", "amy", "en", 22050));
  assert(!matches_pack("de", "de", "de", "en", 22050));
  assert(!matches_pack("hfc", "en", "hfc", "en", 24000));
  assert(!matches_pack("../hfc", "en", "../hfc", "en", 22050));
}
