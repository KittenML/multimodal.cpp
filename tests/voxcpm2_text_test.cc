// VoxCPM2's tokenizer rules on a tiny vocabulary: BPE on "▁" words, byte fallback, added tokens, the Chinese split.
#include <cstdio>

#include "../models/voxcpm2/text.h"

int main() {
  const std::string space = "\xe2\x96\x81", zhong = "\xe4\xb8\xad", wen = "\xe6\x96\x87";
  const std::vector<std::string> tokens{"<unk>", space, "a", "b", "ab", space + "ab", zhong, wen, zhong + wen,
                                        "<0xC3>", "<0xA9>", "<brk>"};
  const mm_voxcpm2::Tokenizer tokenizer(tokens, {"a b", space + " ab", zhong + " " + wen}, {11});
  const struct {
    std::string text;
    std::vector<int32_t> ids;
  } cases[] = {
      {"ab", {5}},                        // merged up to the word with its leading space
      {"ab ab", {5, 5}},                  // a space is the next word's "▁"
      {zhong + wen, {1, 6, 7}},           // a multi-character Chinese token is split back into characters
      {"\xc3\xa9", {1, 9, 10}},           // unknown character: its bytes
      {"ab<brk> ab", {5, 11, 5}},         // added tokens are cut out before BPE; no second "▁" after one
      {" ab", {5}},                       // a leading space already is the "▁"
      {"", {}},
  };
  int failed = 0;
  for (const auto& c : cases) {
    const auto got = tokenizer.encode(c.text);
    if (got == c.ids) continue;
    ++failed;
    std::printf("\"%s\":", c.text.c_str());
    for (int32_t id : got) std::printf(" %d", id);
    std::printf("\n");
  }
  return failed;
}
