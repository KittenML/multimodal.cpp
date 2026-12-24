// The joining of a long recording decoded in parts, with a fake decoder in place of IndicConformer.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../models/indic/phone/src/in_parts.h"

namespace {

struct Token {
  std::string piece;
  int64_t f0, f1;
};
struct Result {
  std::string text;
  double frontend_ms = 0, encoder_ms = 0, decode_ms = 0, total_ms = 0;
  int64_t frames = 0;
  uint64_t enc_hash = 0;
  std::vector<Token> tokens;
  std::string language;
};

int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "failed: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  // 60 s with a quiet second at 20 s and at 40 s, where the cuts must fall.
  std::vector<float> pcm(60 * 16000, 0.5f);
  for (const int at : {20, 40})
    for (size_t i = at * 16000; i < size_t(at + 1) * 16000; ++i) pcm[i] = 0.f;

  std::vector<size_t> parts;
  const auto all = vc::indic::decode_in_parts(pcm, [&](const float*, size_t n) {
    parts.push_back(n);
    Result r;
    if (parts.size() == 3) {  // a silent last part: its language must not win
      r.language = "bn";
      return r;
    }
    r.text = "word";
    r.tokens = {{"word", 1, 2}};  // no word mark, as the first token of a cut can be
    r.language = parts.size() == 1 ? "ta" : "hi";
    r.frames = 10;
    return r;
  });
  check(parts.size() == 3, "three parts");
  size_t total = 0;
  for (const size_t n : parts) {
    check(n <= 25 * 16000, "a part is at most 25 s");
    total += n;
  }
  check(total == pcm.size(), "the parts cover the recording");
  check(parts[0] == 20 * 16000, "the first cut falls in the quiet second");
  check(all.text == "word word", "texts are joined with a space");
  check(all.tokens.size() == 2 && all.tokens[1].piece == "\xE2\x96\x81word", "a part begins a new word");
  check(all.tokens[0].f0 == 1 && all.tokens[1].f0 == 251 && all.tokens[1].f1 == 252, "times are of the whole recording");
  check(all.language == "hi", "language of the last part with words");
  check(all.frames == 20, "frames are summed");

  int calls = 0;
  vc::indic::decode_in_parts(std::vector<float>(25 * 16000), [&](const float*, size_t) {
    ++calls;
    return Result{};
  });
  check(calls == 1, "a short recording is decoded once");
  return failures ? 1 : 0;
}
