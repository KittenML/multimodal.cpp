#include "../models/cohere_asr/stream_text.h"

#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* name, const std::string& got) {
  if (!ok) {
    std::fprintf(stderr, "%s: got \"%s\"\n", name, got.c_str());
    ++failures;
  }
}

// The transcript the server builds from final segments.
std::string joined(const std::vector<std::string>& segments) {
  std::string text;
  for (const auto& segment : segments) {
    if (!text.empty() && !segment.empty() && !std::isspace(static_cast<unsigned char>(segment.front())) &&
        !std::isspace(static_cast<unsigned char>(text.back()))) {
      text += ' ';
    }
    text += segment;
  }
  return text;
}

// Streams each chunk one byte at a time, as if every token added one byte, and checks the deltas against the
// joined segments.
void stream_bytes(const std::vector<std::string>& chunks, const char* name) {
  mm_cohere_asr::StreamText stream;
  std::string streamed;
  for (const auto& chunk : chunks) {
    stream.next_chunk();
    for (size_t length = 0; length <= chunk.size(); ++length) {
      const auto delta = stream.update(std::string_view(chunk).substr(0, length));
      streamed += delta;
      // A delta ends on a whole character.
      if (!delta.empty()) {
        const auto last = static_cast<unsigned char>(delta.back());
        check(last < 0x80 || (last & 0xC0) == 0x80, name, delta);
      }
    }
    streamed += stream.update(chunk, true);
  }
  check(streamed == joined(chunks), name, streamed);
}

}  // namespace

int main() {
  stream_bytes({"And so, my fellow Americans, ask not what your country can do for you."}, "one chunk");
  stream_bytes({"And so, my fellow", "Americans, ask not", "what your country can do for you."}, "chunks");
  stream_bytes({"Ends with a space ", "starts after it"}, "trailing space");
  stream_bytes({"", "", "First text"}, "silent start");
  stream_bytes({"Before", "", "after silence"}, "silent middle");
  stream_bytes({"Café, 日本語, emoji \xF0\x9F\x98\x80.", "Ñandú"}, "multibyte");

  // Byte tokens that spell one character arrive together.
  mm_cohere_asr::StreamText stream;
  stream.next_chunk();
  auto delta = stream.update("caf");
  check(delta == "caf", "ascii", delta);
  delta = stream.update("caf\xC3");
  check(delta.empty(), "first byte of two", delta);
  delta = stream.update("caf\xC3\xA9 \xE6\x97");
  check(delta == "\xC3\xA9 ", "completed character", delta);
  delta = stream.update("caf\xC3\xA9 \xE6\x97\xA5");
  check(delta == "\xE6\x97\xA5", "three bytes", delta);

  // A final transcript sends what is left, even an incomplete character.
  delta = stream.update("caf\xC3\xA9 \xE6\x97\xA5\xE6", true);
  check(delta == "\xE6", "final", delta);

  // Text already sent is never revised.
  stream.next_chunk();
  delta = stream.update("one");
  check(delta == " one", "separator", delta);
  delta = stream.update("two");
  check(delta.empty(), "revision", delta);
  return failures == 0 ? 0 : 1;
}
