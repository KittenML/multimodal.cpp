// A request cannot size the BreezeTTS streaming decoder past what was measured.
#include <cstdio>

#include "../models/ggml_tts/stream_limits.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
  const auto refused = [](const char* key, double value, bool is_number = true) {
    return vc::ggml_tts::stream_control_error(key, is_number, value) != nullptr;
  };
  CHECK(!refused("stream_frames_per_event", 1) && !refused("stream_frames_per_event", 50));
  CHECK(refused("stream_frames_per_event", 0) && refused("stream_frames_per_event", 51));
  CHECK(refused("stream_frames_per_event", 40000) && refused("stream_frames_per_event", 2.5));
  CHECK(refused("stream_frames_per_event", 0, false));  // a string reaches the SDK as a number
  CHECK(!refused("stream_lookahead_margin", 0) && !refused("stream_lookahead_margin", 25));
  CHECK(refused("stream_lookahead_margin", -1) && refused("stream_lookahead_margin", 26));
  CHECK(refused("stream_lookahead_margin", 40000) && refused("stream_lookahead_margin", 0, false));
  CHECK(!refused("temperature", 40000) && !refused("instruct", 0, false));
  return 0;
}
