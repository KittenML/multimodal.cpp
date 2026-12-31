// A value that the engine refuses when it runs is the request's mistake; anything else that fails a run is not.
#include <cstdio>

#include "../models/ggml_tts/refusals.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
  const auto field = [](const char* message, std::vector<std::string> sent = {}) {
    return vc::ggml_tts::refused_field(message, sent);
  };
  // The sentences of the pinned audio.cpp.
  CHECK(field("unsupported OmniVoice instruct items: 'sad' (unsupported)") == "instructions");
  CHECK(field("conflicting OmniVoice instruct items in the same category: 'male' vs 'female'") == "instructions");
  CHECK(field("OmniVoice instruct cannot mix Chinese dialect and English accent") == "instructions");
  CHECK(field("unsupported OmniVoice language 'Klingon'; use an ISO language id") == "language");
  CHECK(field("temperature must be positive", {"temperature"}) == "temperature");
  CHECK(field("top_k must be an integer", {"top_p", "top_k"}) == "top_k");
  CHECK(field("BreezeTTS guidance_scale must be non-negative", {"guidance_scale"}) == "guidance_scale");
  CHECK(field("Qwen3 TTS temperature must be positive when sampling", {"temperature"}) == "temperature");
  CHECK(field("text_chunk_mode must be one of default, tag_aware", {"text_chunk_mode"}) == "text_chunk_mode");
  // Not the request's doing: a value that it did not set, and failures of the run.
  CHECK(field("temperature must be positive").empty());
  CHECK(field("top_k must be an integer", {"top"}).empty());
  CHECK(field("OmniVoice chunk token codebook mismatch", {"temperature"}).empty());
  CHECK(field("unexpected waveform size, channel count or sample rate").empty());
  // A word where BreezeTTS reads a number never reaches it: it would answer "stoll".
  CHECK(vc::ggml_tts::is_text_control("instruct") && !vc::ggml_tts::is_text_control("text_chunk_size"));
  CHECK(vc::ggml_tts::is_number_text("50") && vc::ggml_tts::is_number_text("0.7"));
  CHECK(!vc::ggml_tts::is_number_text("a") && !vc::ggml_tts::is_number_text("5a") && !vc::ggml_tts::is_number_text(""));
  CHECK(vc::ggml_tts::control_error("text_chunk_size", true) == "text_chunk_size must be a number");
  CHECK(vc::ggml_tts::control_error("duration_sec", false).starts_with("duration_sec must be a number of seconds"));
  return 0;
}
