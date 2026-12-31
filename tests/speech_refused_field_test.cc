// A refusal of a speech request names a field that the request has.
#include <cstdio>

#include "../server/src/speech_input.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
  using nlohmann::json;
  const json none = json::object(), sampler{{"top_p", 0.5}}, control{{"nope", 1}};
  CHECK(vc::speech_refused_field("sampler", "kokoro has no sampler settings", sampler, none) == "top_p");
  CHECK(vc::speech_refused_field("", "sampler or watermark is not supported by this model", sampler, none) == "top_p");
  CHECK(vc::speech_refused_field("control_json", "kokoro has no request controls", none, control) == "nope");
  CHECK(vc::speech_refused_field("control_json", "unknown control b", none, {{"a", 1}, {"b", 1}}) == "b");
  CHECK(vc::speech_refused_field("control", "kyutai takes no request controls", none, control) == "nope");
  CHECK(vc::speech_refused_field("voice", "unknown voice", sampler, control) == "voice");
  CHECK(vc::speech_refused_field("", "something else", sampler, control).empty());
  return 0;
}
