// Kokoro request languages (models/kokoro/backend.h): tags, primary subtags and one-letter codes map to voice codes.
#include "../../models/kokoro/backend.h"
#include "mm_test.h"

using mm_kokoro::language_label;
using mm_kokoro::request_language;

TEST(request_language_maps_tags) {
  CHECK(request_language("fr", "f") == "f");
  CHECK(request_language("pt", "p") == "p");
  CHECK(request_language("PT-BR", "a") == "p");
  CHECK(request_language("en", "b") == "b");
  CHECK(request_language("en", "f") == "a");
  CHECK(request_language("z", "a") == "z");
  CHECK(request_language("de", "a").empty());
  CHECK(std::string(language_label('j')) == "ja");
  CHECK(*language_label('x') == '\0');
}
TEST_MAIN
