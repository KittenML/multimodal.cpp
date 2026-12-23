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

TEST(sentence_lines_leave_abbreviations_alone) {
  using mm_kokoro::sentence_lines;
  CHECK(sentence_lines("It rained. We left! Why? \"Because.\" He\u2026 The end.") == "It rained.\nWe left!\nWhy?\n\"Because.\"\nHe\u2026\nThe end.");
  for (const char* one : {"He went to St. Louis at 5 p.m. On Monday.", "The form, e.g. the blue one.", "Ask Dr. Lee, J. Smith and Mr. Kim.",
                          "Leeds vs. York.", "It costs 3.5 dollars, approx. 4 euros.", "Wait... what?"})
    CHECK(sentence_lines(one) == one);
  CHECK(sentence_lines("\u96e8\u3002\u98a8\u3002") == "\u96e8\u3002\n\u98a8\u3002");
}

TEST(stream_pieces_start_small_and_are_ready_in_time) {
  using mm_kokoro::stream_pieces;
  using Pieces = std::vector<std::string>;
  const std::string a(40, 'a'), b(60, 'b'), c(69, 'c'), d(317, 'd');
  CHECK((stream_pieces({{a, a, a, b, a}}) == Pieces{a, a, a + " " + b, a}));  // 40, then up to 80, then up to 120
  // A long second sentence would come too late after a short first one, so the sound starts with both.
  CHECK((stream_pieces({{c, d}}) == Pieces{c + " " + d}));
  CHECK((stream_pieces({{d, d}}) == Pieces{d, d}));
  // Short sentences are joined, a short end stays with the piece before it, and lines stay apart.
  CHECK((stream_pieces({{"hi.", "ho.", a, a, "no."}, {b}}) == Pieces{"hi. ho. " + a, a + " no.", b}));
  // Phonemes count, not bytes.
  std::string wide;
  for (int i = 0; i < 40; ++i) wide += "\u0259";
  CHECK((stream_pieces({{wide, wide}}) == Pieces{wide, wide}));
  // A line with nothing to say, such as "---", changes nothing.
  CHECK((stream_pieces({{}, {a, a}, {}, {b}}) == stream_pieces({{a, a}, {b}})));
  CHECK(stream_pieces({}).empty() && stream_pieces({{}, {}}).empty());
}
TEST_MAIN
