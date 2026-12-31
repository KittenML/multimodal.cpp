// Kokoro request languages (models/kokoro/backend.h): tags, primary subtags and one-letter codes map to voice codes.
#include "../../models/kokoro/backend.h"
#include "../../models/kokoro/frontend/phonemes.h"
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

TEST(unavailable_language_lists_only_loaded_tags) {
  const auto error = mm_kokoro::unavailable_language("p,a,p");
  CHECK(error.code == MM_ERR_UNSUPPORTED);
  CHECK(error.param == "language");
  CHECK(error.message == "Kokoro cannot use that language. Choose from en-us, pt-br.");
  CHECK(mm_kokoro::unavailable_language("").message == "Kokoro has no languages loaded.");
}

TEST(the_length_limit_counts_characters) {
  std::string japanese;
  for (int i = 0; i < 40000; ++i) japanese += "\u3042";  // 120,000 bytes
  CHECK(!mm_kokoro::too_long(japanese, 100000));
  CHECK(!mm_kokoro::too_long(japanese, 40000));
  CHECK(mm_kokoro::too_long(japanese + "\u3042", 40000));
  CHECK(mm_kokoro::too_long(std::string(100001, 'a'), 100000));
}

TEST(sentence_lines_leave_abbreviations_alone) {
  using mm_kokoro::sentence_lines;
  CHECK(sentence_lines("It rained. We left! Why? \"Because.\" He\u2026 The end.") == "It rained.\nWe left!\nWhy?\n\"Because.\"\nHe\u2026\nThe end.");
  for (const char* one : {"He went to St. Louis at 5 p.m. On Monday.", "The form, e.g. the blue one.", "Ask Dr. Lee, J. Smith and Mr. Kim.",
                          "Leeds vs. York.", "It costs 3.5 dollars, approx. 4 euros.", "Wait... what?"})
    CHECK(sentence_lines(one) == one);
  CHECK(sentence_lines("\u96e8\u3002\u98a8\u3002") == "\u96e8\u3002\n\u98a8\u3002");
  CHECK(sentence_lines("[Yahoo! Inc](/jəˈhuː/) grew. [Al. Bo](/ˈæl. ˈboʊ/) left. [So!] It ends.") ==
        "[Yahoo! Inc](/jəˈhuː/) grew.\n[Al. Bo](/ˈæl. ˈboʊ/) left.\n[So!]\nIt ends.");
  CHECK(sentence_lines("[好。](/xˈAʊ/)很好。[नमस्ते।](/nəməsteː/) आप। ठीक") == "[好。](/xˈAʊ/)很好。\n[नमस्ते।](/nəməsteː/) आप।\nठीक");
  CHECK(sentence_lines("See [our pricing](/pricing). It is cheap. [A long note. It goes on.] He [met. So") ==
        "See [our pricing](/pricing).\nIt is cheap.\n[A long note.\nIt goes on.]\nHe [met.\nSo");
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

TEST(a_marked_word_gets_the_given_sounds) {
  std::string asked;
  const auto espeak = [&](const std::string& text) {  // like the real one: a word sounds different at the end
    asked += "|" + text;
    std::string out = text;
    for (const auto& [from, to] : {std::pair{"zaviby", "zˈævɪbi"}, {"to akabiki", "tʊ akabiki"}, {"akabiki", "ˌækəbˈiki"}, {"Zavibee", "zˈævɪbi"}, {"to ", "tə "}, {"to", "tu"}, {"('", "( '"}})
      for (size_t at = 0; (at = out.find(from, at)) != std::string::npos; at += std::string(to).size())
        out.replace(at, std::string(from).size(), to);
    return out;
  };
  const auto say = [&](const std::string& text, const std::string& lang = "a", const std::string& vocab = "") {
    asked.clear();
    return mm_kokoro::phonemize(text, lang, vocab, espeak);
  };
  CHECK(say("go to [Oz](/ˈɑz/), to [Rome](/ɹˈOm/), to [Oz](/ɑz/)") == "go tʊ ˈɑz, tə ɹˈOm, tʊ ɑz");
  CHECK(say("[a](/ˈbʌtn̩/) [b](/ˈmɪɫk/) [c](/ˈwɔːtə(r)/)", "b") == "bˈʌtᵊn mˈɪlk wˈɔːtəɹ");
  CHECK(say("zaviby, [a](/b/)") == "zˈævɪbi,  b ");  // the made-up word itself
  CHECK(say("Zavibee, [a](/b/)") == "zˈævɪbi,  b ");
  CHECK(say("go to Rome") == "go tə Rome" && asked == "|go to Rome");
  CHECK(say("go to [Worcester](/wˈʊstəɹ/) now") == "go tə wˈʊstəɹ now");
  CHECK(say("[Worcester](/ˈwʊs.tɚ/)'s end, [Joe](/dʒoʊ/)!") == "wˈʊstəɹ's end, ʤO!");  // as dictionaries write it
  CHECK(say("[a](/ɡiːk/)") == "ɡik" && say("[a](/giːk/)", "b") == "ɡiːk" && say("[a](/peɪro/)", "e") == "peɪro");
  CHECK(say("[a](/ˌstɹɔːˈbɛɹi ˈdʒæm ˈtst/)") == "stɹˌɔbˈɛɹi ʤˈæm ˈtst");
  CHECK(say("你好[Kitten](/kˈɪtən/)吗", "z") == "你好 kˈɪtən 吗");
  for (const char* text : {"[1] go", "[a](https://b.c/d)", "a [b] (/c/)", "[](/c/)", "](/c/)", "[a](//)", "[a](/b", "[a](/b/", "[Step 1](/step-1/)"}) CHECK(say(text) == espeak(text));
  CHECK(say("[a](/ab/)", "a", "abc") == "ab");
  CHECK(say("[a [b](/c/)") == "[a c" && say("[" + std::string(40000, 'a') + "](/c/)") == "c");
  bool refused = false;
  try { say("go [a](/añ/)", "a", "abc"); } catch (const std::exception& e) {
    refused = std::string(e.what()) == "Kokoro has no sound \"ñ\" for [a](/añ/)";
  }
  CHECK(refused);
}
TEST_MAIN
