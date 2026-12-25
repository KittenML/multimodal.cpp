// Joining speaker turns to a transcript (server/src/speakers.cc).

#include "../server/src/speakers.h"

#include <cstdio>
#include <cstdlib>

using nlohmann::json;

#define CHECK(x) \
  do { \
    if (!(x)) { \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #x); \
      std::exit(1); \
    } \
  } while (0)

int main() {
  const std::vector<vc::SpeakerTurn> turns{{0.0, 2.0, "speaker_0"}, {2.4, 5.0, "speaker_1"}};
  const auto word = [](const char* w, double start, double end) {
    return json{{"word", w}, {"start", start}, {"end", end}};
  };

  // A segment in which the speaker changes is split before the new speaker's first word, keeping the text.
  json segments = json::array({{{"id", 0}, {"start", 0.0}, {"end", 4.0}, {"text", " Shall we start? Yes, go ahead."}}});
  json words = json::array({word(" Shall", 0.1, 0.5), word(" we", 0.5, 0.8), word(" start?", 0.9, 1.6),
                            word(" Yes,", 2.5, 2.9), word(" go", 3.0, 3.2), word(" ahead.", 3.2, 3.9)});
  vc::label_speakers(segments, words, turns);
  CHECK(segments.size() == 2);
  CHECK(segments[0]["speaker"] == "speaker_0" && segments[1]["speaker"] == "speaker_1");
  CHECK(segments[0]["text"].get<std::string>() + segments[1]["text"].get<std::string>() ==
        " Shall we start? Yes, go ahead.");
  CHECK(segments[0]["start"] == 0.0 && segments[0]["end"] == 1.6 && segments[1]["start"] == 2.5 &&
        segments[1]["end"] == 4.0);
  CHECK(segments[0]["id"] == 0 && segments[1]["id"] == 1);
  CHECK(words[0]["speaker"] == "speaker_0" && words[5]["speaker"] == "speaker_1");
  CHECK(vc::speaker_lines(segments) == "speaker_0: Shall we start?\nspeaker_1: Yes, go ahead.");

  // The text is never rewritten: a word it writes differently cannot be a cut.
  segments = json::array({{{"start", 0.0}, {"end", 4.0}, {"text", "Twenty-one. No."}}});
  words = json::array({word("21", 0.1, 1.0), word("No.", 2.5, 3.0)});
  vc::label_speakers(segments, words, turns);
  CHECK(segments.size() == 1 && segments[0]["text"] == "Twenty-one. No." && segments[0]["speaker"] == "speaker_1");
  segments = json::array({{{"start", 0.0}, {"end", 4.0}, {"text", "Twenty-one. No."}}});
  words = json::array({word("Twenty-one.", 0.1, 1.0), word("no", 2.5, 3.0)});
  vc::label_speakers(segments, words, turns);
  CHECK(segments.size() == 1 && segments[0]["text"] == "Twenty-one. No." && segments[0]["speaker"] == "speaker_0");

  // A word timed past its segment's end is in neither text twice.
  segments = json::array({{{"start", 0.0}, {"end", 2.0}, {"text", " Shall we start?"}},
                          {{"start", 2.0}, {"end", 4.0}, {"text", " Yes, go ahead."}}});
  words = json::array({word("Shall", 0.1, 0.5), word("we", 0.5, 0.8), word("start?", 1.6, 2.6),
                       word("Yes,", 2.6, 2.9), word("go", 3.0, 3.2), word("ahead.", 3.2, 3.9)});
  vc::label_speakers(segments, words, turns);
  CHECK(segments.size() == 2 && segments[0]["text"] == " Shall we start?" && segments[1]["text"] == " Yes, go ahead.");
  CHECK(segments[0]["speaker"] == "speaker_0" && segments[1]["speaker"] == "speaker_1");

  // With the model's own count of each segment's words, a late word stays with its segment.
  segments = json::array({{{"start", 0.0}, {"end", 2.0}, {"text", " Well, I guess so"}},
                          {{"start", 2.0}, {"end", 4.0}, {"text", " I think so too."}}});
  words = json::array({word("Well,", 0.1, 0.4), word("I", 0.4, 0.5), word("guess", 0.5, 0.9), word("so", 1.6, 2.6),
                       word("I", 2.6, 2.7), word("think", 2.7, 3.0), word("so", 3.0, 3.2), word("too.", 3.2, 3.6)});
  vc::label_speakers(segments, words, {{0.0, 2.5, "speaker_0"}, {2.5, 4.0, "speaker_1"}}, json::array({4, 4}));
  CHECK(vc::speaker_lines(segments) == "speaker_0: Well, I guess so\nspeaker_1: I think so too.");

  // A short word is not found inside another one.
  segments = json::array({{{"start", 0.0}, {"end", 4.0}, {"text", "This is it, I said."}}});
  words = json::array({word("This", 0.1, 0.4), word("is", 0.4, 0.6), word("it,", 0.6, 0.9), word("I", 2.5, 2.6),
                       word("said.", 2.6, 3.0)});
  vc::label_speakers(segments, words, turns);
  CHECK(segments.size() == 2 && segments[0]["text"] == "This is it, " && segments[1]["text"] == "I said.");

  // Chinese and Japanese are written without spaces, also between segments of one speaker.
  segments = json::array({{{"start", 0.0}, {"end", 1.0}, {"text", "你好。"}}, {{"start", 1.0}, {"end", 1.5}, {"text", "再见。"}}});
  words = json::array({word("你好", 0.0, 0.9), word("再见", 1.0, 1.4)});
  vc::label_speakers(segments, words, turns);
  CHECK(vc::speaker_lines(segments) == "speaker_0: 你好。再见。");

  // A turn that ends before it starts labels something and crashes nothing.
  segments = json::array({{{"start", 0.0}, {"end", 1.0}, {"text", "x"}}});
  words = json::array();
  vc::label_speakers(segments, words, {{1e308, -1e308, "a"}});
  CHECK(segments[0]["speaker"] == "a");

  // Without word times a segment takes the speaker who covers most of it; one between turns takes the nearest.
  segments = json::array({{{"start", 1.5}, {"end", 4.5}, {"text", "a"}},
                          {{"start", 2.05}, {"end", 2.1}, {"text", "b"}},
                          {{"start", 6.0}, {"end", 7.0}, {"text", "c"}}});
  json none = json::array();
  vc::label_speakers(segments, none, turns);
  CHECK(segments[0]["speaker"] == "speaker_1");
  CHECK(segments[1]["speaker"] == "speaker_0");
  CHECK(segments[2]["speaker"] == "speaker_1");
  CHECK(vc::speaker_lines(segments) == "speaker_1: a\nspeaker_0: b\nspeaker_1: c");

  // Words after the last segment's end still belong to it, and one speaker's segments make one line.
  segments = json::array({{{"start", 0.0}, {"end", 1.0}, {"text", "one"}}, {{"start", 1.0}, {"end", 1.5}, {"text", "two"}}});
  words = json::array({word("one", 0.0, 0.9), word("two", 1.6, 1.9)});
  vc::label_speakers(segments, words, turns);
  CHECK(segments.size() == 2 && vc::speaker_lines(segments) == "speaker_0: one two");

  // With no turns, as for a recording without speech, nothing changes.
  segments = json::array({{{"start", 0.0}, {"end", 1.0}, {"text", "x"}}});
  words = json::array();
  vc::label_speakers(segments, words, {});
  CHECK(!segments[0].contains("speaker") && vc::speaker_lines(segments) == "x");
  return 0;
}
