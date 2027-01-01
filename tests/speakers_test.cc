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

// A talk that still goes on.
void live() {
  const auto word = [](const char* w, double start, double end) {
    return json{{"word", w}, {"start", start}, {"end", end}};
  };
  const auto turn = [](const char* type, double start, double end, const char* who) {
    return json{{"type", type}, {"start", start}, {"end", end}, {"speaker", who}};
  };
  const auto known = [](int ms) { return json{{"type", "transcript.text.progress"}, {"audio_end_ms", ms}}; };
  const char *ended = "transcript.text.segment", *open = "transcript.text.segment.partial";
  vc::LiveSpeakers speakers;
  speakers.add({{"type", ended}, {"id", "0"}, {"start", 0.0}, {"end", 2.0}, {"text", " Shall we? Yes."},
                {"words", {word(" Shall", 0.0, 0.4), word(" we?", 0.4, 0.8), word(" Yes.", 1.2, 1.9)}}});
  speakers.turn(turn(open, 0, 1, "speaker_0"));
  speakers.turn(known(1120));
  CHECK(speakers.take().empty());  // who speaks at its end is not known yet
  speakers.turn(turn(ended, 0, 1, "speaker_0"));
  speakers.turn(turn(open, 1.1, 2.24, "speaker_1"));
  speakers.turn(known(2240));
  auto named = speakers.take();
  CHECK(named.size() == 2 && named[0]["speaker"] == "speaker_0" && named[1]["speaker"] == "speaker_1");
  CHECK(named[0]["id"] == "0" && named[1]["id"] == "1" && named[1]["type"] == ended && !named[1].contains("words"));
  CHECK(speakers.take().empty());
  vc::LiveSpeakers timed(true);
  const json spoken = {word(" Shall", 0.0, 0.4), word(" we?", 0.4, 0.8), word(" Yes.", 1.2, 1.9)};
  timed.add({{"type", ended}, {"start", 0.0}, {"end", 2.0}, {"text", " Shall we? Yes."}, {"words", spoken}});
  timed.turn(turn(ended, 0.0, 1.0, "speaker_0"));
  timed.turn(turn(open, 1.1, 2.24, "speaker_1"));
  CHECK(timed.take().empty());
  timed.turn(known(2240));
  auto finished = timed.take();
  CHECK(finished.size() == 2 && finished[0]["words"].size() == 2 && finished[1]["words"].size() == 1);
  CHECK(finished[0]["words"][0]["speaker"] == "speaker_0" && finished[1]["words"][0]["speaker"] == "speaker_1");
  CHECK(finished[1]["words"][0]["start"] == 1.2);
  const auto tail = word(" Bye.", 2.5, 2.9);
  timed.add({{"type", ended}, {"start", 2.5}, {"end", 2.9}, {"text", " Bye."}, {"words", {tail}}});
  auto all_words = spoken;
  all_words.push_back(tail);
  timed.add({{"type", "transcript.text.done"}, {"words", all_words}});
  timed.lost();
  finished = timed.take();
  CHECK(finished.size() == 2 && finished[0]["words"][0] == tail);
  CHECK(finished[1]["words"][0]["speaker"] == "speaker_0" && finished[1]["words"][2]["speaker"] == "speaker_1");
  CHECK(finished[1]["words"][3] == tail && !finished[1]["segments"][0].contains("words"));

  // Equal-length terminal words from another sequence are passed through unchanged.
  for (const auto& terminal : {json::array({spoken[2], spoken[1], spoken[0]}),
                               json::array({spoken[0], spoken[1], 17})}) {
    vc::LiveSpeakers mismatch(true);
    mismatch.add({{"type", ended}, {"start", 0.0}, {"end", 2.0}, {"text", " Shall we? Yes."}, {"words", spoken}});
    mismatch.add({{"type", "transcript.text.done"}, {"words", terminal}});
    mismatch.turn(turn(ended, 0.0, 1.0, "speaker_0"));
    mismatch.turn(turn(ended, 1.1, 2.24, "speaker_1"));
    mismatch.turn({{"type", "transcript.text.done"}});
    const auto events = mismatch.take();
    CHECK(events.size() == 3 && events[0]["words"][0]["speaker"] == "speaker_0");
    CHECK(events.back()["words"] == terminal && events.back()["segments"].size() == 2);
  }

  // A turn that goes on is only counted as it stands last.
  speakers.turn(turn(open, 1.1, 3.36, "speaker_1"));
  speakers.turn(turn(ended, 1.1, 2.5, "speaker_1"));
  speakers.add({{"type", ended}, {"start", 2.6}, {"end", 3.0}, {"text", " No."}, {"words", {word(" No.", 2.6, 3.0)}}});
  speakers.turn(turn(open, 2.6, 3.36, "speaker_0"));
  speakers.turn(known(3360));
  named = speakers.take();
  CHECK(named.size() == 1 && named[0]["speaker"] == "speaker_0" && named[0]["id"] == "2");
  // The end does not wait, and the last event has all of them.
  speakers.add({{"type", ended}, {"start", 5.0}, {"end", 9.0}, {"text", " Bye."}, {"words", json::array()}});
  const json over{{"type", "transcript.text.done"}, {"text", "all"}, {"segments", json::array()}};
  speakers.add(over);
  CHECK(speakers.take().empty());
  speakers.turn(over);
  named = speakers.take();
  CHECK(named.size() == 2 && named[0]["speaker"] == "speaker_0");
  CHECK(named[1]["segments"].size() == 4 && !named[1]["segments"][0].contains("type") && named[1]["text"] == "all");
  // Without a single turn there is no name to give.
  vc::LiveSpeakers alone;
  alone.add({{"type", ended}, {"start", 0.0}, {"end", 1.0}, {"text", " Hm."}});
  alone.turn(over);
  named = alone.take();
  CHECK(named.size() == 1 && !named[0].contains("speaker"));
  // When the diarization model breaks off, only what was said before that has a name.
  vc::LiveSpeakers broken;
  broken.turn(turn(open, 0, 1.12, "speaker_0"));
  broken.turn(known(1120));
  for (const double end : {1.0, 2.0, 1800.0})
    broken.add({{"type", ended}, {"start", end - 1}, {"end", end}, {"text", " Hm."}});
  broken.add(over);
  CHECK(broken.take().size() == 1);
  broken.lost();
  named = broken.take();
  CHECK(named.size() == 3 && !named[0].contains("speaker") && !named[1].contains("speaker"));
  CHECK(named[2]["segments"][0]["speaker"] == "speaker_0" && !named[2]["segments"][2].contains("speaker"));
}

int main() {
  live();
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
