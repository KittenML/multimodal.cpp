// Checks the host side of Cohere word timing: the CTC path, label spans, chunked label alignment, boundary placement
// and case folding.

#include "../models/cohere_asr/word_timing.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
  }
}

// Log probabilities with `good` where each frame's preferred label is, and `bad` elsewhere.
std::vector<float> scores(int classes, const std::vector<int>& preferred, float good = -0.1f, float bad = -5.0f) {
  std::vector<float> log_probs(preferred.size() * classes, bad);
  for (size_t frame = 0; frame < preferred.size(); ++frame) log_probs[frame * classes + preferred[frame]] = good;
  return log_probs;
}

// Pointers to the rows of a frames x classes matrix.
std::vector<const float*> rows(const std::vector<float>& matrix, int classes) {
  std::vector<const float*> out;
  for (size_t at = 0; at < matrix.size(); at += classes) out.push_back(matrix.data() + at);
  return out;
}

void ctc_path() {
  using mm_cohere_asr::best_ctc_path;
  constexpr int classes = 3, blank = 2;
  {
    const std::vector<int> targets = {0, 1};
    const auto matrix = scores(classes, {0, blank, 1, 1});
    const auto path = best_ctc_path(rows(matrix, classes), classes, targets);
    expect(path == std::vector<int>({0, blank, 1, 1}), "the path follows each frame's best label");
  }
  {
    // A repeated label needs a blank between its two frames.
    const std::vector<int> targets = {0, 0};
    const auto three = scores(classes, {0, 0, 0});
    expect(best_ctc_path(rows(three, classes), classes, targets) == std::vector<int>({0, blank, 0}),
           "a repeated label is split by a blank");
    const auto two = scores(classes, {0, 0});
    expect(best_ctc_path(rows(two, classes), classes, targets).empty(), "too few frames give no path");
  }
  {
    // On equal scores the path stays in its state and ends on the last label rather than the final blank.
    const std::vector<int> targets = {0};
    const std::vector<float> flat(2 * classes, -1.0f);
    expect(best_ctc_path(rows(flat, classes), classes, targets) == std::vector<int>({0, 0}),
           "ties stay and end on the label");
  }
  {
    // Free frames (null rows) cost nothing, so labels the real frames do not want move onto them.
    const std::vector<int> targets = {0, 1};
    const auto matrix = scores(classes, {0, blank});
    auto frames = rows(matrix, classes);
    frames.push_back(nullptr);
    expect(best_ctc_path(frames, classes, targets) == std::vector<int>({0, blank, 1}), "a free frame takes a label");
  }
}

// One chunk's head outputs with log_total zero, so each logit is its log probability; every CTC frame prefers one
// class.
mm_cohere_asr::TimingScores chunk(int classes, const std::vector<int>& preferred, int spectrogram_frames) {
  mm_cohere_asr::TimingScores out;
  out.classes = classes;
  out.frames = static_cast<int>(preferred.size());
  out.spectrogram_frames = spectrogram_frames;
  out.ctc = scores(classes, preferred);
  out.log_total.assign(preferred.size(), 0.0f);
  out.boundary.assign(2 * static_cast<size_t>(spectrogram_frames), 0.0f);
  return out;
}

void chunked_labels() {
  using mm_cohere_asr::LabelAligner;
  using Spans = std::vector<std::pair<int, int>>;
  constexpr int classes = 4, blank = 3;
  {
    // One chunk: each label covers 8 spectrogram frames per CTC frame.
    LabelAligner aligner({0, 1}, blank, 1);
    aligner.add(chunk(classes, {blank, 0, 0, 1}, 32));
    std::string problem;
    expect(aligner.finish(&problem) == Spans({{8, 24}, {24, 32}}) && problem.empty(), "one chunk");
  }
  {
    // Six labels in four frames fit only at two steps per frame (40 ms); nine do not fit at all.
    LabelAligner dense({0, 1, 2, 0, 1, 2}, blank, 1);
    dense.add(chunk(classes, {0, 1, 2, 0}, 32));
    std::string problem;
    const auto spans = dense.finish(&problem);
    expect(spans.size() == 6 && problem.empty() && spans.front().first == 0 && spans.back().second == 32,
           "dense speech is timed in 40 ms steps");
    LabelAligner too_dense({0, 1, 2, 0, 1, 2, 0, 1, 2}, blank, 1);
    too_dense.add(chunk(classes, {0, 1, 2, 0}, 32));
    expect(too_dense.finish(&problem).empty() && !problem.empty(), "text too long for one chunk is reported");
  }
  {
    // Two chunks with a silent border: the first chunk's labels are placed when the second arrives. The second
    // chunk is 30 spectrogram frames long, so its last CTC frame is cut at the chunk's end.
    LabelAligner aligner({0, 1, 2}, blank, 2);
    aligner.add(chunk(classes, {0, blank, 1, blank}, 32));
    expect(aligner.placed() == 0, "a border waits for the chunks after it");
    aligner.add(chunk(classes, {blank, blank, blank, 2}, 30));
    std::string problem;
    expect(aligner.finish(&problem) == Spans({{0, 8}, {16, 24}, {56, 62}}), "labels are placed across chunks");
  }
  {
    // The first border is not silent (label 0 runs across it), so it moves to the second border.
    LabelAligner aligner({0, 1}, blank, 3);
    aligner.add(chunk(classes, {blank, blank, blank, 0}, 32));
    aligner.add(chunk(classes, {0, blank, 1, blank}, 32));
    aligner.add(chunk(classes, {blank, blank, blank, blank}, 32));
    std::string problem;
    expect(aligner.finish(&problem) == Spans({{24, 40}, {48, 56}}), "a label crossing a border stays whole");
  }
  {
    // More labels than frames: the speech holds the first four, the silent second chunk stays silent, and the
    // rest are not placed.
    std::vector<int> labels;
    for (int i = 0; i < 20; ++i) labels.push_back(i % 3);
    LabelAligner aligner(labels, blank, 2);
    aligner.add(chunk(classes, {0, 1, 2, 0}, 32));
    aligner.add(chunk(classes, {blank, blank, blank, blank}, 32));
    std::string problem;
    expect(aligner.finish(&problem) == Spans({{0, 8}, {8, 16}, {16, 24}, {24, 32}}) && problem.empty(),
           "labels beyond the audio are not placed");
  }
  {
    // No border is ever silent: after eight in a row, the labels before the ninth are placed anyway.
    std::vector<int> labels;
    for (int i = 0; i < 20; ++i) labels.push_back(i % 2);
    LabelAligner aligner(labels, blank, 20);
    for (int i = 0; i < 10; ++i) aligner.add(chunk(classes, {i % 2}, 8));
    expect(aligner.placed() == 0, "unsilent borders wait");
    aligner.add(chunk(classes, {10 % 2}, 8));
    expect(aligner.placed() == 9, "the ninth border settles without silence");
    for (int i = 11; i < 20; ++i) aligner.add(chunk(classes, {i % 2}, 8));
    std::string problem;
    const auto spans = aligner.finish(&problem);
    expect(spans.size() == 20 && spans[9] == std::pair(72, 80) && spans.back() == std::pair(152, 160),
           "every label is placed");
  }
}

void spans() {
  using mm_cohere_asr::label_runs;
  constexpr int blank = 2;
  const std::vector<int> path = {blank, 0, 0, blank, 1, 1, 1, blank};
  expect(label_runs(path, blank) == std::vector<std::pair<int, int>>({{1, 3}, {4, 7}}), "runs of one label");
  const std::vector<int> adjacent = {0, 1, blank, 0};
  expect(label_runs(adjacent, blank) == std::vector<std::pair<int, int>>({{0, 1}, {1, 2}, {3, 4}}),
         "adjacent labels and a label after a blank are separate spans");
}

void boundaries() {
  using mm_cohere_asr::place_boundaries;
  const mm_cohere_asr::EdgeSettings settings;  // reach 48, cost 0.05 per frame, at least 6 frames per word
  const std::vector<std::pair<int, int>> two = {{10, 20}, {30, 40}};
  {
    const std::vector<double> flat(100, 0.0);
    expect(place_boundaries(flat, flat, two, settings) == two, "flat scores keep the anchors");
  }
  {
    std::vector<double> starts(100, 0.0), ends(100, 0.0);
    starts[12] = 1.0;  // two frames from the anchor cost 0.1, less than the score gained
    ends[90] = 1.0;    // fifty frames away: outside the window
    const auto placed = place_boundaries(starts, ends, two, settings);
    expect(placed == std::vector<std::pair<int, int>>({{12, 20}, {30, 40}}), "a start moves to a nearby peak");
  }
  {
    std::vector<double> starts(100, 0.0), ends(100, 0.0);
    starts[10] = 0.5;
    const std::vector<std::pair<int, int>> short_word = {{10, 12}};
    expect(place_boundaries(starts, ends, short_word, settings) == std::vector<std::pair<int, int>>({{10, 16}}),
           "a word lasts at least the minimum duration");
  }
  {
    // The first word's end and the second word's start meet at the frame both heads prefer.
    std::vector<double> starts(100, 0.0), ends(100, 0.0);
    starts[25] = 1.0;
    ends[25] = 1.0;
    const std::vector<std::pair<int, int>> crossed = {{10, 30}, {20, 40}};
    expect(place_boundaries(starts, ends, crossed, settings) == std::vector<std::pair<int, int>>({{10, 25}, {25, 40}}),
           "words do not overlap");
  }
  {
    const std::vector<double> flat(5, 0.0);
    const std::vector<std::pair<int, int>> anchors = {{2, 4}};
    expect(place_boundaries(flat, flat, anchors, settings).empty(), "no placement when a word cannot fit");
  }
  {
    // Two equally good starts: the word ends where its end scores best, and with equal totals the start is the
    // latest that still allows it.
    std::vector<double> starts(100, 0.0), ends(100, 0.0);
    starts[19] = 0.05;
    starts[21] = -0.05;
    const std::vector<std::pair<int, int>> one = {{20, 40}};
    expect(place_boundaries(starts, ends, one, settings) == std::vector<std::pair<int, int>>({{20, 40}}),
           "ties keep the anchor");
  }
}

void folding() {
  using mm_cohere_asr::fold_case;
  expect(fold_case("\xC3\x84" "BC") == "\xC3\xA4" "bc", "Latin capitals fold");
  expect(fold_case("Stra\xC3\x9F" "e") == "strasse", "sharp s folds to ss");
  expect(fold_case("\xCE\xA3\xCE\x91\xCE\xA3") == "\xCF\x83\xCE\xB1\xCF\x83", "Greek capitals fold");
  expect(fold_case("\xC4\xB0") == "i\xCC\x87", "dotted capital I folds to i and a combining dot");
  expect(fold_case("\xEF\xAC\x81") == "fi", "the fi ligature folds to two letters");
  expect(fold_case("\xC7\x85") == "\xC7\x86", "a title-case digraph folds");
  expect(fold_case("\xE1\xBE\xBC") == "\xCE\xB1\xCE\xB9", "a Greek capital with iota subscript folds to two letters");
  expect(fold_case("\xE6\x97\xA5\xE6\x9C\xAC 42") == "\xE6\x97\xA5\xE6\x9C\xAC 42", "uncased text is kept");
}

}  // namespace

int main() {
  ctc_path();
  spans();
  chunked_labels();
  boundaries();
  folding();
  if (failures) return EXIT_FAILURE;
  std::puts("cohere word timing: all checks passed");
  return EXIT_SUCCESS;
}
