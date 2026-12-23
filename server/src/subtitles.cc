#include "subtitles.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>

#include "vc/transcript.h"

namespace vc {
namespace {

constexpr int kRow = 42, kLine = 2 * kRow;  // columns; a Chinese, Japanese or Korean letter takes two

enum Break { kNone, kWord, kComma, kSentence };

struct Letter {
  size_t end;    // the byte after it
  int columns;   // of the text up to here
  Break after;   // whether a line can end here
};

bool wide(char32_t c) {
  return (c >= 0x1100 && c <= 0x115F) || (c >= 0x2E80 && c <= 0xA4CF) || (c >= 0xAC00 && c <= 0xD7A3) ||
         (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFF00 && c <= 0xFF60);
}
bool hangul(char32_t c) { return (c >= 0x1100 && c <= 0x115F) || (c >= 0xAC00 && c <= 0xD7A3); }
bool sentence_end(char32_t c) { return std::u32string_view(U".!?。！？।؟…").find(c) != std::u32string_view::npos; }
bool comma(char32_t c) { return std::u32string_view(U",;:，、；：،؛").find(c) != std::u32string_view::npos; }

std::vector<Letter> read(std::string_view text) {
  std::vector<char32_t> codes;
  std::vector<Letter> letters;
  int columns = 0;
  for (size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    size_t size = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    size = std::min(size, text.size() - i);
    char32_t code = size == 1 ? lead : lead & (0x7F >> size);
    for (size_t k = 1; k < size; ++k) code = code << 6 | (static_cast<unsigned char>(text[i + k]) & 0x3F);
    codes.push_back(code);
    letters.push_back({i += size, columns += wide(code) ? 2 : 1, kNone});
  }
  size_t word = 0;  // where the current word starts
  for (size_t i = 0; i + 1 < codes.size(); ++i) {
    if (codes[i] == ' ') word = i + 1;
    const bool space = codes[i + 1] == ' ';
    const bool letter = wide(codes[i]) && !hangul(codes[i]) && !sentence_end(codes[i + 1]) && !comma(codes[i + 1]);
    if (codes[i] == ' ' || (!space && !letter)) continue;
    // "Mr." and "St." do not end a sentence.
    const bool title = codes[i] == '.' && i - word <= 3 && codes[word] >= 'A' && codes[word] <= 'Z';
    letters[i].after = sentence_end(codes[i]) && !title ? kSentence : comma(codes[i]) ? kComma : kWord;
  }
  if (!letters.empty()) letters.back().after = kSentence;
  return letters;
}

struct Line {
  size_t first, last;  // letters
  size_t begin, end;   // bytes
  int before, columns;
  Break after;
};

// Ends a line after a sentence if one fits, else after a comma, else between two words.
// shortcut: Thai, Lao and Khmer have no spaces, so a line can end inside a word there; needs a word list to do better.
std::vector<Line> split(std::string_view text, const std::vector<Letter>& letters) {
  std::vector<Line> lines;
  for (size_t first = 0; first < letters.size();) {
    const size_t begin = first ? letters[first - 1].end : 0;
    const int before = first ? letters[first - 1].columns : 0, rest = letters.back().columns - before;
    std::optional<size_t> sentence, part, word;
    // Without a comma, two lines of the same length are better than a full one and a single word.
    const auto uneven = [&](size_t i) { return rest > 2 * kLine ? 0 : std::abs(2 * (letters[i].columns - before) - rest); };
    size_t last = first;
    for (size_t i = first; i < letters.size() && letters[i].columns - before <= kLine; last = i++) {
      const int columns = letters[i].columns - before;
      if (letters[i].after == kSentence && columns >= 25) sentence = i;
      if (letters[i].after == kComma && columns >= 35) part = i;
      if (letters[i].after != kNone && (!word || uneven(i) <= uneven(*word))) word = i;
    }
    if (rest > kLine) last = sentence ? *sentence : part ? *part : word.value_or(last);
    lines.push_back({first, last, begin, letters[last].end, before, letters[last].columns - before, letters[last].after});
    first = last + 1;
    while (first < letters.size() && text[letters[first - 1].end] == ' ') ++first;
  }
  return lines;
}

// Breaks a line that needs two rows near its middle.
std::string rows(std::string_view text, const std::vector<Letter>& letters, const Line& line) {
  std::string out(text.substr(line.begin, line.end - line.begin));
  if (line.columns <= kRow) return out;
  std::optional<size_t> best;
  const auto off = [&](size_t i) { return std::abs(2 * (letters[i].columns - line.before) - line.columns); };
  for (size_t i = line.first; i < line.last; ++i)
    if (letters[i].after != kNone && (!best || off(i) < off(*best))) best = i;
  if (!best) return out;
  const size_t at = letters[*best].end - line.begin;
  return out.replace(at, out[at] == ' ' ? 1 : 0, "\n");
}

struct Pause { double begin, end; };

// Chooses the start of each line among the ends of the pauses, all together: a line should take as long as its text needs
// at the speaker's pace. A line whose start has no pause gets the time that the pace gives.
std::vector<Pause> starts(const std::vector<Line>& lines, const std::vector<Pause>& pauses, double begin, double end) {
  // Time in which somebody speaks, up to the end of each pause and up to any moment.
  std::vector<double> spoken_until;
  double quiet = 0;
  for (const auto& p : pauses) spoken_until.push_back(p.end - begin - (quiet += p.end - p.begin));
  const double all = std::max(0.01, end - begin - quiet);
  int columns = 0;
  for (const auto& line : lines) columns += line.columns;
  const double pace = all / std::max(1, columns);

  struct Choice { Pause at; double spoken, cost; size_t from; };
  std::vector<std::vector<Choice>> choices{{{{begin, begin}, 0, 0, 0}}};
  const auto misfit = [&](double spoken, int width) {
    const double expected = width * pace, off = spoken - expected;
    return 4 * off * off / std::max(0.5, expected);
  };
  double expected = 0;
  for (size_t i = 1; i < lines.size(); ++i) {
    expected += lines[i - 1].columns * pace;
    std::vector<Choice> found;
    const auto consider = [&](Pause at, double spoken, double bonus) {
      Choice best{at, spoken, std::numeric_limits<double>::infinity(), 0};
      for (size_t k = 0; k < choices.back().size(); ++k) {
        const auto& from = choices.back()[k];
        if (at.end < from.at.end + 0.3) continue;
        if (const double cost = from.cost + misfit(spoken - from.spoken, lines[i - 1].columns) - bonus; cost < best.cost) best.cost = cost, best.from = k;
      }
      if (std::isfinite(best.cost)) found.push_back(best);
    };
    const int kind = lines[i - 1].after == kSentence ? 2 : lines[i - 1].after == kComma ? 1 : 0;
    double moment = begin + expected;  // without a pause: when that much was spoken
    for (size_t p = 0; p < pauses.size(); ++p) {
      consider(pauses[p], spoken_until[p], 1.5 * std::min(1.0, pauses[p].end - pauses[p].begin) * (kind + 0.5));
      if (spoken_until[p] <= expected) moment = pauses[p].end + expected - spoken_until[p];
    }
    consider({moment, moment}, expected, kind == 2 ? -2 : kind == 1 ? -1 : -0.5);
    if (found.empty()) found.push_back({{moment, moment}, expected, choices.back().front().cost, 0});
    // The best ones are enough. A model that takes hours at once gives thousands of lines and pauses.
    constexpr size_t kKept = 32;
    if (found.size() > kKept) {
      std::nth_element(found.begin(), found.begin() + kKept, found.end(), [](const Choice& a, const Choice& b) { return a.cost < b.cost; });
      found.resize(kKept);
      found.shrink_to_fit();  // else hours of text keep every candidate's memory
    }
    choices.push_back(std::move(found));
  }
  size_t best = 0;
  for (size_t k = 0; k < choices.back().size(); ++k) {
    auto& choice = choices.back()[k];
    choice.cost += misfit(all - choice.spoken, lines.back().columns);
    if (choice.cost < choices.back()[best].cost) best = k;
  }
  std::vector<Pause> out(lines.size());
  for (size_t i = lines.size(); i-- > 0; best = choices[i][best].from) out[i] = choices[i][best].at;
  return out;
}

}  // namespace

std::vector<SubtitleLine> subtitle_lines(const json& segments, std::span<const AudioPiece> pauses) {
  struct Segment { double start, end; std::string text; };
  std::vector<Segment> spoken;
  for (const auto& s : segments) {
    std::string text = s.value("text", "");
    text.erase(0, text.find_first_not_of(" \n"));
    text.erase(text.find_last_not_of(" \n") + 1);
    if (text.empty()) continue;
    const double start = s.value("start", 0.0), end = std::max(start, s.value("end", 0.0));
    // Some models take the end of "Mr." for the end of a sentence.
    if (!spoken.empty() && spoken.back().end - spoken.back().start < 1 && start - spoken.back().end < 0.5) {
      spoken.back().text += joint(spoken.back().text, text) + text;
      spoken.back().end = std::max(spoken.back().end, end);
    } else {
      spoken.push_back({start, end, std::move(text)});
    }
  }
  std::vector<SubtitleLine> out;
  for (auto& [start, end, text] : spoken) {
    const auto letters = read(text);
    const auto lines = split(text, letters);
    const double from = start, to = end;
    std::vector<Pause> inside;
    for (const auto& p : pauses) {
      const Pause pause{std::max(start, double(p.begin) / 16000), std::min(end, double(p.end) / 16000)};
      if (pause.end - pause.begin < 0.1) continue;
      if (lines.size() > 1 && pause.begin < start + 0.1) start = pause.end;  // silence before the first word
      else if (lines.size() > 1 && pause.end > end - 0.1) end = pause.begin;
      else inside.push_back(pause);
    }
    const auto at = starts(lines, inside, start, end);
    const auto ends = [&](size_t i) { return i + 1 < lines.size() ? at[i + 1].begin : end; };
    bool usable = true;
    for (size_t i = 0; i < lines.size(); ++i) usable = usable && ends(i) - at[i].end >= 0.05;
    // A detector that finds no voice (singing) leaves no time to share out: then every line gets its share of the segment.
    const double column = (to - from) / std::max(1, letters.empty() ? 1 : letters.back().columns);
    for (size_t i = 0; i < lines.size(); ++i) {
      const double begins = usable ? at[i].end : from + column * lines[i].before;
      const double finishes = usable ? ends(i) : i + 1 < lines.size() ? from + column * lines[i + 1].before : to;
      out.push_back({begins, finishes, rows(text, letters, lines[i])});
    }
  }
  return out;
}

}  // namespace vc
