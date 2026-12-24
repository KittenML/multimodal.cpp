#include "speakers.h"

#include <algorithm>
#include <cctype>
#include <limits>

#include "vc/transcript.h"

namespace vc {
namespace {

using json = nlohmann::json;

// The turn that covers most of [start, end], or the nearest one when none does.
const std::string& speaker_at(double start, double end, const std::vector<SpeakerTurn>& turns) {
  const SpeakerTurn* best = &turns.front();
  double covered = 0, gap = std::numeric_limits<double>::infinity();
  for (const auto& turn : turns) {
    const double overlap = std::min(end, turn.end) - std::max(start, turn.start);
    if (overlap > covered) {
      best = &turn;
      covered = overlap;
    } else if (covered == 0 && -overlap < gap) {  // nothing covers it yet: -overlap is the distance to this turn
      best = &turn;
      gap = -overlap;
    }
  }
  return best->speaker;
}

std::string trimmed(const std::string& text) {
  const auto from = text.find_first_not_of(" \t\n");
  if (from == std::string::npos) return {};
  return text.substr(from, text.find_last_not_of(" \t\n") + 1 - from);
}

bool latin(char c) { return std::isalnum(static_cast<unsigned char>(c)); }  // ASCII letters and digits

// Where each word of [first, next) starts in `text`, searching in order. npos for a word that the text writes
// differently, such as "21" for "Twenty-one".
std::vector<std::size_t> word_positions(const std::string& text, const json& words, std::size_t first,
                                        std::size_t next) {
  // A match much further on is another occurrence of a short word, not this one.
  constexpr std::size_t kNear = 80;
  std::vector<std::size_t> positions;
  std::size_t at = 0;
  for (std::size_t i = first; i < next; ++i) {
    const auto word = trimmed(words[i].value("word", ""));
    auto found = word.empty() ? std::string::npos : text.find(word, at);
    while (found != std::string::npos && found > 0 && latin(word[0]) && latin(text[found - 1]))  // inside a word
      found = text.find(word, found + 1);
    if (found != std::string::npos && found > at + kNear) found = std::string::npos;
    if (found != std::string::npos) at = found + word.size();
    positions.push_back(found);
  }
  return positions;
}

// Cuts `segment` before each word, found in its text, at which the speaker changes. The pieces' texts together are the
// segment's text, unchanged.
void split(const json& segment, const json& words, std::size_t first, std::size_t next, json& out) {
  const auto text = segment.value("text", "");
  const auto positions = word_positions(text, words, first, next);
  std::size_t begin = 0, from = first;  // the current piece's first byte and first word
  json speaker;
  double start = segment.value("start", 0.0);
  const auto piece = [&](std::size_t stop, double end) {
    json part = segment;
    part["text"] = text.substr(begin, stop - begin);
    part["speaker"] = speaker;
    part["start"] = start;
    part["end"] = end;
    out.push_back(std::move(part));
  };
  for (std::size_t i = first; i < next; ++i) {
    const auto position = positions[i - first];
    if (position == std::string::npos) continue;
    if (!speaker.is_null() && words[i]["speaker"] != speaker && position > begin) {
      piece(position, words[i - 1].value("end", 0.0));
      begin = position;
      from = i;
      start = words[from].value("start", 0.0);
    }
    speaker = words[i]["speaker"];
  }
  if (speaker.is_null()) speaker = words[first]["speaker"];
  piece(text.size(), segment.value("end", 0.0));
}

}  // namespace

void label_speakers(json& segments, json& words, const std::vector<SpeakerTurn>& turns) {
  if (turns.empty() || !segments.is_array()) return;
  const std::size_t count = words.is_array() ? words.size() : 0;
  for (std::size_t i = 0; i < count; ++i)
    words[i]["speaker"] = speaker_at(words[i].value("start", 0.0), words[i].value("end", 0.0), turns);

  json out = json::array();
  std::size_t next = 0;  // the first word that no segment has taken
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const json& segment = segments[s];
    const double end = segment.value("end", 0.0);
    // The words of this segment: those whose middle lies before it ends, and all that are left for the last one.
    const std::size_t first = next;
    while (next < count && (s + 1 == segments.size() ||
                            words[next].value("start", 0.0) + words[next].value("end", 0.0) <= 2 * end))
      ++next;
    if (next > first) {
      split(segment, words, first, next, out);
      continue;
    }
    json whole = segment;
    whole["speaker"] = speaker_at(segment.value("start", 0.0), end, turns);
    out.push_back(std::move(whole));
  }
  for (std::size_t i = 0; i < out.size(); ++i)
    if (out[i].contains("id")) out[i]["id"] = i;
  segments = std::move(out);
}

std::string speaker_lines(const json& segments) {
  std::string lines, speaker;
  for (const auto& segment : segments) {
    const auto text = trimmed(segment.value("text", ""));
    if (text.empty()) continue;
    const auto who = segment.value("speaker", "");
    if (!lines.empty() && who == speaker) {
      lines += joint(lines, text) + text;
      continue;
    }
    speaker = who;
    if (!lines.empty()) lines += '\n';
    lines += who.empty() ? text : who + ": " + text;
  }
  return lines;
}

}  // namespace vc
