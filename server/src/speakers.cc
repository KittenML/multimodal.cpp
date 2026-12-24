#include "speakers.h"

#include <algorithm>
#include <limits>

namespace vc {
namespace {

using json = nlohmann::json;

// The turn that covers most of [start, end], or the nearest one when none does.
const std::string& speaker_at(double start, double end, const std::vector<SpeakerTurn>& turns) {
  const SpeakerTurn* best = nullptr;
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

// Where each word starts in `text`, or empty when the words are not found in it in order.
std::vector<std::size_t> word_positions(const std::string& text, const json& words, std::size_t first,
                                        std::size_t last) {
  std::vector<std::size_t> positions;
  std::size_t at = 0;
  for (std::size_t i = first; i < last; ++i) {
    const auto word = trimmed(words[i].value("word", ""));
    const auto found = text.find(word, at);
    if (word.empty() || found == std::string::npos) return {};
    positions.push_back(found);
    at = found + word.size();
  }
  return positions;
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
    const double start = segment.value("start", 0.0), end = segment.value("end", 0.0);
    // The words of this segment: those whose middle lies before it ends, and all that are left for the last one.
    const std::size_t first = next;
    while (next < count && (s + 1 == segments.size() ||
                            words[next].value("start", 0.0) + words[next].value("end", 0.0) <= 2 * end))
      ++next;
    bool changes = false;
    for (std::size_t i = first + 1; i < next; ++i) changes |= words[i]["speaker"] != words[first]["speaker"];
    if (!changes) {
      json whole = segment;
      whole["speaker"] = next > first ? words[first]["speaker"] : json(speaker_at(start, end, turns));
      out.push_back(std::move(whole));
      continue;
    }
    const auto text = segment.value("text", "");
    const auto positions = word_positions(text, words, first, next);
    std::size_t from = first;
    for (std::size_t i = first + 1; i <= next; ++i) {
      if (i < next && words[i]["speaker"] == words[from]["speaker"]) continue;
      json piece = segment;
      piece["speaker"] = words[from]["speaker"];
      piece["start"] = from == first ? start : words[from].value("start", 0.0);
      piece["end"] = i == next ? end : words[i - 1].value("end", 0.0);
      if (positions.empty()) {  // the model wrote the segment differently from its words
        std::string said;
        for (std::size_t k = from; k < i; ++k) said += (said.empty() ? "" : " ") + trimmed(words[k].value("word", ""));
        piece["text"] = said;
      } else {
        const auto begin = from == first ? 0 : positions[from - first];
        const auto stop = i == next ? text.size() : positions[i - first];
        piece["text"] = text.substr(begin, stop - begin);
      }
      out.push_back(std::move(piece));
      from = i;
    }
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
      lines += ' ' + text;
      continue;
    }
    speaker = who;
    if (!lines.empty()) lines += '\n';
    lines += who.empty() ? text : who + ": " + text;
  }
  return lines;
}

}  // namespace vc
