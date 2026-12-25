#include "segments.h"

#include <algorithm>
#include <cmath>

namespace mm_gigaam {
namespace {

using Interval = std::pair<double, double>;

// Speech intervals: a frame at or above the threshold opens one, a long enough run below the lower one closes it.
std::vector<Interval> intervals(std::span<const float> speech, double duration, const Segmentation& o) {
  const int silence = static_cast<int>(std::ceil(o.min_silence / kFrameSeconds - 1e-9));
  const double rate = 1 / kFrameSeconds;
  std::vector<Interval> out;
  bool open = false;
  int start = 0, quiet = -1;
  for (int i = 0; i < static_cast<int>(speech.size()); ++i) {
    if (speech[i] >= o.threshold) {
      quiet = -1;
      if (!open) start = i;
      open = true;
    } else if (speech[i] < o.neg_threshold && open) {
      if (quiet < 0) quiet = i;
      if (i - quiet + 1 < silence) continue;
      if ((quiet - start) * kFrameSeconds > o.min_speech) out.emplace_back(start / rate, quiet / rate);
      quiet = -1;
      open = false;
    }
  }
  if (open && duration - start / rate > o.min_speech) out.emplace_back(start / rate, duration);
  return out;
}

// Cuts speech longer than the limit where speech is least likely, into as few parts as possible.
void cut(double start, double end, std::span<const float> speech, double limit, double margin, std::vector<double>* cuts) {
  if (end - start <= limit) return;
  const double rate = 1 / kFrameSeconds;
  const int parts = static_cast<int>(std::ceil((end - start) / limit));
  int best = -1;
  for (int k = static_cast<int>(std::ceil((start + margin) * rate - 1e-9)),
           last = static_cast<int>(std::ceil((end - margin) * rate - 1e-9));
       k < last; ++k) {
    if (std::ceil((k / rate - start) / limit) + std::ceil((end - k / rate) / limit) != parts) continue;
    if (best < 0 || speech[k] < speech[best]) best = k;
  }
  if (best < 0) {
    for (int q = 1; q < parts; ++q) cuts->push_back(start + (end - start) * q / parts);
    return;
  }
  cut(start, best / rate, speech, limit, margin, cuts);
  cuts->push_back(best / rate);
  cut(best / rate, end, speech, limit, margin, cuts);
}

}  // namespace

std::vector<Interval> segments(std::span<const float> speech, double duration, const Segmentation& o) {
  const double limit = o.longest - std::max(2 * o.pad, o.merge_gap) - 1e-3, margin = 0.1 * o.longest;
  std::vector<Interval> pieces;
  for (const auto& [start, end] : intervals(speech, duration, o)) {
    std::vector<double> cuts;
    cut(start, end, speech, limit, margin, &cuts);
    double from = start;
    for (const double at : cuts) pieces.emplace_back(std::exchange(from, at), at);
    pieces.emplace_back(from, end);
  }
  std::vector<Interval> out;
  for (size_t i = 0; i < pieces.size();) {
    size_t j = i;  // pieces [i, j] have no pause longer than the gap between them
    while (j + 1 < pieces.size() && pieces[j + 1].first - pieces[j].second <= o.merge_gap + 1e-9) ++j;
    double start = std::max(0.0, pieces[i].first - o.pad);
    const double end = std::min(duration, pieces[j].second + o.pad);
    size_t k = i;
    while (end - start > o.longest + 1e-9) {  // cut in the longest pause that keeps this part within the limit
      double pause = -1, middle = 0;
      size_t before = k;
      for (size_t m = k; m < j; ++m) {
        const double at = (pieces[m].second + pieces[m + 1].first) / 2;
        if (at - start > o.longest + 1e-9) break;
        const double length = pieces[m + 1].first - pieces[m].second;
        if (length >= pause) pause = length, middle = at, before = m;  // of equal ones the later, as the publisher
      }
      if (pause < 0) break;
      out.emplace_back(start, middle);
      start = middle;
      k = before + 1;
    }
    out.emplace_back(start, end);
    i = j + 1;
  }
  return out;
}

}  // namespace mm_gigaam
