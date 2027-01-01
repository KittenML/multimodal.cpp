// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/session.rs): what the finished-recording and live passes share.
#pragma once

#include "engine.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace tinyasr {

constexpr int kFrame = 640;        // 40 ms: the unit of all cuts and of the VAD flags
constexpr int kPad = 6;            // frames of silence the end-of-turn head is asked after (0.24 s)
constexpr int kCap = 20 * kRate;   // decoded length that forces a cut
constexpr int kTail = 12800;       // silence after a full pass's audio: the model writes the last word only once it hears some

struct Compressed {
  std::vector<float> audio;
  std::vector<int64_t> map;  // the original frame of each kept frame
};

// What a full pass hears of n frames starting at frame a: silence before the first speech cut to 1 s, pauses over 1.6 s
// to 0.8 + 0.8 s, and 0.8 s of silence after.
inline Compressed compress(std::span<const float> audio, const std::vector<bool>& v, int64_t a) {
  const size_t n = (audio.size() + kFrame - 1) / kFrame;
  const auto voiced = [&](size_t i) { return i < v.size() && v[i]; };
  size_t first = 0;
  while (first < n && !voiced(first)) ++first;
  std::vector<size_t> keep;
  for (size_t i = 0; i < n;) {
    if (voiced(i)) {
      keep.push_back(i++);
      continue;
    }
    size_t j = i;
    while (j < n && !voiced(j)) ++j;
    const bool lead = first == n || i < first;
    for (size_t k = i; k < j; ++k) {
      const bool ok = lead ? j - k <= 25 : j - i <= 40 || k - i < 20 || j - k <= 20;
      if (ok || (j == n && k - i < 20)) keep.push_back(k);
    }
    i = j;
  }
  Compressed out;
  out.audio.reserve(keep.size() * kFrame + kTail);
  for (const size_t k : keep) {
    const auto begin = audio.begin() + k * kFrame;
    const auto end = audio.begin() + std::min((k + 1) * kFrame, audio.size());
    out.audio.insert(out.audio.end(), begin, end);
    const size_t samples = end - begin;
    if (samples < kFrame) out.audio.resize(out.audio.size() + kFrame - samples, 0.f);
    out.map.push_back(a + static_cast<int64_t>(k));
  }
  out.audio.resize(out.audio.size() + kTail, 0.f);
  return out;
}

inline Compressed compress(const float* fr, size_t n, const std::vector<bool>& v, int64_t a) {
  return compress(std::span<const float>(fr, n * kFrame), v, a);
}

// Index j of the longest gap between word j and j + 1.
inline std::optional<size_t> longest_pause(const std::vector<TextWord>& ws) {
  std::optional<size_t> best;
  double gap = 0;
  for (size_t j = 0; j + 1 < ws.size(); ++j) {
    const double d = ws[j + 1].t - ws[j].te;
    if (d > gap) {
      gap = d;
      best = j;
    }
  }
  return best;
}

}  // namespace tinyasr
