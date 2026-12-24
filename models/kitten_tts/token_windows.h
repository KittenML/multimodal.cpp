#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// A word can hold more sounds than the model reads at once. ids is: start, the sounds, end, pad; so is every piece,
// with at most max_tokens in all.
// shortcut: a cut can fall inside a word; only a run of hundreds of letters gets that long.
inline std::vector<std::vector<int64_t>> token_windows(const std::vector<int32_t>& ids, size_t max_tokens) {
  std::vector<std::vector<int64_t>> pieces;
  for (size_t at = 1; at + 2 < ids.size(); at += max_tokens - 3) {
    std::vector<int64_t> piece{ids.front()};
    piece.insert(piece.end(), ids.begin() + at, ids.begin() + std::min(at + max_tokens - 3, ids.size() - 2));
    piece.insert(piece.end(), ids.end() - 2, ids.end());
    pieces.push_back(std::move(piece));
  }
  return pieces;
}
