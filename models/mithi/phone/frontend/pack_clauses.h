// pack_clauses.h: how mithi_fe.cc joins the clauses of a long sentence into pieces the model takes.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace mfe {

// Appends to `out` the clauses joined into pieces of at most `limit` phonemes. A clause longer than that has no mark to
// cut at, so its words are packed instead. `size` gives the phonemes of a text, or -1 when it fails.
template <typename Size>
bool pack_clauses(const std::vector<std::u32string>& clauses, int limit, const Size& size,
                  std::vector<std::u32string>* out) {
  std::u32string cur;
  const auto add = [&](const std::u32string& piece) {
    if (cur.empty()) {
      cur = piece;
      return true;
    }
    const int n = size(cur + U" " + piece);
    if (n < 0) return false;
    if (n <= limit) {
      cur += U" " + piece;
    } else {
      out->push_back(cur);
      cur = piece;
    }
    return true;
  };
  for (const auto& clause : clauses) {
    const int n = size(clause);
    if (n < 0) return false;
    if (n <= limit) {
      if (!add(clause)) return false;
      continue;
    }
    for (size_t at = 0; at < clause.size();) {  // words are one space apart
      const size_t space = std::min(clause.find(U' ', at), clause.size());
      if (!add(clause.substr(at, space - at))) return false;
      at = space + 1;
    }
  }
  if (!cur.empty()) out->push_back(cur);
  return true;
}

}  // namespace mfe
