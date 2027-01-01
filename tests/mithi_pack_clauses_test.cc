// Mithi cuts a long sentence into pieces at commas. A stretch with no mark was one piece, longer than the model takes:
// it is now cut between words. Here a text's size is its length.
#include <cstdio>
#include <string>
#include <vector>

#include "pack_clauses.h"

int main() {
  const auto size = [](const std::u32string& text) { return static_cast<int>(text.size()); };
  const auto pieces = [&](const std::vector<std::u32string>& clauses) {
    std::vector<std::u32string> out;
    return mfe::pack_clauses(clauses, 9, size, &out) ? out : std::vector<std::u32string>{};
  };
  using V = std::vector<std::u32string>;
  const bool ok = pieces({U"ab,", U"cd,", U"ef."}) == V{U"ab, cd,", U"ef."} &&
                  pieces({U"and then we walked and then"}) == V{U"and then", U"we walked", U"and then"} &&
                  pieces({U"a,", U"bb cc dd ee ff"}) == V{U"a, bb cc", U"dd ee ff"} &&
                  pieces({U"abcdefghijkl mn"}) == V{U"abcdefghijkl", U"mn"};
  if (!ok) std::fprintf(stderr, "the clauses were packed wrongly\n");
  return ok ? 0 : 1;
}
