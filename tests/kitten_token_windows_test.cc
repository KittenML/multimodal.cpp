#undef NDEBUG
#include <cassert>

#include "../models/kitten_tts/token_windows.h"

int main() {
  // start 0, the sounds, end 10, pad 0
  const auto ids = [](int sounds) {
    std::vector<int32_t> v{0};
    for (int i = 0; i < sounds; ++i) v.push_back(100 + i);
    v.insert(v.end(), {10, 0});
    return v;
  };
  // What fits is passed on unchanged.
  for (const int sounds : {1, 508, 509}) {
    const auto whole = ids(sounds);
    const auto pieces = token_windows(whole, 512);
    assert(pieces.size() == 1 && pieces[0] == std::vector<int64_t>(whole.begin(), whole.end()));
  }
  // What does not is cut into pieces that each start and end as a whole one does, with no sound lost or repeated.
  for (const int sounds : {510, 1018, 1019, 2000}) {
    int next = 100;
    for (const auto& piece : token_windows(ids(sounds), 512)) {
      assert(piece.size() <= 512 && piece.size() > 3);
      assert(piece.front() == 0 && piece[piece.size() - 2] == 10 && piece.back() == 0);
      for (size_t i = 1; i + 2 < piece.size(); ++i) assert(piece[i] == next++);
    }
    assert(next == 100 + sounds);
  }
}
