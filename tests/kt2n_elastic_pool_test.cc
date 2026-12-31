// KittenTTS 2 elastic seats (kt2n burst_streams): only pages with memory are handed out, growth adds them and sharing
// the GPU gives them back; requests start in arrival order when seats are few.
#include <cstdio>
#include <string>
#include <vector>

#include "engine/policy.h"
#include "engine/render_pages.h"
#include "kt2n/render/state.h"

#define CHECK(x)                                               \
  do {                                                         \
    if (!(x)) {                                                \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);     \
      return 1;                                                \
    }                                                          \
  } while (0)

int main() {
  kt2n::render::HostPagePool pool(kt2n::render::PoolView{nullptr, nullptr, nullptr, 8, 0}, 3);  // 3 of 8 backed
  int32_t p[3];
  CHECK(pool.pages_total() == 8 && pool.pages_free() == 3);
  CHECK(!pool.alloc(4, p) && pool.pages_free() == 3);
  CHECK(pool.alloc(3, p) && p[0] < 3 && p[1] < 3 && p[2] < 3);
  pool.release(p, 1);
  pool.extend(5);
  pool.extend(4);  // never shrinks
  CHECK(pool.pages_free() == 3);
  int32_t q[2];
  CHECK(pool.alloc(1, q) && q[0] == p[0]);  // used pages are handed out before the new ones
  CHECK(pool.alloc(2, q) && q[0] >= 3 && q[0] < 5 && q[1] >= 3 && q[1] < 5 && q[0] != q[1]);

  using Book = kt2n::engine::RenderPageBook;
  Book book(3, 0, false, true, nullptr);
  book.reserve(2);
  CHECK(book.admit_row(1, 2) == Book::Admit::kWait);
  book.grow(5);
  CHECK(book.admit_row(1, 2) == Book::Admit::kOk);

  // Giving back: not while a page past the kept ones is in use.
  CHECK(!pool.shrink(3) && pool.pages_free() == 0);
  pool.release(q, 2);
  CHECK(pool.shrink(3) && pool.pages_total() == 8 && pool.pages_free() == 0);  // pages 0..2 stay taken
  pool.release(p + 1, 2);
  CHECK(pool.pages_free() == 2 && !pool.alloc(3, p));

  namespace pol = kt2n::engine::policy;
  auto starts = [](std::vector<pol::LaneView> lanes, std::vector<bool> started, bool hold) {
    pol::hold_new_lanes(&lanes, started, hold);
    std::string s;
    for (const auto& l : lanes) s += l.has_job ? '1' : '0';
    return s;
  };
  CHECK(starts({{true}, {true}, {true}}, {true, false, false}, false) == "111");
  CHECK(starts({{true}, {true}, {true}}, {true, false, false}, true) == "100");  // a started one is about to need a row
  CHECK(starts({{false}, {true}, {true}}, {true, false, false}, false) == "011");
  CHECK(starts({{true}, {false}, {true}}, {true, false, false}, false) == "100");  // the older new one is not ready
  CHECK(starts({{true}, {true}, {true}}, {false, true, false}, true) == "010");
  return 0;
}
