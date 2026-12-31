// The pool of Kokoro text front ends: a long text gets more time, and a helper that hangs is still noticed.
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "../../models/kokoro/frontend/g2p_helper.h"
#include "mm_test.h"

using mm_kokoro::G2PPool;

TEST(a_long_text_gets_more_time_and_a_hung_helper_is_replaced) {
  mm_kokoro::G2PHelperOptions options;
  options.argv = {MM_PYTHON, std::string(std::getenv("MM_SOURCE_DIR")) + "/tests/core/kokoro_slow_helper.py"};
  options.instances = 1;
  options.call_timeout_ms = 500;
  std::unique_ptr<G2PPool> pool;
  CHECK(G2PPool::start(options, &pool).ok());
  if (!pool) return;
  std::vector<std::string> chunks;
  CHECK(pool->phonemize(std::string(4000, 'a'), "a", &chunks).ok());  // the helper needs 2 s
  CHECK(chunks == std::vector<std::string>{"4000"});
  CHECK(!pool->phonemize("hang", "a", &chunks).ok());
  CHECK(pool->respawns() == 1);
  CHECK(pool->phonemize("after", "a", &chunks).ok());
}

int main() { return vctest::run_all(); }
