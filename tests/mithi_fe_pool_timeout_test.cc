// The Mithi front-end pool (models/mithi/hip/fe_pool.cc) lets a long text take 1 ms more for each byte of text.
// The helper here answers after 1.2 s, and the call limit is 0.5 s: a 2000-byte text (limit 2.5 s) must get the answer,
// and before the fix it timed out (MM_ERR_INTERNAL).
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "fe_pool.h"

int main() {
  const char* root = std::getenv("MM_SOURCE_DIR");
  if (!root) {
    std::fprintf(stderr, "MM_SOURCE_DIR is not set\n");
    return 1;
  }
  mithi_hip::FEOptions opt;
  opt.argv = {"python3", std::string(root) + "/tests/mithi_fe_slow_helper.py"};
  opt.instances = 1;
  opt.call_timeout_ms = 500;
  std::unique_ptr<mithi_hip::FEPool> pool;
  vc::Status s = mithi_hip::FEPool::start(opt, &pool);
  if (!s.ok()) {
    std::fprintf(stderr, "start failed: %s\n", s.message.c_str());
    return 1;
  }
  std::vector<mithi_hip::Piece> out;
  s = pool->pieces(std::string(2000, 'a'), "en", &out);
  // the helper's own error reply (MM_ERR_INVALID_INPUT) shows that the answer arrived in time
  if (s.code != MM_ERR_INVALID_INPUT) {
    std::fprintf(stderr, "long text timed out: code %d, %s\n", (int)s.code, s.message.c_str());
    return 1;
  }
  std::printf("ok: long text answered within its limit\n");
  return 0;
}
