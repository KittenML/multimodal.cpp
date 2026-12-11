// A tiny test runner for the core tests (no third-party dependency, so CPU CI and cross builds stay trivial).
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace vctest {

struct Case {
  const char* name;
  std::function<void()> fn;
};
inline std::vector<Case>& cases() {
  static std::vector<Case> c;
  return c;
}
inline int& failures() {
  static int f = 0;
  return f;
}
struct Reg {
  Reg(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); }
};
inline int run_all() {
  for (auto& c : cases()) {
    const int before = failures();
    const auto t0 = std::chrono::steady_clock::now();
    c.fn();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[%s] %s (%.0f ms)\n", failures() == before ? " OK " : "FAIL", c.name, ms);
  }
  std::printf("%zu cases, %d failed checks\n", cases().size(), failures());
  return failures() ? 1 : 0;
}

}  // namespace vctest

#define MM_CAT2(a, b) a##b
#define MM_CAT(a, b) MM_CAT2(a, b)
#define TEST(name)                                                    \
  static void name();                                                 \
  static vctest::Reg MM_CAT(reg_, name)(#name, name);                 \
  static void name()
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::printf("  %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond);         \
      ++vctest::failures();                                                           \
    }                                                                                 \
  } while (0)
#define CHECK_EQ(a, b)                                                                                     \
  do {                                                                                                     \
    const auto _va = (a);                                                                                  \
    const auto _vb = (b);                                                                                  \
    if (!(_va == _vb)) {                                                                                   \
      std::printf("  %s:%d: CHECK_EQ(%s, %s) failed: %s vs %s\n", __FILE__, __LINE__, #a, #b,             \
                  std::to_string(_va).c_str(), std::to_string(_vb).c_str());                               \
      ++vctest::failures();                                                                                \
    }                                                                                                      \
  } while (0)
#define TEST_MAIN \
  int main() { return vctest::run_all(); }
