// parallel_load runs every job once, keeps per-thread state apart, and hands the first exception to the caller.
#include "parallel_load.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  bool ok = true;
  const auto check = [&](bool passed, const char* what) {
    std::printf("%s %s\n", passed ? "PASS" : "FAIL", what);
    ok &= passed;
  };
  for (const size_t workers : {1, 8}) {
    std::vector<int> runs(1000);
    std::atomic<int> made{0};
    vc::media::parallel_load(runs.size(), workers, [&] {
      ++made;
      return [&, scratch = std::vector<size_t>()](size_t i) mutable {
        scratch.assign(16, i);
        runs[std::accumulate(scratch.begin(), scratch.end(), size_t(0)) / 16] += 1;
      };
    });
    check(std::all_of(runs.begin(), runs.end(), [](int count) { return count == 1; }), "every job runs once");
    check(made >= 1 && size_t(made) <= workers, "one job function per thread");
    std::atomic<size_t> done{0};
    std::string message;
    try {
      vc::media::parallel_load(100000, workers, [&] {
        return [&](size_t i) {
          if (i == 10) throw std::runtime_error("job 10");
          ++done;
        };
      });
    } catch (const std::runtime_error& error) {
      message = error.what();
    }
    check(message == "job 10" && done < 99999, "an exception stops the rest and reaches the caller");
  }
  vc::media::parallel_load(0, 8, [] { return [](size_t) {}; });
  check(true, "no jobs");
  return ok ? 0 : 1;
}
