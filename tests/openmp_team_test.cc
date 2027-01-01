// release_openmp_team() ends the calling thread's OpenMP team, so that it no longer counts against the CPUs while
// another thread computes, and the thread can start a team again.
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <thread>

#include "vc/platform/openmp_team.h"

namespace {

int threads_now() {
  int count = 0;
  for ([[maybe_unused]] const auto& task : std::filesystem::directory_iterator("/proc/self/task")) ++count;
  return count;
}

// The kernel may list an ended thread for a moment after libgomp has let it go.
bool comes_down_to(int count) {
  for (int i = 0; i < 200; ++i) {
    if (threads_now() <= count) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Not a local of compute(): libgomp is not built with ThreadSanitizer, which then cannot see a region's data handed over.
std::atomic<int> ran{0};

void compute() {
#pragma omp parallel num_threads(4)
  ran.fetch_add(1);
}

}  // namespace

int main() {
  for (int round = 1; round <= 2; ++round) {
    compute();
    // Counted against the team's own threads: a sanitizer adds a thread of its own when the first one starts.
    const int with_team = threads_now();
    if (ran.load() != 4 * round || with_team < 4) {
      std::printf("FAIL: %d runs and %d threads after round %d\n", ran.load(), with_team, round);
      return 1;
    }
    vc::platform::release_openmp_team();
    if (!comes_down_to(with_team - 3)) {
      std::printf("FAIL: %d threads after the release, %d with the team\n", threads_now(), with_team);
      return 1;
    }
  }
  std::printf("PASS\n");
  return 0;
}
