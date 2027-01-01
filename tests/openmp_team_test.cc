// release_openmp_team() ends the calling thread's OpenMP team, so that it no longer counts against the CPUs while
// another thread computes, and the thread can start a team again.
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

void compute() {
  volatile int ran = 0;  // the compiler removes a region with nothing to do
#pragma omp parallel num_threads(4)
  ran = 1;
  (void)ran;
}

}  // namespace

int main() {
  const int before = threads_now();
  for (int round = 0; round < 2; ++round) {
    compute();
    if (threads_now() != before + 3) {
      std::printf("FAIL: %d threads with a team, %d without\n", threads_now(), before);
      return 1;
    }
    vc::platform::release_openmp_team();
    if (!comes_down_to(before)) {
      std::printf("FAIL: %d threads after the release, %d before the team\n", threads_now(), before);
      return 1;
    }
  }
  std::printf("PASS\n");
  return 0;
}
