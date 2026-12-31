// Chatterbox Turbo on NVIDIA: the FFT plans of the watermark have to be ready when they are handed out. cuFFT copies
// their tables on the default stream, and the watermark's own stream does not wait for that. Skips without a card.
#include <chrono>
#include <cstdio>
#include <ctime>
#include <thread>

#include "common.h"
#include "perth.h"

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("SKIP: no NVIDIA card\n");
    return 77;
  }
  turbo::Gpu g;
  g.init();
  // The copies of a plan are late on a busy card. Here they are late every time: they queue behind this.
  const cudaHostFn_t slow = [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); };
  int early = 0;
  for (int i = 0; i < 8; ++i) {
    int forward = 0, inverse = 0;
    TB_CUDA(cudaLaunchHostFunc(nullptr, slow, nullptr));
    turbo::fft_plans(2048, g.st, &forward, &inverse);
    if (cudaStreamQuery(nullptr) != cudaSuccess) ++early;
  }
  if (early) {
    std::printf("FAIL: %d of 8 times the plans were handed out before their tables were on the card\n", early);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
