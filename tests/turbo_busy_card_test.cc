// Chatterbox Turbo on NVIDIA has to load right while another program keeps the card busy, and invalid numbers must not
// become a sound. usage: turbo_busy_card_test MODEL.gguf (or MM_TURBO_GGUF). Skips without a model or a card.
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <vector>

#include "common.h"
#include "pack.h"
#include "s3gen.h"

namespace {

constexpr int kLoads = 20;

// The other program: matrix products of a few milliseconds, one after the other.
[[noreturn]] void keep_busy(int start) {
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  char go;
  if (read(start, &go, 1) != 1) _exit(0);
  turbo::Gpu g;
  g.init();
  const int n = 4096;
  const float one = 1.f, zero = 0.f;
  float* m = nullptr;
  TB_CUDA(cudaMalloc(&m, (size_t)n * n * 4 * 2));
  TB_CUDA(cudaMemsetAsync(m, 0, (size_t)n * n * 4 * 2, g.st));
  while (true) {
    TB_CUBLAS(cublasSgemm(g.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, m, n, m, n, &zero, m + (size_t)n * n, n));
    g.sync();
  }
}

std::vector<float> spectrogram(const turbo::Pack& pack) {
  turbo::S3Gen flow(pack, 2, 1);  // a new load of the stage, then one sound
  turbo::RenderJob job;
  for (int i = 0; i < 100; ++i) job.tokens.push_back(i * 61 % 6561);
  job.seed = 7;
  std::vector<turbo::RenderJob*> jobs{&job};
  flow.flow(jobs);
  return job.mel;
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : std::getenv("MM_TURBO_GGUF");
  if (!model || !*model) {
    std::printf("SKIP: no model (MM_TURBO_GGUF)\n");
    return 77;
  }
  int start[2];
  if (pipe(start) != 0) return 1;
  const pid_t other = fork();  // before this process uses CUDA
  if (other < 0) return 1;
  if (other == 0) {
    close(start[1]);
    keep_busy(start[0]);
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("SKIP: no NVIDIA card\n");
    return 77;
  }
  const turbo::Pack pack(model);
  int problems = 0;

  turbo::S3Gen vocoder(pack, 1, 2);
  turbo::RenderJob invalid;
  invalid.mel.assign(80 * 50, std::numeric_limits<float>::quiet_NaN());
  vocoder.vocode(invalid);
  if (std::all_of(invalid.wav.begin(), invalid.wav.end(), [](float v) { return std::isfinite(v); })) {
    std::printf("FAIL: the vocoder made a sound from invalid numbers\n");
    ++problems;
  }

  const std::vector<float> quiet = spectrogram(pack);
  if (write(start[1], "g", 1) != 1) return 1;
  sleep(2);  // until the other program computes
  int wrong = 0;
  for (int i = 0; i < kLoads; ++i) wrong += spectrogram(pack) != quiet;
  if (wrong) {
    std::printf("FAIL: %d of %d loads beside a busy program make another sound than one on a quiet card\n", wrong,
                kLoads);
    ++problems;
  }
  if (waitpid(other, nullptr, WNOHANG) != 0) {
    std::printf("FAIL: the other program ended, so nothing kept the card busy\n");
    ++problems;
  }
  kill(other, SIGKILL);
  waitpid(other, nullptr, 0);
  if (!problems) std::printf("ok: %d loads\n", kLoads);
  return problems != 0;
}
