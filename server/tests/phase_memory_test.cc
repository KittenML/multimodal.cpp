// A phase that finds no memory must end with an answer, not wait for its own thread: it asks for the memory of the thread
// that works ahead, and that takes the lock the phase already runs under. A hang fails by the test's time limit.
#include "phase_memory.h"

#include <cstdio>
#include <thread>

int main() {
  ggml_backend_load_all();
  ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!backend) return std::puts("FAIL: no CPU backend"), 1;
  ggml_context* context = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
  ggml_new_tensor_1d(context, GGML_TYPE_I8, int64_t(1) << 60);
  {
    vc::media::Turn turn;
    vc::media::PhaseMemory memory(backend);
    int asked = 0;
    memory.give_back = [&] {
      const auto lock = turn.own();
      ++asked;
      return true;
    };
    std::atomic<bool> started{false};
    std::thread ahead([&] {
      const auto lock = turn.ahead();
      started = true;
      while (!turn.wanted()) std::this_thread::yield();
    });
    while (!started) std::this_thread::yield();
    {
      const auto lock = turn.own();  // the thread ahead gives way
      if (!memory.prepare(context, {}) || asked != 1) return std::puts("FAIL: 1 EiB was found, or nobody was asked"), 1;
    }
    ahead.join();
    if (turn.busy()) return std::puts("FAIL: the lock is still held"), 1;
  }
  ggml_free(context);
  ggml_backend_free(backend);
  std::puts("PASS");
}
