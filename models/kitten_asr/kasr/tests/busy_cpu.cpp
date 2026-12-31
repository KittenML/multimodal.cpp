// Threads that wait for each other leave the CPU to the thread they wait for (ggml_keep_looking in llama.cpp.patch).
// Two threads share one CPU. A thread that only looks keeps that CPU until the system takes it away, once at nearly every
// barrier; a thread that sleeps gives it back itself. So the test counts who ended each turn and does not measure time.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#endif

namespace {

// Adds 1 to a small tensor `steps` times, with a barrier after each step. True if the sum is right.
bool compute(ggml_threadpool * pool, int threads, int steps) {
    ggml_context * ctx = ggml_init({size_t(8) << 20, nullptr, false});
    ggml_tensor * one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_set_f32(one, 1.0f);
    ggml_tensor * sum = one;
    for (int i = 0; i < steps; ++i) sum = ggml_add(ctx, sum, one);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, size_t(steps) + 8, false);
    ggml_build_forward_expand(graph, sum);
    ggml_cplan plan = ggml_graph_plan(graph, threads, pool);
    std::vector<uint8_t> work(plan.work_size + 1);
    plan.work_data = work.data();
    bool ok = ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS;
    for (int i = 0; i < 64; ++i) ok = ok && ggml_get_data_f32(sum)[i] == float(steps + 1);
    ggml_free(ctx);
    return ok;
}

ggml_threadpool * new_pool(int threads) {
    ggml_threadpool_params params = ggml_threadpool_params_default(threads);
    return ggml_threadpool_new(&params);
}

}  // namespace

int main() {
    // More threads than CPUs, and graphs that use only some of them: every wait must end, with the right sum.
    const int many = 2 * int(std::thread::hardware_concurrency()) + 1;
    ggml_threadpool * pool = new_pool(many);
    for (int round = 0; round < 20; ++round) {
        for (int threads : {many, 2, 1, many / 2 + 1}) {
            if (!compute(pool, threads, 50)) { std::puts("FAIL: wrong sum"); return 1; }
        }
    }
    ggml_threadpool_free(pool);

#if defined(__linux__)
    cpu_set_t all, first;
    CPU_ZERO(&first);
    if (sched_getaffinity(0, sizeof(all), &all) != 0) { std::perror("sched_getaffinity"); return 1; }
    for (int cpu = 0; cpu < CPU_SETSIZE && CPU_COUNT(&first) == 0; ++cpu) if (CPU_ISSET(cpu, &all)) CPU_SET(cpu, &first);
    if (sched_setaffinity(0, sizeof(first), &first) != 0) { std::perror("sched_setaffinity"); return 1; }
    pool = new_pool(2);
    rusage before, after;
    const int steps = 300;
    getrusage(RUSAGE_SELF, &before);
    if (!compute(pool, 2, steps)) { std::puts("FAIL: wrong sum"); return 1; }
    getrusage(RUSAGE_SELF, &after);
    ggml_threadpool_free(pool);
    const long given = after.ru_nvcsw - before.ru_nvcsw, taken = after.ru_nivcsw - before.ru_nivcsw;
    std::printf("%d barriers on one CPU: %ld turns given back, %ld taken away\n", steps, given, taken);
    if (given < steps / 2) { std::puts("FAIL: a waiting thread keeps the CPU of the thread it waits for"); return 1; }
#endif
    std::puts("OK");
}
