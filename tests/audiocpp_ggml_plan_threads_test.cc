#include <ggml-backend.h>
#include <ggml.h>

#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {

using WorkerIds = std::array<long, 2>;

void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(EXIT_FAILURE);
  }
}

void record_worker(ggml_tensor*, int worker, int, void* data) {
  (*static_cast<WorkerIds*>(data))[worker] = syscall(SYS_gettid);
}

}  // namespace

int main() {
  ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  require(backend != nullptr, "could not initialize the CPU backend");
  const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
      ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
  require(set_threads != nullptr, "could not set the number of CPU workers");
  set_threads(backend, 2);

  WorkerIds workers{};
  ggml_context* context = ggml_init({ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false), nullptr, true});
  require(context != nullptr, "could not allocate the graph context");
  ggml_cgraph* graph = ggml_new_graph_custom(context, 1, false);
  ggml_build_forward_expand(
      graph, ggml_custom_4d(context, GGML_TYPE_I8, 1, 1, 1, 1, nullptr, 0, record_worker, 2, &workers));
  ggml_backend_graph_plan_t plan = ggml_backend_graph_plan_create(backend, graph);
  require(plan != nullptr, "could not allocate a graph plan");

  require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "direct graph failed");
  const WorkerIds direct = workers;
  require(direct[0] > 0 && direct[1] > 0 && direct[0] != direct[1], "the direct graph did not use two workers");
  // The backend packs a 16-bit graph generation above the active worker count.
  // Keep the same workers across its high-bit transition, wrap and next graph.
  constexpr unsigned planned_runs = (1U << 16) + 1;
  for (unsigned run = 0; run < planned_runs; ++run) {
    workers = {};
    require(ggml_backend_graph_plan_compute(backend, plan) == GGML_STATUS_SUCCESS, "planned graph failed");
    require(workers == direct, "a planned graph does not run on the kept threads");
  }

  ggml_backend_graph_plan_free(backend, plan);
  ggml_free(context);
  ggml_backend_free(backend);
}
