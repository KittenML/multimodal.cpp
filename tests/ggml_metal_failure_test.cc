// A graph the GPU could not run must fail, and the graph after it must run. The Metal framework is real; only the status of
// chosen command buffers is replaced, by the one a command buffer has after it ran out of memory.
#include "vc/ggml_finish.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>

extern "C" id MTLCreateSystemDefaultDevice();

namespace {

constexpr long kError = 5;  // MTLCommandBufferStatusError
std::atomic<int> failures{0};  // how many of the next command buffers asked for their status have failed
long (*real_status)(id, SEL) = nullptr;
long status(id self, SEL name) {
  const long value = real_status(self, name);
  return value == 4 && failures.load() > 0 && failures.fetch_sub(1) > 0 ? kError : value;  // 4: completed
}

id call(id object, const char* name) { return reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(object, sel_registerName(name)); }

bool replace_status() {
  id device = MTLCreateSystemDefaultDevice();
  id queue = device ? call(device, "newCommandQueue") : nullptr;
  id buffer = queue ? call(queue, "commandBuffer") : nullptr;
  Method method = buffer ? class_getInstanceMethod(object_getClass(buffer), sel_registerName("status")) : nullptr;
  if (!method) return false;
  real_status = reinterpret_cast<long (*)(id, SEL)>(method_setImplementation(method, reinterpret_cast<IMP>(status)));
  return true;
}

int problems = 0;
void expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  problems += !ok;
}

struct Sum {  // y = a + b on one backend, or through a scheduler
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{ggml_init({1 << 20, nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory{nullptr, &ggml_backend_buffer_free};
  ggml_backend_t backend;
  ggml_tensor *a, *b, *y;
  ggml_cgraph* graph;

  explicit Sum(ggml_backend_t device) : backend(device) {
    a = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 4);
    b = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 4);
    y = ggml_add(context.get(), a, b);
    graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, y);
    memory.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
  }
  void set(float value) {
    const std::array<float, 4> left{value, value, value, value}, right{1, 2, 3, 4}, none{};
    ggml_backend_tensor_set(a, left.data(), 0, sizeof(left));
    ggml_backend_tensor_set(b, right.data(), 0, sizeof(right));
    ggml_backend_tensor_set(y, none.data(), 0, sizeof(none));
  }
  bool right(float value) const {
    std::array<float, 4> out{};
    ggml_backend_tensor_get(y, out.data(), 0, sizeof(out));
    return out == std::array<float, 4>{value + 1, value + 2, value + 3, value + 4};
  }
};

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_dev_t device = nullptr;
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    auto* found = ggml_backend_dev_get(i);
    if (!std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(found)), "MTL")) device = found;
  }
  if (!device || !replace_status()) return std::puts("no Metal device"), 77;
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> metal{ggml_backend_dev_init(device, nullptr), &ggml_backend_free};
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu{
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free};
  if (!metal || !cpu) return std::puts("no Metal or CPU backend"), 1;

  Sum sum(metal.get());
  sum.set(1);
  expect(ggml_backend_graph_compute(metal.get(), sum.graph) == GGML_STATUS_SUCCESS && sum.right(1), "a graph runs");
  failures = 1;
  expect(ggml_backend_graph_compute(metal.get(), sum.graph) != GGML_STATUS_SUCCESS, "a graph that failed on the GPU says so");
  sum.set(2);
  expect(ggml_backend_graph_compute(metal.get(), sum.graph) == GGML_STATUS_SUCCESS && sum.right(2), "the next graph runs");

  // Several failures in a row, as when every command buffer of a large graph runs out of memory.
  for (int i = 0; i < 3; ++i) {
    failures = 1;
    expect(ggml_backend_graph_compute(metal.get(), sum.graph) != GGML_STATUS_SUCCESS, "each failed graph says so");
  }
  sum.set(3);
  expect(ggml_backend_graph_compute(metal.get(), sum.graph) == GGML_STATUS_SUCCESS && sum.right(3), "and the one after them runs");

  // Submitted without waiting: whoever waits asks with ggml_finish.
  failures = 1;
  expect(ggml_backend_graph_compute_async(metal.get(), sum.graph) == GGML_STATUS_SUCCESS, "a graph is submitted");
  expect(!vc::ggml_finish(metal.get()), "ggml_finish reports that it failed");
  expect(vc::ggml_finish(metal.get()), "once");
  sum.set(4);
  expect(ggml_backend_graph_compute_async(metal.get(), sum.graph) == GGML_STATUS_SUCCESS && vc::ggml_finish(metal.get()) &&
         sum.right(4), "the next submitted graph runs");
  // Nobody asked: the next graph, which may read what was never written, is refused, and only that one.
  failures = 1;
  ggml_backend_graph_compute_async(metal.get(), sum.graph);
  ggml_backend_synchronize(metal.get());
  expect(ggml_backend_graph_compute(metal.get(), sum.graph) != GGML_STATUS_SUCCESS, "a graph after an unreported failure is refused");
  sum.set(5);
  expect(ggml_backend_graph_compute(metal.get(), sum.graph) == GGML_STATUS_SUCCESS && sum.right(5), "and the one after it runs");

  // Through a scheduler, as most speech models compute.
  std::array<ggml_backend_t, 2> backends{metal.get(), cpu.get()};
  const std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{
      ggml_backend_sched_new(backends.data(), nullptr, 2, 64, false, true), &ggml_backend_sched_free};
  const auto run = [&] {
    ggml_backend_sched_reset(scheduler.get());
    return ggml_backend_sched_graph_compute(scheduler.get(), sum.graph);
  };
  sum.set(6);
  expect(run() == GGML_STATUS_SUCCESS && sum.right(6), "a scheduled graph runs");
  failures = 1;
  expect(run() != GGML_STATUS_SUCCESS, "a scheduled graph that failed on the GPU says so");
  sum.set(7);
  expect(run() == GGML_STATUS_SUCCESS && sum.right(7), "the next scheduled graph runs");
  return problems != 0;
}
