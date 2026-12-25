// Work the GPU could not do must be reported once, and the graph after it must run. The Metal framework is real; only the status
// of chosen command buffers is replaced, by the one a command buffer has after it ran out of memory. CTest runs this twice:
// with ggml's buffers shared with the CPU, as on Apple silicon, and private to the GPU, where uploads and reads are copies.
#include "vc/ggml_finish.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

extern "C" id MTLCreateSystemDefaultDevice();

namespace {

constexpr long kError = 5;  // MTLCommandBufferStatusError
// Which of the next completed command buffers have failed: bit 0 is the first one that ggml asks for its status. As in Metal,
// a command buffer that failed stays failed.
std::atomic<unsigned> failing{0};
std::atomic<int> asked{0};
void* metal_module = nullptr;  // where ggml's Metal code is loaded
long (*real_status)(id, SEL) = nullptr;
long status(id self, SEL name) {
  const long value = real_status(self, name);
  static char fine, failed;
  if (value != 4) return value;  // 4: completed
  // Only what ggml asks counts. On Apple's virtual GPU, which CI has, more command buffers than ggml's are asked for while a
  // graph runs for the first time: as many more as kernels are compiled.
  Dl_info caller{};
  if (!dladdr(__builtin_return_address(0), &caller) || caller.dli_fbase != metal_module) return value;
  if (id known = objc_getAssociatedObject(self, &fine)) return known == reinterpret_cast<id>(&failed) ? kError : value;
  ++asked;
  unsigned mask = failing.load();
  while (!failing.compare_exchange_weak(mask, mask >> 1)) {}
  objc_setAssociatedObject(self, &fine, reinterpret_cast<id>(mask & 1 ? &failed : &fine), OBJC_ASSOCIATION_ASSIGN);
  return mask & 1 ? kError : value;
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

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Memory = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

struct Sum {  // y = a + b, by `nodes` additions one after another (b, then zeros)
  Context context{ggml_init({4 << 20, nullptr, true}), &ggml_free};
  Memory memory{nullptr, &ggml_backend_buffer_free};
  ggml_tensor *a, *b, *zero, *y;
  ggml_cgraph* graph;

  explicit Sum(ggml_backend_t backend, int nodes = 1) {
    const auto row = [&] { return ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 4); };
    a = row(), b = row(), zero = row();
    y = ggml_add(context.get(), a, b);
    for (int i = 1; i < nodes; ++i) y = ggml_add(context.get(), y, zero);
    graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, y);
    memory.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
  }
  void set(float value) {
    const std::array<float, 4> left{value, value, value, value}, right{1, 2, 3, 4}, none{};
    ggml_backend_tensor_set(a, left.data(), 0, sizeof(left));
    ggml_backend_tensor_set(b, right.data(), 0, sizeof(right));
    ggml_backend_tensor_set(zero, none.data(), 0, sizeof(none));
    ggml_backend_tensor_set(y, none.data(), 0, sizeof(none));
  }
  bool right(float value) const {
    std::array<float, 4> out{};
    ggml_backend_tensor_get(y, out.data(), 0, sizeof(out));
    return is(out, value);
  }
  static bool is(const std::array<float, 4>& out, float value) {
    return out == std::array<float, 4>{value + 1, value + 2, value + 3, value + 4};
  }
};

// The file that holds ggml's Metal code. It may be a plugin that ggml loaded by itself.
Dl_info metal_file(ggml_backend_reg_t registry) {
  Dl_info module{};
  void* known = ggml_backend_reg_get_proc_address(registry, "ggml_backend_get_features");
  if (!known || !dladdr(known, &module)) return {};
  return module;
}

// A function of it that its registry does not offer.
void* metal_function(ggml_backend_reg_t registry, const char* name) {
  const Dl_info module = metal_file(registry);
  if (!module.dli_fname) return nullptr;
  void* library = dlopen(module.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
  return dlsym(library ? library : RTLD_DEFAULT, name);
}

int skipped(const char* why) {
  std::puts(why);
  return std::getenv("MM_REQUIRE_METAL") ? 1 : 77;  // 77: CTest reports a skipped test
}

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_dev_t device = nullptr;
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    auto* found = ggml_backend_dev_get(i);
    if (!std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(found)), "MTL")) device = found;
  }
  if (!device || !replace_status()) return skipped("no Metal device");
  metal_module = metal_file(ggml_backend_dev_backend_reg(device)).dli_fbase;
  expect(metal_module, "ggml's Metal code is found");
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> metal{ggml_backend_dev_init(device, nullptr), &ggml_backend_free};
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu{
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free};
  if (!metal || !cpu) return std::puts("no Metal or CPU backend"), 1;
  const auto compute = [&](const Sum& sum) { return ggml_backend_graph_compute(metal.get(), sum.graph) == GGML_STATUS_SUCCESS; };

  Sum sum(metal.get());
  sum.set(1);
  expect(compute(sum) && sum.right(1), "a graph runs");
  failing = 1;
  expect(!compute(sum), "a graph that failed on the GPU says so");
  sum.set(2);
  expect(compute(sum) && sum.right(2), "the next graph runs");
  for (int i = 0; i < 3; ++i) {
    failing = 1;
    expect(!compute(sum), "each failed graph says so");
  }
  sum.set(3);
  expect(compute(sum) && sum.right(3), "and the one after them runs");

  // A graph in several command buffers, where the first, one in the middle, the last, or several fail. ggml splits a graph in
  // two ways: chunks of 256 nodes, and one part per encoding thread, which older versions always do and this one does when
  // there is an abort callback.
  const auto set_abort = reinterpret_cast<void (*)(ggml_backend_t, ggml_abort_callback, void*)>(
      metal_function(ggml_backend_dev_backend_reg(device), "ggml_backend_metal_set_abort_callback"));
  expect(set_abort, "ggml_backend_metal_set_abort_callback is there");
  for (const bool parts : {false, true}) {
    if (parts && !set_abort) break;
    if (parts) set_abort(metal.get(), [](void*) { return false; }, nullptr);
    std::printf("-- %s\n", parts ? "one command buffer per encoding thread" : "chunks of 256 nodes");
    Sum large(metal.get(), 700);
    large.set(1);
    asked = 0;
    const bool ran = compute(large);
    const int buffers = asked;
    expect(ran && large.right(1), "a large graph runs");
    expect(buffers >= (parts ? 2 : 3), "in several command buffers");
    for (const unsigned mask : {1u, 1u << (buffers / 2), 1u << (buffers - 1), (1u << buffers) - 1}) {
      std::printf("-- failing command buffers: mask %u of %d\n", mask, buffers);
      large.set(2);
      failing = mask;
      expect(!compute(large), "a large graph with failed command buffers says so");
      expect(failing == 0, "ggml looked at every command buffer");
      failing = 0;
      large.set(3);
      expect(compute(large) && large.right(3), "and runs the next time");
    }
    if (parts) set_abort(metal.get(), nullptr, nullptr);
  }

  // Submitted without waiting: whoever waits asks with ggml_finish.
  failing = 1;
  expect(ggml_backend_graph_compute_async(metal.get(), sum.graph) == GGML_STATUS_SUCCESS, "a graph is submitted");
  expect(!vc::ggml_finish(metal.get()), "ggml_finish reports that it failed");
  expect(vc::ggml_finish(metal.get()), "once");
  sum.set(4);
  expect(ggml_backend_graph_compute_async(metal.get(), sum.graph) == GGML_STATUS_SUCCESS && vc::ggml_finish(metal.get()) &&
         sum.right(4), "the next submitted graph runs");
  // Nobody asked: the next graph, which may read what was never written, is refused, and only that one.
  failing = 1;
  ggml_backend_graph_compute_async(metal.get(), sum.graph);
  ggml_backend_synchronize(metal.get());
  expect(!compute(sum), "a graph after an unreported failure is refused");
  sum.set(5);
  expect(compute(sum) && sum.right(5), "and the one after it runs");

  // A result copied by the GPU after its graph.
  std::array<float, 4> copy{};
  const auto read_async = [&] {
    ggml_backend_tensor_get_async(metal.get(), sum.y, copy.data(), 0, sizeof(copy));
    return vc::ggml_finish(metal.get());
  };
  failing = 1;
  expect(!read_async(), "ggml_finish reports a failed copy");
  expect(read_async() && Sum::is(copy, 5), "and the next one arrives");

  // Uploads and reads of private buffers are GPU copies too, of functions that return nothing.
  if (std::getenv("GGML_METAL_SHARED_BUFFERS_DISABLE")) {
    const std::array<float, 4> bytes{};
    failing = 1;
    ggml_backend_tensor_set(sum.a, bytes.data(), 0, sizeof(bytes));
    expect(!vc::ggml_finish(metal.get()), "ggml_finish reports a failed upload");
    failing = 1;
    ggml_backend_tensor_set(sum.a, bytes.data(), 0, sizeof(bytes));
    expect(!compute(sum), "a graph after an unreported failed upload is refused");
    sum.set(6);
    expect(compute(sum), "and the one after it runs");
    failing = 1;
    sum.right(6);
    expect(!vc::ggml_finish(metal.get()), "ggml_finish reports a failed read");
    failing = 1;
    ggml_backend_buffer_clear(sum.memory.get(), 0);
    expect(!vc::ggml_finish(metal.get()), "ggml_finish reports a failed clear");
    failing = 1;
    ggml_backend_tensor_memset(sum.a, 0, 0, sizeof(bytes));
    expect(!vc::ggml_finish(metal.get()), "ggml_finish reports a failed fill");
    failing = 1;
    ggml_backend_tensor_copy(sum.b, sum.a);
    expect(!vc::ggml_finish(metal.get()), "ggml_finish reports a failed copy between buffers");
    expect(vc::ggml_finish(metal.get()), "and nothing is left to report");
  }

  // Through a scheduler, as most speech models compute.
  std::array<ggml_backend_t, 2> backends{metal.get(), cpu.get()};
  const std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{
      ggml_backend_sched_new(backends.data(), nullptr, 2, 64, false, true), &ggml_backend_sched_free};
  const auto run = [&] {
    ggml_backend_sched_reset(scheduler.get());
    return ggml_backend_sched_graph_compute(scheduler.get(), sum.graph) == GGML_STATUS_SUCCESS;
  };
  sum.set(6);
  expect(run() && sum.right(6), "a scheduled graph runs");
  failing = 1;
  expect(!run(), "a scheduled graph that failed on the GPU says so");
  sum.set(7);
  expect(run() && sum.right(7), "the next scheduled graph runs");

  // A GPU part, then a CPU part that reads what the GPU did not write.
  const auto split = [&](float value, bool fail = false) {
    sum.set(value);
    const Context context{ggml_init({1 << 20, nullptr, true}), &ggml_free};
    auto* first = ggml_add(context.get(), sum.a, sum.b);
    auto* second = ggml_scale(context.get(), first, 2);
    auto* graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, second);
    ggml_backend_sched_reset(scheduler.get());
    ggml_backend_sched_set_tensor_backend(scheduler.get(), first, metal.get());
    ggml_backend_sched_set_tensor_backend(scheduler.get(), second, cpu.get());
    if (!ggml_backend_sched_alloc_graph(scheduler.get(), graph)) return std::vector<float>{};
    failing = fail;
    const bool ok = ggml_backend_sched_graph_compute(scheduler.get(), graph) == GGML_STATUS_SUCCESS;
    std::vector<float> out(ok ? 4 : 0);
    if (ok) ggml_backend_tensor_get(second, out.data(), 0, 4 * sizeof(float));
    return out;
  };
  expect(split(8) == std::vector<float>{18, 20, 22, 24} && ggml_backend_sched_get_n_splits(scheduler.get()) == 2,
         "a graph split over the GPU and the CPU runs");
  expect(split(8, true).empty(), "and says so when its GPU part failed");
  expect(split(9) == std::vector<float>{20, 22, 24, 26}, "and runs the next time");
  return problems != 0;
}
