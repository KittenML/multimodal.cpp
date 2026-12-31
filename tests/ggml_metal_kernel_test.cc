// A Metal kernel that cannot be compiled, for example because Apple's compiler service has no memory, fails the graph that needs
// it and no other. The Metal framework is real; only the results of its compile calls are replaced.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

extern "C" id MTLCreateSystemDefaultDevice();

namespace {

std::atomic<bool> no_pipelines{false}, no_libraries{false};
std::atomic<int> libraries{0};  // compilations from source that were asked for
id (*real_pipeline)(id, SEL, id, id*) = nullptr;
id (*real_library)(id, SEL, id, id, id*) = nullptr;
id pipeline(id self, SEL name, id function, id* error) {
  return no_pipelines ? nullptr : real_pipeline(self, name, function, error);
}
id library(id self, SEL name, id source, id options, id* error) {
  ++libraries;
  return no_libraries ? nullptr : real_library(self, name, source, options, error);
}

template <class Function>
bool replace(id device, const char* name, Function with, Function* real) {
  Method method = class_getInstanceMethod(object_getClass(device), sel_registerName(name));
  if (!method) return false;
  *real = reinterpret_cast<Function>(method_setImplementation(method, reinterpret_cast<IMP>(with)));
  return true;
}

int problems = 0;
void expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  problems += !ok;
}

using Op = ggml_tensor* (*)(ggml_context*, ggml_tensor*);

// 700 nodes, so that ggml splits the graph into several command buffers: x + 0 + 0 + ..., with `op` in the middle.
bool run(ggml_backend_t backend, Op op, const std::array<float, 4>& in, const std::array<float, 4>& expected, bool* right) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{ggml_init({4 << 20, nullptr, true}), &ggml_free};
  auto* x = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 4);
  auto* zero = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 4);
  auto* y = x;
  for (int i = 0; i < 350; ++i) y = ggml_add(context.get(), y, zero);
  y = op(context.get(), y);
  for (int i = 0; i < 350; ++i) y = ggml_add(context.get(), y, zero);
  auto* graph = ggml_new_graph(context.get());
  ggml_build_forward_expand(graph, y);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory{
      ggml_backend_alloc_ctx_tensors(context.get(), backend), &ggml_backend_buffer_free};
  const std::array<float, 4> none{};
  ggml_backend_tensor_set(x, in.data(), 0, sizeof(in));
  ggml_backend_tensor_set(zero, none.data(), 0, sizeof(none));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
  std::array<float, 4> out{};
  ggml_backend_tensor_get(y, out.data(), 0, sizeof(out));
  *right = true;
  for (int i = 0; i < 4; ++i) *right &= std::fabs(out[i] - expected[i]) < 1e-3f;
  return true;
}

// Calls ggml_backend_metal_set_abort_callback, with which ggml sends a graph in smaller chunks and asks between them whether to
// stop (tools/ggml_metal_abort.patch). It is in the file that holds ggml's Metal code, which may be a plugin that ggml loaded by
// itself.
bool set_abort(ggml_backend_dev_t device, ggml_backend_t backend, ggml_abort_callback callback) {
  Dl_info module{};
  void* known = ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_get_features");
  void* file = known && dladdr(known, &module) ? dlopen(module.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
  void* set = dlsym(file ? file : RTLD_DEFAULT, "ggml_backend_metal_set_abort_callback");
  if (set) reinterpret_cast<void (*)(ggml_backend_t, ggml_abort_callback, void*)>(set)(backend, callback, nullptr);
  return set;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_dev_t device = nullptr;
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    auto* found = ggml_backend_dev_get(i);
    if (!std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(found)), "MTL")) device = found;
  }
  id gpu = MTLCreateSystemDefaultDevice();
  if (!device || !gpu || !replace(gpu, "newComputePipelineStateWithFunction:error:", &pipeline, &real_pipeline) ||
      !replace(gpu, "newLibraryWithSource:options:error:", &library, &real_library)) {
    std::puts("no Metal device");
    return std::getenv("MM_REQUIRE_METAL") ? 1 : 77;  // 77: CTest reports a skipped test
  }
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> metal{ggml_backend_dev_init(device, nullptr), &ggml_backend_free};
  if (!metal) return std::puts("no Metal backend"), 1;
  const std::array<float, 4> in{1, 4, 9, 16};
  bool right = false;

  // Each case has an operation of its own, because a kernel that was compiled once stays.
  std::puts("-- a pipeline cannot be built");
  no_pipelines = true;
  expect(!run(metal.get(), ggml_sqrt, in, {1, 2, 3, 4}, &right), "a graph that needs it says so");
  expect(!run(metal.get(), ggml_sqrt, in, {1, 2, 3, 4}, &right), "and says so again");
  no_pipelines = false;
  expect(run(metal.get(), ggml_sqrt, in, {1, 2, 3, 4}, &right) && right, "the next graph builds it and runs");

  std::puts("-- the same with an abort callback");
  expect(set_abort(device, metal.get(), [](void*) { return false; }), "ggml_backend_metal_set_abort_callback is there");
  no_pipelines = true;
  expect(!run(metal.get(), ggml_sqr, in, {1, 16, 81, 256}, &right), "a graph that needs it says so");
  no_pipelines = false;
  expect(run(metal.get(), ggml_sqr, in, {1, 16, 81, 256}, &right) && right, "the next graph builds it and runs");
  set_abort(device, metal.get(), nullptr);

  std::puts("-- a kernel cannot be compiled from source");
  // ROLL uses a fresh shader library and works without SIMD-group reduction on virtual Metal GPUs.
  const Op roll_one = [](ggml_context* context, ggml_tensor* input) { return ggml_roll(context, input, 1, 0, 0, 0); };
  const std::array<float, 4> rolled{16, 1, 4, 9};
  no_libraries = true;
  libraries = 0;
  expect(!run(metal.get(), roll_one, in, rolled, &right), "a graph that needs it says so");
  const int first_compilations = libraries.exchange(0);
  std::printf("   %d compilations, the last ones of every library in full\n", first_compilations);
  expect(first_compilations > 0, "it tried to compile a library from source");
  expect(!run(metal.get(), roll_one, in, rolled, &right), "and says so again");
  std::printf("   %d compilations\n", libraries.load());
  expect(libraries <= 2, "without compiling every library again");
  no_libraries = false;
  expect(run(metal.get(), roll_one, in, rolled, &right) && right, "the next graph compiles it and runs");

  // Needs tools/ggml_metal_norm_fusion.patch: the norm's output has two readers, so it must be written.
  std::puts("-- a layer norm that is read twice");
  const Op modulated = [](ggml_context* context, ggml_tensor* input) {
    auto* normed = ggml_norm(context, input, 1e-6f);
    return ggml_add(context, normed, ggml_mul(context, normed, normed));
  };
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> norm_context{
      ggml_init({ggml_tensor_overhead() * 2, nullptr, true}), &ggml_free};
  if (!norm_context) return 1;
  auto* norm_input = ggml_new_tensor_1d(norm_context.get(), GGML_TYPE_F32, 4);
  if (!ggml_backend_dev_supports_op(device, ggml_norm(norm_context.get(), norm_input, 1e-6f))) {
    std::puts("Metal backend does not support layer norm on this device");
    return problems != 0;
  }
  // n + n * n for n = (x - 7.5) / sqrt(32.25)
  expect(run(metal.get(), modulated, in, {0.1655f, -0.2365f, 0.3339f, 3.7371f}, &right) && right, "has both readers' value");
  return problems != 0;
}
