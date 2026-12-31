// On a full card a graph must fail or be right, and never end the process; with memory back, the same graph must be right again.
// The memory really runs out: this process fills the card down to a few MiB, step by step, so that scratch space, a cuBLAS handle,
// a CUDA graph, a kernel's code and ggml's own buffers each run out at some step. Other work on the card disturbs it.
// usage: ggml_cuda_failure_test [CASE FREE_MIB]
#include "vc/ggml_finish.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>

// Windows hands out scratch memory that a full card does not have, and this call fails instead. Linux never does that, so the test
// stands before the driver's function: the program is searched first.
static bool refuse_access = false;
extern "C" int cuMemSetAccess(unsigned long long address, size_t size, const void* access, size_t count) {
  if (refuse_access) return 600;  // CUDA_ERROR_NOT_READY, as on Windows
  static const auto driver = reinterpret_cast<decltype(&cuMemSetAccess)>(dlsym(dlopen("libcuda.so.1", RTLD_LAZY), "cuMemSetAccess"));
  return driver(address, size, access, count);
}
#endif

namespace {

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Memory = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Values = std::vector<float>;

int problems = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) std::printf("FAIL %s\n", what.c_str());
  std::fflush(stdout);
  problems += !ok;
}

struct Case {
  const char* name;
  std::function<ggml_tensor*(ggml_context*, const std::vector<ggml_tensor*>&)> build;
  struct Input {
    int64_t width, height;
    ggml_type type = GGML_TYPE_F32;
  };
  std::vector<Input> inputs;  // filled with a fixed pattern
};

const std::vector<Case> cases{
    // a matrix product whose operands ggml converts in scratch space: 2 x 64 MiB
    {"scratch", [](auto* c, const auto& in) {
       auto* y = ggml_mul_mat(c, ggml_cast(c, in[0], GGML_TYPE_F16), in[1]);
       return ggml_mul_mat(c, ggml_cast(c, in[0], GGML_TYPE_F16), ggml_scale(c, y, 1.f / 4096));  // it has to fit in F16
     }, {{4096, 4096}, {4096, 64}}},
    // cuBLAS: its handle and workspace
    {"gemm", [](auto* c, const auto& in) { return ggml_mul_mat(c, in[0], in[1]); }, {{512, 512}, {512, 512}}},
    // many nodes: a CUDA graph takes memory for each of them
    {"nodes", [](auto* c, const auto& in) {
       auto* y = in[0];
       for (int i = 0; i < 1500; ++i) y = i % 3 ? ggml_add(c, y, in[1]) : ggml_scale(c, y, 0.5f);
       return y;
     }, {{256, 1}, {256, 1}}},
    // many kernels: the first use of each loads its code on the card
    {"kernels", [](auto* c, const auto& in) {
       auto* a = in[0];
       auto* b = in[1];
       ggml_tensor* y = ggml_norm(c, a, 1e-5f);
       y = ggml_add(c, y, ggml_soft_max(c, b));
       y = ggml_add(c, y, ggml_rms_norm(c, b, 1e-5f));
       for (auto* unary : {ggml_gelu, ggml_silu, ggml_tanh, ggml_sigmoid, ggml_relu, ggml_sqr, ggml_abs, ggml_elu}) y = ggml_add(c, y, unary(c, a));
       y = ggml_add(c, y, ggml_repeat(c, ggml_mean(c, b), y));
       y = ggml_add(c, y, ggml_concat(c, ggml_view_2d(c, a, 64, 64, a->nb[1], 0), ggml_view_2d(c, b, 64, 64, b->nb[1], 0), 0));
       return y;
     }, {{128, 64}, {128, 64}}},
    // the operations with the largest kernels
    {"attention", [](auto* c, const auto& in) {
       const auto heads = [&](ggml_tensor* t) { return ggml_reshape_3d(c, t, 64, 64, 2); };
       return ggml_flash_attn_ext(c, heads(in[0]), heads(in[1]), heads(in[1]), nullptr, 0.125f, 0, 0);
     }, {{128, 64}, {128, 64, GGML_TYPE_F16}}},
    {"quantized", [](auto* c, const auto& in) { return ggml_add(c, ggml_mul_mat(c, in[0], in[2]), ggml_mul_mat(c, in[1], in[2])); },
     {{512, 256, GGML_TYPE_Q4_0}, {512, 256, GGML_TYPE_Q8_0}, {512, 32}}},
};

struct Graph {
  Context inputs{ggml_init({1 << 16, nullptr, true}), &ggml_free}, context{ggml_init({8 << 20, nullptr, true}), &ggml_free};
  Memory input_memory{nullptr, &ggml_backend_buffer_free}, memory{nullptr, &ggml_backend_buffer_free};
  std::vector<ggml_tensor*> in;
  std::vector<std::vector<char>> data;
  ggml_tensor* out;
  ggml_cgraph* graph;

  Graph(ggml_backend_t backend, const Case& what) {
    for (const auto& input : what.inputs) in.push_back(ggml_new_tensor_2d(inputs.get(), input.type, input.width, input.height));
    for (auto* t : in) {
      Values v(ggml_nelements(t));
      for (size_t i = 0; i < v.size(); ++i) v[i] = 0.1f + float((i * 7919 + data.size() * 31) % 2001) / 5000.f;  // of one sign: sums do not cancel
      std::vector<char> bytes(ggml_nbytes(t));
      if (t->type == GGML_TYPE_F32) std::memcpy(bytes.data(), v.data(), bytes.size());
      else ggml_quantize_chunk(t->type, v.data(), bytes.data(), 0, t->ne[1], t->ne[0], nullptr);
      data.push_back(std::move(bytes));
    }
    out = what.build(context.get(), in);
    graph = ggml_new_graph_custom(context.get(), 4096, false);
    ggml_build_forward_expand(graph, out);
    input_memory.reset(ggml_backend_alloc_ctx_tensors(inputs.get(), backend));
    memory.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
  }
  bool allocated() const { return input_memory && memory; }
  void upload() const {
    for (size_t i = 0; i < in.size(); ++i) ggml_backend_tensor_set(in[i], data[i].data(), 0, ggml_nbytes(in[i]));
  }
  Values read() const {
    Values v(ggml_nelements(out));
    ggml_backend_tensor_get(out, v.data(), 0, ggml_nbytes(out));
    return v;
  }
};

bool same(const Values& a, const Values& b) {
  double error = 0, size = 0;
  for (size_t i = 0; i < a.size(); ++i) error += std::pow(double(a[i]) - b[i], 2), size += std::pow(double(b[i]), 2);
  const double relative = std::sqrt(error / size);
  if (relative <= 3e-2) return true;  // products of 16-bit numbers are 1.4 % off on an RX 7900 XTX
  std::printf("  off by %.3g of the CPU's result\n", relative);  // also when it is not a number
  return false;
}

// Memory of the card that somebody else holds.
class Ballast {
 public:
  explicit Ballast(ggml_backend_dev_t device) : device_(device) {}
  size_t available() const {
    size_t available = 0, total = 0;
    ggml_backend_dev_memory(device_, &available, &total);
    return available >> 20;
  }
  void leave(size_t mib) {
    for (size_t piece = 1024; piece >= 1; piece /= 2) {
      while (available() >= mib + piece) {
        auto* buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(device_), piece << 20);
        if (!buffer) break;
        held_.emplace_back(buffer, &ggml_backend_buffer_free);
      }
    }
  }
  void release() { held_.clear(); }

 private:
  ggml_backend_dev_t device_;
  std::vector<Memory> held_;
};

int skipped(const char* why) {
  std::puts(why);
  return std::getenv("MM_REQUIRE_CUDA") ? 1 : 77;  // 77: CTest reports a skipped test
}

}  // namespace

int main(int argc, char** argv) {
  ggml_backend_load_all();
  ggml_backend_dev_t device = nullptr;
  for (size_t i = 0; i < ggml_backend_dev_count() && !device; ++i) {
    const std::string name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_dev_get(i)));
    if (name == "CUDA" || name == "ROCm") device = ggml_backend_dev_get(i);
  }
  if (!device) return skipped("no CUDA or ROCm device");
  const Backend cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free};
  if (!cpu) return std::puts("no CPU backend"), 1;
  Ballast ballast(device);
  std::printf("%s, %zu MiB free\n", ggml_backend_dev_description(device), ballast.available());

  std::vector<size_t> steps{0, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256};
  if (argc > 2) steps = {size_t(std::atoi(argv[2]))};
  int failed_in_all = 0;
  for (const auto& what : cases) {
    if (argc > 1 && std::strcmp(argv[1], what.name)) continue;
    Values right;
    {
      const Graph on_cpu(cpu.get(), what);
      on_cpu.upload();
      ggml_backend_graph_compute(cpu.get(), on_cpu.graph);
      right = on_cpu.read();
    }
    for (const size_t mib : steps) {
      const std::string where = std::string(what.name) + " with " + std::to_string(mib) + " MiB free";
      const Backend gpu{ggml_backend_dev_init(device, nullptr), &ggml_backend_free};  // new: no scratch space, handle or CUDA graph yet
      if (!gpu) return std::puts("no GPU backend"), 1;
      const Graph graph(gpu.get(), what);
      if (!graph.allocated()) return std::puts("no room to begin with"), 1;
      const auto run = [&] {
        graph.upload();
        return ggml_backend_graph_compute(gpu.get(), graph.graph) == GGML_STATUS_SUCCESS;
      };
      ballast.leave(mib);
      const size_t left = ballast.available();
      std::string runs;
      int failed = 0;
      for (int i = 0; i < 6; ++i) {  // the second time ggml captures the graph as a CUDA graph
        const bool ran = run();
        const bool good = ran && same(graph.read(), right);
        expect(good || !ran, where + ": run " + std::to_string(i) + " says it worked and its result is wrong");
        runs += !ran ? 'x' : good ? '.' : 'W';
        failed += !ran;
      }
      ballast.release();
      const bool back = run() && same(graph.read(), right);
      expect(back, where + ": the graph after the memory came back is right");
      std::printf("%-8s %4zu MiB free: %s then %s\n", what.name, left, runs.c_str(), back ? "right" : "WRONG");
      failed_in_all += failed;
    }
  }
  // Otherwise the memory did not run out (WSL2 moves it to the host) and nothing was tested.
  if (argc < 2 && !failed_in_all && !problems) return skipped("the card's memory does not run out on this machine");

  // ggml's own buffer: the graph allocator must refuse, and refuse again, and then work.
  if (argc < 2 || !std::strcmp(argv[1], "buffer")) {
    const Backend gpu{ggml_backend_dev_init(device, nullptr), &ggml_backend_free};
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu.get())), &ggml_gallocr_free};
    const auto allocate = [&] {
      const Context context{ggml_init({1 << 20, nullptr, true}), &ggml_free};
      auto* graph = ggml_new_graph(context.get());
      ggml_build_forward_expand(graph, ggml_scale(context.get(), ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 128 << 20), 2));
      return ggml_gallocr_alloc_graph(allocator.get(), graph);
    };
    ballast.leave(64);
    expect(!allocate(), "a graph without room is refused");
    expect(!allocate(), "and refused again");
    ballast.release();
    expect(allocate(), "and gets its memory when there is room");
  }
#ifdef __linux__
  const std::string kind = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
  if (kind == "CUDA" && (argc < 2 || !std::strcmp(argv[1], "late"))) {
    const Case& what = cases.front();  // the one that takes scratch space
    const Backend gpu{ggml_backend_dev_init(device, nullptr), &ggml_backend_free};
    const Graph graph(gpu.get(), what), on_cpu(cpu.get(), what);
    on_cpu.upload();
    ggml_backend_graph_compute(cpu.get(), on_cpu.graph);
    graph.upload();
    const auto run = [&] { return ggml_backend_graph_compute(gpu.get(), graph.graph) == GGML_STATUS_SUCCESS; };
    refuse_access = true;
    expect(!run() && !run(), "memory that is handed out and then refused fails the graph");
    refuse_access = false;
    expect(run() && same(graph.read(), on_cpu.read()), "and the next one is right");
  }
#endif
  std::printf("%d problems\n", problems);
  return problems != 0;
}
