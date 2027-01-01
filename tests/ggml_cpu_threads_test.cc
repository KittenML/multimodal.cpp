// The CPU threads of the shared ggml with tools/ggml_cpu_barrier_sleep.patch: they stay from one graph to the next
// (models/media/cpu_core_binding.h binds them once), and graphs still finish soon when there are more threads than CPUs,
// in this process or because other programs are busy. A thread that only spins holds the CPU that the thread it waits
// for needs, and each operation of a graph then takes milliseconds. Other processes count too: each shows how many
// threads it computes with by a lock of that length on /dev/null, which the system drops when the process ends.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr int kValues = 1024, kAdds = 30, kGraphs = 100;

void fail(const char* what) {
  std::fprintf(stderr, "failed: %s\n", what);
  std::exit(1);
}

template <class F>
F proc(ggml_backend_t backend, const char* name) {
  const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  return reinterpret_cast<F>(ggml_backend_reg_get_proc_address(reg, name));
}

bool keeps_threads(ggml_backend_t backend) {
  const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  const auto features = proc<ggml_backend_get_features_t>(backend, "ggml_backend_get_features");
  for (auto* feature = features ? features(reg) : nullptr; feature && feature->name; ++feature)
    if (std::string_view(feature->name) == "KEPT_THREADS") return true;
  return false;
}

ggml_backend_t cpu_backend(int threads) {
  ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!backend) fail("no CPU backend");
  proc<ggml_backend_set_n_threads_t>(backend, "ggml_backend_set_n_threads")(backend, threads);
  return backend;
}

// A graph of many small operations, so most of its time is the threads waiting for each other.
void compute_sums(int threads) {
  ggml_backend_t backend = cpu_backend(threads);
  ggml_context* context = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  ggml_tensor* x = ggml_new_tensor_1d(context, GGML_TYPE_F32, kValues);
  ggml_tensor* sum = x;
  for (int i = 0; i < kAdds; ++i) sum = ggml_add(context, sum, x);
  ggml_cgraph* graph = ggml_new_graph(context);
  ggml_build_forward_expand(graph, sum);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
  if (!buffer) fail("no memory");
  const std::vector<float> ones(kValues, 1.0f);
  std::vector<float> result(kValues);
  ggml_backend_tensor_set(x, ones.data(), 0, ggml_nbytes(x));
  for (int i = 0; i < kGraphs; ++i)
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) fail("compute");
  ggml_backend_tensor_get(sum, result.data(), 0, ggml_nbytes(sum));
  for (float value : result)
    if (value != kAdds + 1) fail("wrong sum");
  ggml_backend_buffer_free(buffer);
  ggml_free(context);
  ggml_backend_free(backend);
}

double seconds(int hosts, int threads) {
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::thread> running;
  for (int i = 0; i < hosts; ++i) running.emplace_back(compute_sums, threads);
  for (auto& host : running) host.join();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void record(ggml_tensor*, int thread, int, void* data) { static_cast<long*>(data)[thread] = syscall(SYS_gettid); }

// The threads that compute a graph, given to the backend at once or as a plan (audio.cpp computes decoder steps so).
std::vector<long> thread_ids(ggml_backend_t backend, bool planned = false) {
  std::vector<long> ids(4);
  ggml_context* context = ggml_init({ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false), nullptr, true});
  ggml_cgraph* graph = ggml_new_graph_custom(context, 1, false);
  ggml_build_forward_expand(graph, ggml_custom_4d(context, GGML_TYPE_I8, 1, 1, 1, 1, nullptr, 0, record,
                                                  GGML_N_TASKS_MAX, ids.data()));
  ggml_backend_graph_plan_t plan = planned ? ggml_backend_graph_plan_create(backend, graph) : nullptr;
  if (planned && !plan) fail("create graph plan");
  if ((plan ? ggml_backend_graph_plan_compute(backend, plan) : ggml_backend_graph_compute(backend, graph)) !=
      GGML_STATUS_SUCCESS)
    fail("compute");
  if (plan) ggml_backend_graph_plan_free(backend, plan);
  ggml_free(context);
  return ids;
}

// The length of the lock that stands in the way of a write lock on [start, start + length) of /dev/null, 0 if none.
long lock_length(int file, off_t start, off_t length) {
  struct flock lock {};
  lock.l_type = F_WRLCK;
  lock.l_whence = SEEK_SET;
  lock.l_start = start;
  lock.l_len = length;
  if (fcntl(file, F_OFD_GETLK, &lock) != 0) fail("F_OFD_GETLK");
  return lock.l_type == F_UNLCK ? 0 : lock.l_len;
}

bool within_seconds(double seconds, const std::function<bool()>& done) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
  while (std::chrono::steady_clock::now() < end) {
    if (done()) return true;
    usleep(1000);
  }
  return done();
}

// A process that computes is seen by the length of its lock, and no longer once it is killed.
void check_that_others_see_the_threads() {
  const int file = open("/dev/null", O_RDONLY | O_CLOEXEC);
  if (file < 0) fail("/dev/null");
  const pid_t child = fork();
  if (child == 0) {
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    execl("/proc/self/exe", "mm_ggml_cpu_threads_test", "compute", static_cast<char*>(nullptr));
    _exit(1);
  }
  if (child < 0) fail("fork");
  const off_t user = static_cast<off_t>(getuid() & 0x7fffffff) << 32;
  const off_t slot = user + static_cast<off_t>(child & 0x3fffff) * 1024;
  if (!within_seconds(20, [&] { return lock_length(file, slot, 1024) == 2; }))
    fail("a computing process does not show its two threads");
  kill(child, SIGKILL);
  waitpid(child, nullptr, 0);
  if (lock_length(file, slot, 1024) != 0) fail("a killed process still shows threads");
  close(file);
}

// One thread of the graph sleeps in the operation while the other waits for it.
void nap(ggml_tensor*, int thread, int, void*) {
  if (thread == 0) {
    const timespec time{0, 700000};
    nanosleep(&time, nullptr);
  }
}

double processor_seconds() {
  timespec time{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time);
  return static_cast<double>(time.tv_sec) + 1e-9 * static_cast<double>(time.tv_nsec);
}

// The processor time that 100 such graphs take, nearly all of it the waiting thread's.
double processor_seconds_of_waiting() {
  ggml_backend_t backend = cpu_backend(2);
  ggml_context* context = ggml_init({ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false), nullptr, true});
  ggml_cgraph* graph = ggml_new_graph_custom(context, 1, false);
  ggml_build_forward_expand(graph, ggml_custom_4d(context, GGML_TYPE_I8, 1, 1, 1, 1, nullptr, 0, nap, 2, nullptr));
  const double before = processor_seconds();
  for (int i = 0; i < 100; ++i)
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) fail("compute");
  const double taken = processor_seconds() - before;
  ggml_free(context);
  ggml_backend_free(backend);
  return taken;
}

// Alone, a thread waits for the other by looking, on its CPU. When the threads of other processes leave it no CPU of
// its own, it gives the CPU up. Here a lock of this process's own stands for theirs.
void check_that_others_are_counted() {
  const double alone = processor_seconds_of_waiting();
  const int file = open("/dev/null", O_RDONLY | O_CLOEXEC);
  struct flock lock {};
  lock.l_type = F_RDLCK;
  lock.l_whence = SEEK_SET;
  lock.l_start = (static_cast<off_t>(getuid() & 0x7fffffff) << 32) + (static_cast<off_t>(1) << 31); // above every pid
  lock.l_len = 1000;
  if (file < 0 || fcntl(file, F_OFD_SETLK, &lock) != 0) fail("lock");
  const double crowded = processor_seconds_of_waiting();
  close(file);
  std::fprintf(stderr, "waiting took %.3f s of processor time alone, %.3f s beside 1000 threads\n", alone, crowded);
  if (crowded > alone / 2) fail("the threads of other processes are not counted");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "compute") {
    if (ggml_backend_dev_count() == 0) ggml_backend_load_all();
    for (;;) compute_sums(2);
  }
  // Two CPUs, chosen before ggml counts them.
  cpu_set_t allowed, two;
  CPU_ZERO(&two);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) fail("sched_getaffinity");
  for (int cpu = 0; cpu < CPU_SETSIZE && CPU_COUNT(&two) < 2; ++cpu)
    if (CPU_ISSET(cpu, &allowed)) CPU_SET(cpu, &two);
  if (sched_setaffinity(0, sizeof(two), &two) != 0) fail("sched_setaffinity");

  if (ggml_backend_dev_count() == 0) ggml_backend_load_all();
  ggml_backend_t backend = cpu_backend(4);
  if (!keeps_threads(backend)) {
    std::fprintf(stderr, "this ggml does not have tools/ggml_cpu_barrier_sleep.patch\n");
    return std::getenv("MM_REQUIRE_GGML_THREADS") ? 1 : 77;  // 77: CTest reports a skipped test
  }
  const std::vector<long> first = thread_ids(backend);
  if (first[0] == first[1] || thread_ids(backend) != first) fail("the threads of one graph are not those of the next");
  if (thread_ids(backend, true) != first) fail("a planned graph does not run on the kept threads");
  ggml_backend_free(backend);

  check_that_others_see_the_threads();
  check_that_others_are_counted();

  const double alone = seconds(1, 2);
  std::fprintf(stderr, "alone %.3f s\n", alone);
  const double crowded = seconds(3, 4);  // 12 threads on 2 CPUs, three times the work
  std::fprintf(stderr, "12 threads %.3f s\n", crowded);

  std::vector<pid_t> busy;
  for (int i = 0; i < 2; ++i) {
    const pid_t child = fork();
    if (child == 0) {
      prctl(PR_SET_PDEATHSIG, SIGKILL);
      for (volatile unsigned count = 0;; count = count + 1) {
      }
    }
    if (child < 0) fail("fork");
    busy.push_back(child);
  }
  const double beside = seconds(1, 2);
  std::fprintf(stderr, "beside 2 busy programs %.3f s\n", beside);
  const double both = seconds(3, 4);
  std::fprintf(stderr, "12 threads beside them %.3f s\n", both);
  for (pid_t child : busy) {
    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
  }
  // Far above what a loaded machine needs (under 1 s), far below what threads that only spin take (40 s).
  if (crowded > 10 || beside > 10 || both > 10) fail("too slow: the waiting threads hold their CPUs");
  return 0;
}
